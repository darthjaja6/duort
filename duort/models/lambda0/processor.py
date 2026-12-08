"""Observation preprocessor and q01/q99 action postprocessor for OpenLambda Lambda0."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from ..base import PolicyProcessor, ProcessedObservation
from ..hub import load_hf_tokenizer
from ..processing import (
    _extract_direct_fast_obs,
    _to_float32_1d_tensor,
    pad_or_truncate_fast_obs,
    unpack_camera_frames,
    unwrap_prompt_str,
)
from .config import Lambda0Config, Lambda0DatasetNormalizer


def _preprocess_lambda0_frame(frame: Any, target_h: int, target_w: int) -> torch.Tensor:
    """Converts an RGB frame to uint8-quantized bicubic-resized ``[3, H, W]`` float32 in ``[0, 1]``."""
    if isinstance(frame, torch.Tensor):
        t = frame.detach().cpu()
    else:
        import numpy as np

        arr = np.asarray(frame)
        if arr.dtype == np.object_:
            raise TypeError(f"Unsupported Lambda0 camera frame type: {type(frame).__name__}")
        t = torch.from_numpy(arr.copy())

    if t.ndim == 2:
        t = t.unsqueeze(-1).expand(-1, -1, 3)
    if t.ndim != 3:
        raise ValueError(f"Expected 3D RGB image, got shape {tuple(t.shape)}")

    if t.dtype == torch.uint8:
        if t.shape[-1] in (1, 3, 4) and t.shape[0] not in (1, 3, 4):
            chw_u8 = t[..., :3].permute(2, 0, 1)
        elif t.shape[0] in (1, 3, 4):
            chw_u8 = t[:3]
        else:
            raise ValueError(f"Expected RGB image, got shape {tuple(t.shape)}")
        if chw_u8.size(0) == 1:
            chw_u8 = chw_u8.expand(3, -1, -1)
        u8_f = chw_u8.to(torch.float32)
    elif t.is_floating_point():
        if t.shape[0] in (1, 3, 4):
            chw = t[:3].to(torch.float32)
        elif t.shape[-1] in (1, 3, 4):
            chw = t[..., :3].permute(2, 0, 1).to(torch.float32)
        else:
            raise ValueError(f"Expected RGB float image, got shape {tuple(t.shape)}")
        if chw.size(0) == 1:
            chw = chw.expand(3, -1, -1)
        if not torch.isfinite(chw).all():
            raise ValueError("Lambda0 float camera image contains non-finite values")
        if float(chw.max().item()) > 1.0:
            u8_f = chw.clamp(0.0, 255.0).round().to(torch.uint8).to(torch.float32)
        else:
            u8_f = (chw.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).to(torch.float32)
    else:
        chw = (
            t[..., :3].permute(2, 0, 1)
            if t.shape[-1] in (1, 3, 4) and t.shape[0] not in (1, 3, 4)
            else t[:3]
        )
        if chw.size(0) == 1:
            chw = chw.expand(3, -1, -1)
        u8_f = chw.clamp(0, 255).to(torch.uint8).to(torch.float32)

    if (u8_f.size(1), u8_f.size(2)) != (target_h, target_w):
        u8_f = F.interpolate(
            u8_f.unsqueeze(0),
            size=(target_h, target_w),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).squeeze(0)
    return (u8_f / 255.0).clamp(0.0, 1.0).contiguous()


def _extract_lambda0_frames(obs: Mapping[str, Any]) -> List[Any]:
    if isinstance(obs.get("image"), Mapping) and "rgb_head_stereo_left" in obs["image"]:
        return [obs["image"]["rgb_head_stereo_left"]]
    numbered = [obs[k] for k in ("image0", "image1", "image2") if k in obs and obs[k] is not None]
    if numbered:
        return numbered
    if "images" in obs and obs["images"] is not None:
        if isinstance(obs["images"], Mapping):
            return [obs["images"][k] for k in sorted(obs["images"]) if obs["images"][k] is not None]
        return unpack_camera_frames(obs["images"])
    frames: List[Any] = []
    for k in (
        "observation.images.image",
        "observation/image",
        "observation.images.wrist_image",
        "observation/wrist_image",
        "rgb_head_stereo_left",
    ):
        if k in obs and obs[k] is not None:
            frames.extend(unpack_camera_frames(obs[k]))
    return frames


class Lambda0Processor(PolicyProcessor):
    """Multi-camera resizer and q01/q99 state/action normalizer for OpenLambda Lambda0."""

    def __init__(
        self,
        cfg: Lambda0Config,
        *,
        checkpoint_dir: Optional[Path] = None,
        normalizer: Optional[Lambda0DatasetNormalizer] = None,
    ) -> None:
        self.cfg = cfg
        self.checkpoint_dir = checkpoint_dir
        self.normalizer = normalizer
        self.discrete_state_input = cfg.state_conditioning_mode == "discrete_vlm"
        self.slow_state_input = self.discrete_state_input
        self.camera_keys = tuple(f"image{i}" for i in range(cfg.num_cameras))
        self.out_action_dim = cfg.action_dim
        self.default_action_horizon = cfg.chunk_size
        self.max_action_horizon = cfg.chunk_size
        self.expected_num_cameras = None
        self.embodiment_tag = cfg.active_spec.name
        self._tokenizer: Any = None

    @classmethod
    def validate_checkpoint_dir(cls, config: Dict[str, Any], ckpt_dir: Path) -> bool:
        del ckpt_dir
        return isinstance(config.get("qwen_config"), Mapping)

    @classmethod
    def from_checkpoint(
        cls,
        config: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
        embodiment_id: Optional[int] = None,
        action_space_id: Optional[int] = None,
        normalization_path: Optional[Union[str, Path]] = None,
        num_cameras: Optional[int] = None,
        image_size: Optional[Union[int, Tuple[int, int]]] = None,
        prompt_len: Optional[int] = None,
    ) -> "Lambda0Processor":
        norm_obj: Optional[Lambda0DatasetNormalizer] = None
        if normalization_path is not None:
            norm_obj = Lambda0DatasetNormalizer(normalization_path)
        elif (ckpt_dir / "normalization.json").is_file():
            norm_obj = Lambda0DatasetNormalizer(ckpt_dir / "normalization.json")

        cfg = Lambda0Config.from_dict(
            config,
            checkpoint_dir=ckpt_dir,
            embodiment_tag=embodiment_tag,
            embodiment_id=embodiment_id,
            action_space_id=action_space_id,
            normalizer=norm_obj,
            num_cameras=num_cameras,
            image_size=image_size,
            prompt_len=prompt_len,
        )
        if discrete_state_override is not None:
            is_disc = cfg.state_conditioning_mode == "discrete_vlm"
            if bool(discrete_state_override) != is_disc:
                raise ValueError(
                    f"Lambda0 checkpoint state_conditioning_mode={cfg.state_conditioning_mode!r} "
                    f"is incompatible with discrete_state_override={discrete_state_override}"
                )
        return cls(cfg, checkpoint_dir=ckpt_dir, normalizer=norm_obj)

    def model_init_kwargs(self) -> Dict[str, Any]:
        return {
            "embodiment_id": self.cfg.embodiment_id,
            "action_space_id": self.cfg.action_space_id,
            "num_cameras": self.cfg.num_cameras,
            "image_size": self.cfg.image_size,
            "prompt_len": self.cfg.text_slot_capacity,
        }

    def prompt_capacity_for(self, instruction: str) -> int:
        if self._tokenizer is None:
            tok_dir = (
                self.checkpoint_dir
                if (self.checkpoint_dir is not None and (self.checkpoint_dir / "tokenizer.json").is_file())
                else None
            )
            self._tokenizer = load_hf_tokenizer(self.cfg.base_model_name_or_path, checkpoint_dir=tok_dir)
            if hasattr(self._tokenizer, "no_padding"):
                self._tokenizer.no_padding()
        text_body = (
            discretize_lambda0_state_text(
                instruction,
                torch.full((self.cfg.proprio_dim,), 1.0, dtype=torch.float32),
                num_bins=self.cfg.state_discrete_bins,
            )
            if self.cfg.state_conditioning_mode == "discrete_vlm"
            else instruction
        )
        needed = len(self._tokenizer.encode(text_body, add_special_tokens=False).ids) + 16
        return max(int(self.cfg.text_slot_capacity), needed)

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        st = state.to(dtype=torch.float32).flatten()
        if st.numel() != self.cfg.proprio_dim:
            raise ValueError(
                f"Lambda0 action space {self.cfg.active_spec.name!r} expects proprio width "
                f"{self.cfg.proprio_dim}, got {st.numel()}"
            )
        if not torch.isfinite(st).all():
            raise ValueError("Lambda0 proprio contains non-finite values")
        if self.normalizer is not None:
            return self.normalizer.normalize_proprio(st)
        return st

    def preprocess_observation(
        self,
        obs: Dict[str, Any],
        *,
        slow_obs_shape: Tuple[int, ...],
        fast_obs_shape: Tuple[int, ...] = (),
        fast_obs_is_noise: bool = False,
    ) -> ProcessedObservation:
        if obs.get("action_space_id") is not None and int(obs["action_space_id"]) != self.cfg.action_space_id:
            raise ValueError(
                f"Observation action_space_id={int(obs['action_space_id'])} does not match configured "
                f"Lambda0 action_space_id={self.cfg.action_space_id}"
            )
        if obs.get("embodiment_id") is not None:
            req_eid = int(obs["embodiment_id"])
            if not (0 <= req_eid < self.cfg.num_domains):
                raise ValueError(f"Observation embodiment_id={req_eid} out of range [0, {self.cfg.num_domains})")
            if req_eid != self.cfg.embodiment_id:
                raise ValueError(
                    f"Observation embodiment_id={req_eid} does not match configured "
                    f"Lambda0 embodiment_id={self.cfg.embodiment_id}"
                )

        slow_obs: Optional[torch.Tensor] = None
        if slow_obs_shape:
            raw_s = obs.get("slow_obs")
            if raw_s is not None:
                if isinstance(raw_s, torch.Tensor):
                    t_s = raw_s.detach().cpu().clone()
                else:
                    import numpy as np

                    arr_s = np.asarray(raw_s)
                    if arr_s.dtype == np.object_:
                        raise TypeError(f"Unsupported slow_obs type: {type(raw_s).__name__}")
                    t_s = torch.from_numpy(arr_s.copy())
                if not (t_s.is_floating_point() or t_s.dtype == torch.uint8):
                    raise TypeError(f"Expected floating-point or uint8 slow_obs, got {t_s.dtype}")
                if tuple(t_s.shape) != tuple(slow_obs_shape):
                    raise ValueError(f"Expected slow_obs of shape {slow_obs_shape}, got {tuple(t_s.shape)}")
                slow_obs = t_s.to(dtype=torch.float32) if t_s.is_floating_point() else t_s
            else:
                if len(slow_obs_shape) != 4 or slow_obs_shape[1] != 3:
                    raise ValueError(f"Expected 4D RGB slow_obs_shape (V, 3, H, W), got {slow_obs_shape}")
                num_views, _c, target_h, target_w = slow_obs_shape
                frames = _extract_lambda0_frames(obs)
                if frames:
                    if len(frames) > num_views:
                        raise ValueError(
                            f"Received {len(frames)} camera views, exceeding configured Lambda0 num_cameras={num_views}"
                        )
                    views = [_preprocess_lambda0_frame(f, target_h, target_w) for f in frames]
                    if len(views) < num_views:
                        pad = torch.full(
                            (num_views - len(views), 3, target_h, target_w), -1.0, dtype=torch.float32
                        )
                        slow_obs = torch.cat([torch.stack(views, dim=0), pad], dim=0)
                    else:
                        slow_obs = torch.stack(views, dim=0)

        raw_st: Any = None
        if isinstance(obs.get("state"), Mapping) and "states" in obs["state"]:
            raw_st = obs["state"]["states"]
        else:
            for sk in ("proprio", "observation.state", "observation/state", "state", "states"):
                if sk in obs and obs[sk] is not None and not isinstance(obs[sk], Mapping):
                    raw_st = obs[sk]
                    break

        norm_state: Optional[torch.Tensor] = None
        if raw_st is not None:
            norm_state = self.normalize_state(_to_float32_1d_tensor(raw_st))
        elif (slow_obs is not None and self.discrete_state_input) or (
            fast_obs_shape and not fast_obs_is_noise and self.cfg.use_proprio
        ):
            raise ValueError("Lambda0 observation requires proprioception ('proprio' or 'observation.state')")

        fast_obs = _extract_direct_fast_obs(obs, fast_obs_shape)
        if fast_obs is None and fast_obs_shape and not fast_obs_is_noise:
            if norm_state is not None and self.cfg.use_proprio and not self.discrete_state_input:
                fast_obs = pad_or_truncate_fast_obs(norm_state, fast_obs_shape)
            else:
                fast_obs = torch.zeros(fast_obs_shape, dtype=torch.float32)

        prompt: Optional[str] = None
        for pk in ("language_instruction", "instruction", "prompt", "task", "language"):
            if pk in obs and obs[pk] is not None:
                prompt = unwrap_prompt_str(obs[pk])
                break

        return ProcessedObservation(
            slow_obs=slow_obs,
            norm_state=norm_state,
            fast_obs=fast_obs,
            prompt=prompt,
            context={},
        )

    def postprocess_actions(
        self,
        chunk: torch.Tensor,
        *,
        horizon: Optional[int] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        del context
        act = chunk[..., : self.cfg.action_dim].to(dtype=torch.float32)
        if horizon is not None:
            act = act[..., : int(horizon), :]
        if self.normalizer is not None:
            act = self.normalizer.denormalize_action(act)
        return act
