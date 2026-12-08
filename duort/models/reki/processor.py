"""Observation preprocessor and qk01/qk99 + Euler/axis-angle postprocessor for Kyutai Reki."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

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
from .config import (
    RekiConfig,
    RekiInferenceSpec,
    RekiStatsStore,
    format_reki_prompt_text,
)

_CAMERA_ALIASES: Dict[str, Tuple[str, ...]] = {
    "camera_top": ("camera_top", "observation.images.camera_top", "observation.images.image", "observation/image", "image"),
    "camera_wrist_left": (
        "camera_wrist_left",
        "observation.images.camera_wrist_left",
        "observation.images.wrist_image",
        "observation.images.image2",
        "observation/wrist_image",
        "observation/wrist_image_left",
        "wrist_image",
        "image2",
    ),
    "camera_wrist_right": (
        "camera_wrist_right",
        "observation.images.camera_wrist_right",
        "observation/wrist_image_right",
        "right_wrist_image",
    ),
    "camera_side_1": ("camera_side_1", "observation.images.camera_side_1", "side_image"),
    "camera_side_2": ("camera_side_2", "observation.images.camera_side_2"),
    "camera_side_3": ("camera_side_3", "observation.images.camera_side_3"),
}


def _preprocess_reki_frame(frame: Any, target_h: int, target_w: int) -> torch.Tensor:
    """Matches ``FastQwenImageProcessor``: uint8 RGB -> bicubic antialias resize -> float32 in ``[0, 1]``."""
    if hasattr(frame, "convert"):
        import numpy as np

        arr = np.asarray(frame.convert("RGB"), dtype=np.uint8)
        t = torch.from_numpy(arr.copy())
    elif isinstance(frame, torch.Tensor):
        t = frame.detach().cpu()
    else:
        import numpy as np

        arr = np.asarray(frame)
        if arr.dtype == np.object_:
            raise TypeError(f"Unsupported Reki camera frame type: {type(frame).__name__}")
        t = torch.from_numpy(arr.copy())

    if t.ndim != 3:
        raise ValueError(f"Expected 3D RGB image, got shape {tuple(t.shape)}")

    if t.shape[-1] == 3 and t.shape[0] != 3:
        chw = t.permute(2, 0, 1)
    elif t.shape[0] == 3:
        chw = t
    else:
        raise ValueError(f"Expected 3-channel RGB image, got shape {tuple(t.shape)}")

    if chw.dtype == torch.uint8:
        f = chw.to(dtype=torch.float32) * (1.0 / 255.0)
    elif chw.is_floating_point():
        f_raw = chw.to(dtype=torch.float32)
        if not torch.isfinite(f_raw).all():
            raise ValueError("Reki float camera image contains non-finite values")
        if float(f_raw.max().item()) > 1.5:
            f = (f_raw.clamp(0.0, 255.0).round().to(torch.uint8).to(torch.float32)) * (1.0 / 255.0)
        else:
            f = f_raw.clamp(0.0, 1.0)
    else:
        f = chw.clamp(0, 255).to(torch.uint8).to(dtype=torch.float32) * (1.0 / 255.0)

    if (f.size(1), f.size(2)) != (target_h, target_w):
        f = F.interpolate(
            f.unsqueeze(0),
            size=(target_h, target_w),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).squeeze(0)
    return f.clamp(0.0, 1.0).contiguous()


def _extract_reki_frames(obs: Mapping[str, Any], camera_keys: Sequence[str]) -> List[Any]:
    if isinstance(obs.get("images"), Mapping):
        img_map = obs["images"]
        missing = [k for k in camera_keys if k not in img_map or img_map[k] is None]
        if missing:
            raise KeyError(f"Missing required Reki camera key(s) {missing} in images={sorted(img_map)}")
        return [img_map[k] for k in camera_keys]

    if "images" in obs and obs["images"] is not None and not isinstance(obs["images"], (str, bytes, bool)):
        frames = unpack_camera_frames(obs["images"])
        if len(frames) != len(camera_keys):
            raise ValueError(f"Expected {len(camera_keys)} camera frames, got {len(frames)}")
        return frames

    out: List[Any] = []
    used: set[str] = set()
    for ck in camera_keys:
        short_ck = ck.rsplit(".", 1)[-1]
        cands = (ck, short_ck, f"observation.images.{short_ck}", f"observation/{short_ck}", *_CAMERA_ALIASES.get(short_ck, ()))
        found = None
        for cand in cands:
            if cand in obs and cand not in used and obs[cand] is not None:
                found = cand
                break
        if found is None:
            if not out:
                return []
            raise KeyError(f"Missing required Reki camera {ck!r} in observation keys {sorted(obs)}")
        used.add(found)
        out.extend(unpack_camera_frames(obs[found]))
    return out


class RekiProcessor(PolicyProcessor):
    """Observation preprocessor, state rotation/quantile normalizer, and action decoder for Reki."""

    discrete_state_input: bool = False
    slow_state_input: bool = False

    def __init__(
        self,
        cfg: RekiConfig,
        *,
        checkpoint_dir: Optional[Path] = None,
        spec: Optional[RekiInferenceSpec] = None,
        stats: Optional[RekiStatsStore] = None,
    ) -> None:
        self.cfg = cfg
        self.checkpoint_dir = checkpoint_dir
        self.spec = spec
        self.stats = stats
        self.camera_keys = spec.camera_keys if spec is not None else tuple(f"camera_{i}" for i in range(cfg.num_cameras))
        self.expected_num_cameras = cfg.num_cameras
        self.out_action_dim = cfg.action_dim
        self.default_action_horizon = cfg.n_action_steps
        self.max_action_horizon = cfg.chunk_size
        self.embodiment_tag = cfg.active_embodiment
        self._tokenizer: Any = None

    @classmethod
    def validate_checkpoint_dir(cls, config: Dict[str, Any], ckpt_dir: Path) -> bool:
        del config
        spec_p = ckpt_dir / "reki_inference.json"
        if spec_p.is_file():
            return (ckpt_dir / "reki_stats.safetensors").is_file()
        return True

    @classmethod
    def from_checkpoint(
        cls,
        config: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
        camera_resolutions: Optional[Sequence[Tuple[int, int]]] = None,
        image_size: Optional[Union[int, Tuple[int, int]]] = None,
    ) -> "RekiProcessor":
        if discrete_state_override is True:
            raise ValueError("Reki uses AdaLN state conditioning rather than discrete VLM state tokens")
        spec = RekiInferenceSpec.from_checkpoint(ckpt_dir)
        stats = RekiStatsStore.from_checkpoint(ckpt_dir, spec) if spec is not None else None
        cfg = RekiConfig.from_dict(
            config,
            checkpoint_dir=ckpt_dir,
            spec=spec,
            embodiment_tag=embodiment_tag,
            camera_resolutions=camera_resolutions,
            image_size=image_size,
        )
        return cls(cfg, checkpoint_dir=ckpt_dir, spec=spec, stats=stats)

    def model_init_kwargs(self) -> Dict[str, Any]:
        return {
            "embodiment_tag": self.cfg.active_embodiment,
            "camera_resolutions": self.cfg.camera_resolutions,
            "chunk_size": self.cfg.chunk_size,
        }

    def prompt_capacity_for(self, instruction: str) -> int:
        if self._tokenizer is None:
            tok_dir = self.checkpoint_dir if (self.checkpoint_dir is not None and (self.checkpoint_dir / "tokenizer.json").is_file()) else None
            self._tokenizer = load_hf_tokenizer(self.cfg.vlm_model_id, checkpoint_dir=tok_dir)
        formatted = format_reki_prompt_text(
            instruction,
            prompt_verbosity=self.cfg.prompt_verbosity,
            robot_type=self.cfg.robot_type,
            fps=self.cfg.prompt_fps,
            control_mode=self.cfg.control_mode,
        )
        needed = len(self._tokenizer.encode(formatted, add_special_tokens=False).ids) + 16
        return max(int(self.cfg.prompt_len), needed)

    def normalize_state(self, state: torch.Tensor, *, stats_key: Optional[str] = None) -> torch.Tensor:
        if self.stats is not None:
            return self.stats.transform_and_normalize_state(state, stats_key=stats_key)
        st = state.to(dtype=torch.float32).flatten()
        if st.numel() != self.cfg.model_state_dim:
            raise ValueError(f"Expected Reki state width {self.cfg.model_state_dim}, got {st.numel()}")
        if not torch.isfinite(st).all():
            raise ValueError("Reki state contains non-finite values")
        return st

    def preprocess_observation(
        self,
        obs: Dict[str, Any],
        *,
        slow_obs_shape: Tuple[int, ...],
        fast_obs_shape: Tuple[int, ...] = (),
        fast_obs_is_noise: bool = False,
    ) -> ProcessedObservation:
        stats_key_raw = obs.get("stats_key")
        stats_key = str(stats_key_raw) if stats_key_raw is not None else None

        slow_obs: Optional[torch.Tensor] = None
        if slow_obs_shape:
            raw_s = obs.get("slow_obs")
            if raw_s is not None:
                if isinstance(raw_s, torch.Tensor):
                    t_s = raw_s.detach().cpu().clone()
                else:
                    import numpy as np

                    t_s = torch.from_numpy(np.asarray(raw_s).copy())
                if tuple(t_s.shape) != tuple(slow_obs_shape):
                    raise ValueError(f"Expected slow_obs of shape {slow_obs_shape}, got {tuple(t_s.shape)}")
                slow_obs = t_s.to(dtype=torch.float32) if t_s.is_floating_point() else t_s
            else:
                if len(slow_obs_shape) != 4 or slow_obs_shape[1] != 3:
                    raise ValueError(f"Expected 4D RGB slow_obs_shape (V, 3, H, W), got {slow_obs_shape}")
                n_views, _c, max_h, max_w = slow_obs_shape
                frames = _extract_reki_frames(obs, self.camera_keys)
                if frames:
                    if len(frames) != n_views:
                        raise ValueError(f"Expected {n_views} camera frames, got {len(frames)}")
                    canvas = torch.zeros((n_views, 3, max_h, max_w), dtype=torch.float32)
                    for idx, frame in enumerate(frames):
                        th, tw = self.cfg.camera_resolutions[idx] if idx < len(self.cfg.camera_resolutions) else (max_h, max_w)
                        resized = _preprocess_reki_frame(frame, th, tw)
                        canvas[idx, :, :th, :tw] = resized
                    slow_obs = canvas

        fast_obs = _extract_direct_fast_obs(obs, fast_obs_shape)

        raw_st: Any = None
        for sk in ("state", "observation.state", "observation/state", "proprio"):
            if sk in obs and obs[sk] is not None:
                raw_st = obs[sk]
                break

        norm_state: Optional[torch.Tensor] = None
        if raw_st is not None:
            norm_state = self.normalize_state(_to_float32_1d_tensor(raw_st), stats_key=stats_key)
        elif fast_obs is None and fast_obs_shape and not fast_obs_is_noise and self.cfg.state_encoding == "adaln":
            raise ValueError("Reki state_encoding='adaln' requires 'state' / 'observation.state'")

        if fast_obs is None and fast_obs_shape and not fast_obs_is_noise:
            if norm_state is not None:
                fast_obs = pad_or_truncate_fast_obs(norm_state, fast_obs_shape)
            else:
                fast_obs = torch.zeros(fast_obs_shape, dtype=torch.float32)

        prompt: Optional[str] = None
        for pk in ("task", "instruction", "language_instruction", "prompt", "language"):
            if pk in obs and obs[pk] is not None:
                prompt = unwrap_prompt_str(obs[pk])
                break

        ctx: Dict[str, Any] = {}
        if stats_key is not None:
            ctx["stats_key"] = stats_key

        return ProcessedObservation(
            slow_obs=slow_obs,
            norm_state=norm_state,
            fast_obs=fast_obs,
            prompt=prompt,
            context=ctx,
        )

    def postprocess_actions(
        self,
        chunk: torch.Tensor,
        *,
        horizon: Optional[int] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        out = chunk.detach().cpu().to(dtype=torch.float32)
        eff_h = self.default_action_horizon if horizon is None else int(horizon)
        if eff_h is not None:
            out = out[..., :eff_h, :]
        out = out[..., : self.cfg.action_dim]
        if self.stats is not None:
            sk = context.get("stats_key") if isinstance(context, Mapping) else None
            out = self.stats.decode_actions(out, stats_key=sk)
        return out
