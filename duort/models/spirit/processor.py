"""Observation preprocessor and checkpoint-embedded MinMax normalizer for Spirit-v1.8."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from safetensors import safe_open
import torch
import torch.nn.functional as F

from ..base import PolicyProcessor, ProcessedObservation
from ..processing import (
    _extract_direct_fast_obs,
    _to_float32_1d_tensor,
    pad_or_truncate_fast_obs,
    unpack_camera_frames,
    unwrap_prompt_str,
)
from .config import SpiritConfig
from .modeling import _load_spirit_fast_tokenizer, _measure_spirit_tail_tokens


def _load_spirit_minmax_stats(
    checkpoint_dir: Optional[Path],
    state_dim: int,
    action_dim: int,
) -> Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    if checkpoint_dir is None:
        return None, None
    st_path = checkpoint_dir / "model.safetensors"
    if not st_path.is_file():
        return None, None

    state_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    action_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for pfx in ("normalize_inputs.buffer_observation_state", "state_norm"):
            if f"{pfx}.min" in keys and f"{pfx}.max" in keys:
                s_min = f.get_tensor(f"{pfx}.min").to(torch.float32).flatten()[:state_dim].clone()
                s_max = f.get_tensor(f"{pfx}.max").to(torch.float32).flatten()[:state_dim].clone()
                state_pair = (s_min, s_max)
                break
        for pfx in ("normalize_targets.buffer_action", "unnormalize_outputs.buffer_action", "action_norm"):
            if f"{pfx}.min" in keys and f"{pfx}.max" in keys:
                a_min = f.get_tensor(f"{pfx}.min").to(torch.float32).flatten()[:action_dim].clone()
                a_max = f.get_tensor(f"{pfx}.max").to(torch.float32).flatten()[:action_dim].clone()
                action_pair = (a_min, a_max)
                break
    return state_pair, action_pair


def _spirit_minmax_apply(
    val: torch.Tensor,
    min_t: torch.Tensor,
    max_t: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    if (
        not torch.isfinite(min_t).all()
        or not torch.isfinite(max_t).all()
        or bool((max_t < min_t).any())
    ):
        raise ValueError("Spirit normalization statistics must be finite and satisfy min <= max")
    vf = val.to(torch.float32)
    lo = min_t.to(device=vf.device, dtype=torch.float32)
    hi = max_t.to(device=vf.device, dtype=torch.float32)
    width = hi - lo
    if inverse:
        scaled = (vf + 1.0) * 0.5 * width + lo
        const = (lo + hi) * 0.5
    else:
        scaled = (vf - lo) / (width + 1e-6) * 2.0 - 1.0
        const = torch.zeros_like(scaled)
    return torch.where(width.abs() < 1e-6, const, scaled)


def _resize_spirit_camera_to_proc(
    frame: Any,
    raw_hw: Tuple[int, int],
    proc_hw: Tuple[int, int],
) -> torch.Tensor:
    """Replicates Spirit's ``resize_image`` -> PIL uint8 -> ``Qwen2VLImageProcessorFast`` bicubic resize."""
    if isinstance(frame, torch.Tensor):
        t = frame.detach().cpu()
    else:
        import numpy as np

        arr = np.asarray(frame)
        if arr.dtype == np.object_:
            raise TypeError(f"Unsupported camera frame type: {type(frame).__name__}")
        t = torch.from_numpy(arr.copy())

    if t.ndim != 3:
        raise ValueError(f"Expected 3D camera image, got shape {tuple(t.shape)}")
    if t.dtype == torch.uint8:
        if t.shape[-1] == 3 and t.shape[0] != 3:
            chw = t.permute(2, 0, 1).to(torch.float32) / 255.0
        elif t.shape[0] == 3:
            chw = t.to(torch.float32) / 255.0
        else:
            raise ValueError(f"Expected RGB uint8 image, got shape {tuple(t.shape)}")
    elif t.is_floating_point():
        if t.shape[0] == 3:
            chw = t.to(torch.float32)
        elif t.shape[-1] == 3:
            chw = t.permute(2, 0, 1).to(torch.float32)
        else:
            raise ValueError(f"Expected RGB float image, got shape {tuple(t.shape)}")
        if not torch.isfinite(chw).all() or float(chw.min().item()) < 0.0:
            raise ValueError("Spirit float camera images must be finite and non-negative")
        if float(chw.max().item()) > 1.0 + 1e-5:
            if float(chw.max().item()) > 255.0 + 1e-3:
                raise ValueError("Spirit float camera images must lie in [0, 1] or [0, 255]")
            chw = chw / 255.0
        chw = chw.clamp(0.0, 1.0)
    else:
        raise TypeError(f"Expected uint8 or floating-point camera image, got {t.dtype}")

    raw_h, raw_w = raw_hw
    if (chw.size(1), chw.size(2)) != (raw_h, raw_w):
        chw = F.interpolate(
            chw.unsqueeze(0),
            size=(raw_h, raw_w),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0)

    u8_f = (chw.clamp(0.0, 1.0) * 255.0).to(torch.uint8).to(torch.float32)
    proc_h, proc_w = proc_hw
    if (raw_h, raw_w) != (proc_h, proc_w):
        proc = F.interpolate(
            u8_f.unsqueeze(0),
            size=(proc_h, proc_w),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).squeeze(0)
    else:
        proc = u8_f
    return (proc / 255.0).clamp(0.0, 1.0).contiguous()


class SpiritProcessor(PolicyProcessor):
    """Observation preprocessor and MinMax state/action normalizer for Spirit-v1.8."""

    discrete_state_input: bool = True
    slow_state_input: bool = True

    def __init__(
        self,
        cfg: SpiritConfig,
        *,
        checkpoint_dir: Optional[Path] = None,
        state_minmax: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        action_minmax: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        embodiment: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        self.checkpoint_dir = checkpoint_dir
        self.state_minmax = state_minmax
        self.action_minmax = action_minmax
        self.embodiment = cfg.default_embodiment if embodiment is None else str(embodiment)
        self.camera_keys = cfg.camera_keys
        self.out_action_dim = cfg.action_dim
        self.default_action_horizon = cfg.chunk_size
        self.max_action_horizon = cfg.chunk_size
        self.expected_num_cameras = cfg.num_cameras
        self._tokenizer: Any = None
        self._tokenizer_loaded: bool = False

    @classmethod
    def validate_checkpoint_dir(cls, config: Dict[str, Any], ckpt_dir: Path) -> bool:
        if config.get("type") == "spirit_qwen_dit_mot_cotrain":
            return (ckpt_dir / "assets" / "config.json").is_file()
        return True

    @classmethod
    def from_checkpoint(
        cls,
        config: Dict[str, Any],
        checkpoint_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
        embodiment: Optional[str] = None,
    ) -> "SpiritProcessor":
        if discrete_state_override is False:
            raise ValueError("Spirit-v1.8 requires discrete state prompt tokenization (--no-discrete-state unsupported)")
        eff_emb = embodiment if embodiment is not None else (embodiment_tag or "")
        cfg = SpiritConfig.from_config_dict(
            config,
            checkpoint_dir=checkpoint_dir,
            default_embodiment=eff_emb,
        )
        s_mm, a_mm = _load_spirit_minmax_stats(checkpoint_dir, cfg.state_dim, cfg.action_dim)
        return cls(
            cfg,
            checkpoint_dir=checkpoint_dir,
            state_minmax=s_mm,
            action_minmax=a_mm,
            embodiment=eff_emb,
        )

    def model_init_kwargs(self) -> Dict[str, Any]:
        kw: Dict[str, Any] = {"num_cameras": self.cfg.num_cameras}
        if self.embodiment:
            kw["default_embodiment"] = self.embodiment
        return kw

    def prompt_capacity_for(self, instruction: str) -> int:
        if not self._tokenizer_loaded:
            self._tokenizer = _load_spirit_fast_tokenizer(self.checkpoint_dir, self.cfg)
            self._tokenizer_loaded = True
        needed = _measure_spirit_tail_tokens(
            self.cfg,
            self._tokenizer,
            instruction=instruction,
            embodiment=self.embodiment,
        )
        return max(self.cfg.text_slot_capacity, needed)

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        st = state.to(torch.float32).flatten()
        if st.numel() != self.cfg.state_dim:
            raise ValueError(f"Spirit expects state vector of dim {self.cfg.state_dim}, got {st.numel()}")
        if self.state_minmax is not None:
            st = _spirit_minmax_apply(st, self.state_minmax[0], self.state_minmax[1], inverse=False)
        return st

    def unnormalize_actions(self, actions: torch.Tensor, *, horizon: Optional[int] = None) -> torch.Tensor:
        act = actions.detach().cpu()[..., : self.cfg.action_dim].to(torch.float32)
        eff_h = self.default_action_horizon if horizon is None else int(horizon)
        if eff_h is not None:
            act = act[..., :eff_h, :]
        if self.action_minmax is not None:
            act = _spirit_minmax_apply(act, self.action_minmax[0], self.action_minmax[1], inverse=True)
        return act

    def _extract_cameras(
        self,
        obs: Mapping[str, Any],
        slow_obs_shape: Tuple[int, ...],
    ) -> Optional[torch.Tensor]:
        if "slow_obs" in obs and obs["slow_obs"] is not None:
            raw_s = obs["slow_obs"]
            if isinstance(raw_s, torch.Tensor):
                t_s = raw_s.detach().cpu().clone()
            else:
                import numpy as np

                arr_s = np.asarray(raw_s)
                if arr_s.dtype == np.object_:
                    raise TypeError(f"Unsupported slow_obs type: {type(raw_s).__name__}")
                t_s = torch.from_numpy(arr_s.copy())
            if t_s.dtype == torch.uint8:
                t_s = t_s.contiguous()
            elif t_s.is_floating_point():
                t_s = t_s.to(torch.float32).contiguous()
            else:
                raise TypeError(f"Expected uint8 or floating-point slow_obs tensor, got {t_s.dtype}")
            if slow_obs_shape and tuple(t_s.shape) != tuple(slow_obs_shape):
                raise ValueError(f"Expected slow_obs of shape {tuple(slow_obs_shape)}, got {tuple(t_s.shape)}")
            return t_s

        if len(slow_obs_shape) == 4:
            if int(slow_obs_shape[1]) != 3:
                raise ValueError(f"Spirit expects 3-channel RGB slow_obs_shape, got {tuple(slow_obs_shape)}")
            target_cams = int(slow_obs_shape[0])
            target_h = int(slow_obs_shape[2])
            target_w = int(slow_obs_shape[3])
        elif not slow_obs_shape:
            target_cams = self.cfg.num_cameras
            target_h = self.cfg.max_camera_height
            target_w = self.cfg.max_camera_width
        else:
            raise ValueError(f"Expected 4D (Cams, 3, H, W) slow_obs_shape, got {tuple(slow_obs_shape)}")

        cam_keys = list(self.cfg.camera_keys[:target_cams])
        while len(cam_keys) < target_cams:
            cam_keys.append(f"observation.images.cam_{len(cam_keys)}")

        frames: List[Any] = []
        nested_imgs = obs.get("images") if isinstance(obs.get("images"), Mapping) else None
        if all(k in obs and obs[k] is not None for k in cam_keys):
            frames = [obs[k] for k in cam_keys]
        else:
            short_keys = [k.rsplit(".", 1)[-1] for k in cam_keys]
            if all(sk in obs and obs[sk] is not None for sk in short_keys):
                frames = [obs[sk] for sk in short_keys]
            elif nested_imgs is not None and all(sk in nested_imgs and nested_imgs[sk] is not None for sk in short_keys):
                frames = [nested_imgs[sk] for sk in short_keys]
            elif "images" in obs and obs["images"] is not None and not isinstance(obs["images"], Mapping):
                frames = unpack_camera_frames(obs["images"])
            else:
                zero_keys = [f"image{i}" for i in range(target_cams)]
                if all(zk in obs and obs[zk] is not None for zk in zero_keys):
                    frames = [obs[zk] for zk in zero_keys]

        if not frames:
            return None
        if len(frames) != target_cams:
            raise ValueError(f"Spirit expects {target_cams} camera views, got {len(frames)}")

        canvas = torch.zeros(
            (target_cams, 3, target_h, target_w),
            dtype=torch.float32,
        )
        for i, frame in enumerate(frames):
            src_i = min(i, len(self.cfg.raw_camera_sizes) - 1)
            raw_hw = self.cfg.raw_camera_sizes[src_i]
            cfg_proc_h, cfg_proc_w = self.cfg.proc_camera_sizes[src_i]
            proc_hw = (
                (cfg_proc_h, cfg_proc_w)
                if (cfg_proc_h <= target_h and cfg_proc_w <= target_w)
                else (target_h, target_w)
            )
            proc_chw = _resize_spirit_camera_to_proc(
                frame,
                raw_hw,
                proc_hw,
            )
            ph, pw = proc_hw
            canvas[i, :, :ph, :pw] = proc_chw
        return canvas

    def preprocess_observation(
        self,
        obs: Dict[str, Any],
        *,
        slow_obs_shape: Tuple[int, ...],
        fast_obs_shape: Tuple[int, ...] = (),
        fast_obs_is_noise: bool = False,
    ) -> ProcessedObservation:
        slow_obs = self._extract_cameras(obs, slow_obs_shape) if slow_obs_shape else None

        raw_state: Any = None
        for sk in ("observation.state", "observation/state", "state", "proprio"):
            if sk in obs and obs[sk] is not None:
                raw_state = obs[sk]
                break
        norm_state: Optional[torch.Tensor] = None
        if raw_state is not None:
            st_1d = _to_float32_1d_tensor(raw_state)
            norm_state = self.normalize_state(st_1d)
        elif slow_obs is not None or (fast_obs_shape and not fast_obs_is_noise and self.cfg.use_state):
            raise ValueError("Spirit observation is missing robot state ('observation.state' or 'state')")

        direct_fast = _extract_direct_fast_obs(obs, fast_obs_shape)
        if direct_fast is not None:
            fast_obs: Optional[torch.Tensor] = direct_fast
        elif fast_obs_is_noise or not self.cfg.use_state:
            raw_noise = obs.get("noise")
            if raw_noise is not None and fast_obs_shape:
                if isinstance(raw_noise, torch.Tensor):
                    nt = raw_noise.detach().cpu().to(torch.float32)
                else:
                    import numpy as np

                    nt = torch.from_numpy(np.asarray(raw_noise, dtype=np.float32).copy())
                if nt.ndim == 3 and nt.size(0) == 1:
                    nt = nt[0]
                if tuple(nt.shape) != tuple(fast_obs_shape):
                    raise ValueError(f"Expected noise of shape {tuple(fast_obs_shape)}, got {tuple(nt.shape)}")
                fast_obs = nt
            else:
                fast_obs = None
        elif fast_obs_shape:
            assert norm_state is not None
            masked_st = norm_state.clone()
            for idx in self.cfg.state_mask_indices:
                if 0 <= idx < masked_st.numel():
                    masked_st[idx] = 0.0
            fast_obs = pad_or_truncate_fast_obs(masked_st, fast_obs_shape)
        else:
            fast_obs = None

        prompt: Optional[str] = None
        for pk in ("task", "prompt", "instruction", "language_instruction", "language"):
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
        return self.unnormalize_actions(chunk, horizon=horizon)
