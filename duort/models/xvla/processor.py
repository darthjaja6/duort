from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..base import PolicyProcessor, ProcessedObservation
from ..processing import (
    LeRobotPolicyProcessor,
    _extract_direct_fast_obs,
    _to_float32_1d_tensor,
    pad_or_truncate_fast_obs,
    unpack_camera_frames,
    unwrap_prompt_str,
)
from .config import XVLAConfig, has_explicit_xvla_domain, resolve_xvla_preprocessor_meta

_EXPLICIT_IMAGE_KEY_RE = re.compile(r"^image_?(\d+)$")
_OPENPI_WRIST_KEYS: Tuple[str, ...] = (
    "observation/wrist_image",
    "observation/left_wrist_image",
    "observation/wrist_image_left",
    "observation/right_wrist_image",
    "observation/wrist_image_right",
)
_OPENPI_IMAGE_KEYS = frozenset({"observation/image", *_OPENPI_WRIST_KEYS})


def _is_wrist_key(key: str) -> bool:
    kl = key.lower()
    return "wrist" in kl or "hand" in kl


def _is_image_field_key(key: str, val: Any) -> bool:
    return (
        isinstance(key, str)
        and ("image" in key.lower() or key.startswith("video."))
        and "mask" not in key.lower()
        and "history" not in key.lower()
        and val is not None
        and not isinstance(val, (dict, str, bytes, bool))
    )


def _to_chw_float01(frame: Any) -> torch.Tensor:
    if isinstance(frame, torch.Tensor):
        t = frame.detach().cpu()
    else:
        import numpy as np

        arr = np.asarray(frame)
        if arr.dtype == np.object_:
            raise TypeError(f"Unsupported image frame element type: {type(frame).__name__}")
        t = torch.from_numpy(arr.copy())

    if t.ndim != 3:
        raise ValueError(f"Expected 3D RGB image, got shape {tuple(t.shape)}")
    if t.shape[0] == 3 and t.shape[-1] != 3:
        chw = t
    elif t.shape[-1] == 3:
        chw = t.permute(2, 0, 1)
    else:
        raise ValueError(f"Expected RGB image with 3 channels, got shape {tuple(t.shape)}")

    if chw.is_floating_point():
        f = chw.to(dtype=torch.float32)
        return f / 255.0 if float(f.max()) > 1.5 else f
    return chw.to(dtype=torch.float32) / 255.0


def _extract_xvla_frames(
    obs: Dict[str, Any],
    *,
    camera_keys: Sequence[str] = (),
) -> List[Any]:
    top_img_keys = [k for k, v in obs.items() if _is_image_field_key(k, v)]
    nested_containers = [ck for ck in ("video", "images", "image") if isinstance(obs.get(ck), dict)]
    has_nested_container = bool(nested_containers)
    if has_nested_container:
        if top_img_keys:
            raise KeyError(
                f"Ambiguous top-level camera key(s) {top_img_keys} alongside nested container {nested_containers}"
            )
        if len(nested_containers) > 1:
            raise KeyError(f"Ambiguous multiple nested camera containers {nested_containers}")

    raw_images = obs.get("images")
    if raw_images is not None and not isinstance(raw_images, (dict, str, bytes, bool)):
        extra_top = [k for k in top_img_keys if k != "images"]
        if extra_top:
            raise KeyError(f"Ambiguous extra camera key(s) {extra_top} alongside 'images'")
        if isinstance(raw_images, (list, tuple)):
            frames: List[Any] = []
            for item in raw_images:
                frames.extend(unpack_camera_frames(item))
            return frames
        return unpack_camera_frames(raw_images)

    is_openpi_payload = (
        not has_nested_container
        and "observation/image" in obs
        and not isinstance(obs["observation/image"], (dict, str, bytes, bool))
        and bool(top_img_keys)
        and all(k in _OPENPI_IMAGE_KEYS for k in top_img_keys)
    )
    if is_openpi_payload:
        main_frames = unpack_camera_frames(obs["observation/image"])
        wrist_groups = [
            unpack_camera_frames(obs[k])
            for k in _OPENPI_WRIST_KEYS
            if k in obs and obs[k] is not None and not isinstance(obs[k], (dict, str, bytes, bool))
        ]
        if (
            len(camera_keys) == 2
            and len(wrist_groups) == 1
            and _is_wrist_key(camera_keys[0])
            and not _is_wrist_key(camera_keys[1])
        ):
            return [*wrist_groups[0], *main_frames]
        frames = list(main_frames)
        for wg in wrist_groups:
            frames.extend(wg)
        return frames

    is_zero_indexed_top = (
        not has_nested_container
        and bool(top_img_keys)
        and all(_EXPLICIT_IMAGE_KEY_RE.match(k) is not None for k in top_img_keys)
        and any(int(_EXPLICIT_IMAGE_KEY_RE.match(k).group(1)) == 0 for k in top_img_keys)  # type: ignore[union-attr]
        and not any(ck.split(".")[-1].split("/")[-1] in ("image0", "image_0") for ck in camera_keys)
    )
    if camera_keys and not is_zero_indexed_top:
        src_d: Dict[str, Any] = obs
        in_sub = False
        for container_key in ("video", "images", "image"):
            sub = obs.get(container_key)
            if isinstance(sub, dict):
                src_d = sub
                in_sub = True
                break
        available_img_keys = (
            [
                k
                for k, v in src_d.items()
                if isinstance(k, str) and v is not None and not isinstance(v, (dict, str, bytes, bool))
            ]
            if in_sub
            else list(top_img_keys)
        )
        matched_keys: set[str] = set()
        declared_frames: List[Any] = []
        for ck in camera_keys:
            short_ck = ck.split(".")[-1].split("/")[-1]
            cands = (
                (ck, short_ck)
                if in_sub
                else (
                    ck,
                    f"observation.images.{short_ck}",
                    f"observation/{short_ck}",
                    f"video.{short_ck}",
                    short_ck,
                )
            )
            for cand in cands:
                if cand in src_d and cand not in matched_keys and src_d[cand] is not None:
                    val = src_d[cand]
                    if not isinstance(val, (dict, str, bytes, bool)):
                        matched_keys.add(cand)
                        declared_frames.extend(unpack_camera_frames(val))
                        break
        unmatched = [k for k in available_img_keys if k not in matched_keys]
        if declared_frames:
            if unmatched:
                raise KeyError(
                    f"Unrecognized camera key(s) {unmatched} in observation (expected subset of {list(camera_keys)})"
                )
            return declared_frames
        is_pure_numbered_top = (
            not in_sub
            and bool(top_img_keys)
            and all(_EXPLICIT_IMAGE_KEY_RE.match(k) is not None for k in top_img_keys)
        )
        if available_img_keys and not is_pure_numbered_top:
            raise KeyError(
                f"Observation camera key(s) {available_img_keys} did not match configured camera_keys {list(camera_keys)}"
            )

    numbered: List[Tuple[int, str]] = []
    for k in top_img_keys:
        m = _EXPLICIT_IMAGE_KEY_RE.match(k)
        if m is not None:
            numbered.append((int(m.group(1)), k))
    if numbered and not has_nested_container:
        numbered_names = {k for _idx, k in numbered}
        extra_top = [k for k in top_img_keys if k not in numbered_names]
        if extra_top == ["image"] and all(idx >= 1 for idx, _k in numbered):
            numbered.append((0, "image"))
            extra_top = []
        if extra_top:
            raise KeyError(f"Ambiguous extra camera key(s) {extra_top} alongside numbered {sorted(numbered_names)}")
        seen_idx = [idx for idx, _k in numbered]
        if len(seen_idx) != len(set(seen_idx)):
            raise KeyError(f"Duplicate numbered camera index in {sorted(top_img_keys)}")
        numbered.sort(key=lambda pair: pair[0])
        frames = []
        for _idx, k in numbered:
            frames.extend(unpack_camera_frames(obs[k]))
        return frames

    for container_key in ("images", "video", "image"):
        sub = obs.get(container_key)
        if isinstance(sub, dict):
            frames = []
            for k in sorted(sub):
                if sub[k] is not None and not isinstance(sub[k], (dict, str, bytes, bool)):
                    frames.extend(unpack_camera_frames(sub[k]))
            return frames

    def _role_rank(key: str) -> Tuple[int, str]:
        return (1, key) if _is_wrist_key(key) else (0, key)

    frames = []
    for k in sorted(top_img_keys, key=_role_rank):
        frames.extend(unpack_camera_frames(obs[k]))
    return frames


class XVLAProcessor(PolicyProcessor):
    """Multi-view [0, 1] image resizer and proprioception formatter for 2toINF and LeRobot X-VLA."""

    discrete_state_input: bool = False
    slow_state_input: bool = False

    def __init__(
        self,
        config: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
        embodiment_id: Optional[int] = None,
    ) -> None:
        if discrete_state_override is True:
            raise ValueError("X-VLA does not support discrete state prompt tokenization (--discrete-state)")
        self.ckpt_dir = ckpt_dir
        self.embodiment_tag = embodiment_tag
        init_kw: Dict[str, Any] = {}
        if embodiment_id is not None:
            init_kw["embodiment_id"] = int(embodiment_id)
        self.cfg = XVLAConfig.from_dict(config, checkpoint_dir=ckpt_dir, embodiment_tag=embodiment_tag, **init_kw)
        self._explicit_domain_override = embodiment_id is not None
        self._domain_locked = has_explicit_xvla_domain(
            config,
            ckpt_dir,
            embodiment_id=embodiment_id,
            embodiment_tag=embodiment_tag,
            num_domains=self.cfg.num_domains,
        )
        self._norm = LeRobotPolicyProcessor(
            config,
            ckpt_dir,
            discrete_state_override=False,
            embodiment_tag=None,
        )
        self.camera_keys = self._norm.camera_keys
        self.out_action_dim = self.cfg.action_dim
        n_act = config.get("n_action_steps")
        self.default_action_horizon = (
            int(n_act) if (n_act is not None and 0 < int(n_act) < self.cfg.chunk_size) else None
        )
        self._norm.out_action_dim = self.out_action_dim
        self._norm.default_action_horizon = self.default_action_horizon
        self.max_action_horizon = None
        self.expected_num_cameras = None

        pre_meta = resolve_xvla_preprocessor_meta(ckpt_dir, config=config, default_size=self.cfg.image_size)
        self._do_center_crop = pre_meta.do_center_crop
        self._crop_size = pre_meta.crop_size
        self._resize_size = pre_meta.resize_size
        self._resize_shortest = pre_meta.resize_shortest
        self._pad_resize = pre_meta.pad_resize

    @classmethod
    def validate_checkpoint_dir(cls, config: Dict[str, Any], ckpt_dir: Path) -> bool:
        return LeRobotPolicyProcessor.validate_checkpoint_dir(config, ckpt_dir)

    @classmethod
    def from_checkpoint(
        cls,
        config: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
        embodiment_id: Optional[int] = None,
    ) -> "XVLAProcessor":
        return cls(
            config,
            ckpt_dir,
            discrete_state_override=discrete_state_override,
            embodiment_tag=embodiment_tag,
            embodiment_id=embodiment_id,
        )

    def set_domain_id(self, domain_id: int) -> None:
        did = int(domain_id)
        if not (0 <= did < self.cfg.num_domains):
            raise ValueError(f"domain_id {did} out of range [0, {self.cfg.num_domains})")
        self.cfg.domain_id = did
        self.embodiment_tag = None
        self._explicit_domain_override = True
        self._domain_locked = True

    def model_init_kwargs(self) -> Dict[str, Any]:
        if self._explicit_domain_override:
            return {"domain_id": self.cfg.domain_id}
        if self.embodiment_tag is not None:
            return {"embodiment_tag": self.embodiment_tag}
        return {}

    def prompt_capacity_for(self, instruction: str) -> int:
        del instruction
        return self.cfg.prompt_len

    def _preprocess_single_view(self, frame: Any, target_h: int, target_w: int) -> torch.Tensor:
        chw = _to_chw_float01(frame).unsqueeze(0)
        _, _, h, w = chw.shape

        if self._pad_resize is not None:
            if (h, w) == (target_h, target_w):
                return chw.squeeze(0).clamp(0.0, 1.0)
            ratio = max(w / float(target_w), h / float(target_h))
            new_h = max(1, int(h / ratio))
            new_w = max(1, int(w / ratio))
            resized = F.interpolate(chw, size=(new_h, new_w), mode="bilinear", align_corners=False)
            pad_h = max(0, target_h - new_h)
            pad_w = max(0, target_w - new_w)
            mean_col = torch.tensor(self.cfg.image_mean, dtype=torch.float32).view(1, 3, 1, 1)
            canvas = mean_col.expand(1, 3, target_h, target_w).clone()
            canvas[:, :, pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized
            return canvas.squeeze(0).clamp(0.0, 1.0)

        if self._resize_shortest is not None:
            base_short = self._resize_shortest
            short = (
                max(min(target_h, target_w), int(round(base_short * target_h / float(max(1, self._crop_size[0])))))
                if self._do_center_crop
                else base_short
            )
            if h < w:
                new_h, new_w = short, int(round(w * short / float(h)))
            else:
                new_w, new_h = short, int(round(h * short / float(w)))
        elif self._do_center_crop:
            rh, rw = self._resize_size
            ch_cfg, cw_cfg = max(1, self._crop_size[0]), max(1, self._crop_size[1])
            new_h = max(target_h, int(round(rh * target_h / float(ch_cfg))))
            new_w = max(target_w, int(round(rw * target_w / float(cw_cfg))))
        else:
            new_h, new_w = target_h, target_w

        if (h, w) != (new_h, new_w):
            chw = F.interpolate(chw, size=(new_h, new_w), mode="bicubic", align_corners=False, antialias=True)
        if self._do_center_crop:
            top = max(0, (chw.size(2) - target_h) // 2)
            left = max(0, (chw.size(3) - target_w) // 2)
            chw = chw[:, :, top : top + target_h, left : left + target_w]
        if (chw.size(2), chw.size(3)) != (target_h, target_w):
            chw = F.interpolate(chw, size=(target_h, target_w), mode="bicubic", align_corners=False, antialias=True)
        return chw.squeeze(0).clamp(0.0, 1.0)

    def preprocess_observation(
        self,
        obs: Dict[str, Any],
        *,
        slow_obs_shape: Tuple[int, ...],
        fast_obs_shape: Tuple[int, ...] = (),
        fast_obs_is_noise: bool = False,
    ) -> ProcessedObservation:
        if obs.get("domain_id") is not None:
            req_did = int(obs["domain_id"])
            if not (0 <= req_did < self.cfg.num_domains):
                raise ValueError(f"Observation domain_id={req_did} out of range [0, {self.cfg.num_domains})")
            if self._domain_locked and req_did != self.cfg.domain_id:
                raise ValueError(
                    f"Observation domain_id={req_did} does not match configured X-VLA domain_id={self.cfg.domain_id}"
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
                        raise TypeError(f"Unsupported slow_obs element type: {type(raw_s).__name__}")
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
                frames = _extract_xvla_frames(obs, camera_keys=self.camera_keys)
                if frames:
                    if len(frames) > num_views:
                        raise ValueError(
                            f"Received {len(frames)} camera views, exceeding X-VLA configured num_views={num_views}"
                        )
                    proc_views = [self._preprocess_single_view(f, target_h, target_w) for f in frames]
                    if len(proc_views) < num_views:
                        pad = torch.full(
                            (num_views - len(proc_views), 3, target_h, target_w), -1.0, dtype=torch.float32
                        )
                        slow_obs = torch.cat([torch.stack(proc_views, dim=0), pad], dim=0)
                    else:
                        slow_obs = torch.stack(proc_views, dim=0)

        norm_state: Optional[torch.Tensor] = None
        fast_obs = _extract_direct_fast_obs(obs, fast_obs_shape)
        if fast_obs is None:
            raw_st = None
            for st_key in ("proprio", "observation.state", "observation/state", "state"):
                if st_key in obs and obs[st_key] is not None:
                    raw_st = obs[st_key]
                    break
            if raw_st is not None:
                norm_state = self._norm.normalize_state(_to_float32_1d_tensor(raw_st))
                if fast_obs_shape:
                    fast_obs = (
                        pad_or_truncate_fast_obs(norm_state, fast_obs_shape)
                        if self.cfg.use_proprio
                        else torch.zeros(fast_obs_shape, dtype=torch.float32)
                    )
            elif fast_obs_shape and not fast_obs_is_noise:
                if not self.cfg.use_proprio:
                    fast_obs = torch.zeros(fast_obs_shape, dtype=torch.float32)
                else:
                    raise ValueError(
                        "X-VLA observation is missing proprioception state "
                        "('proprio', 'observation.state', or 'state')"
                    )

        prompt: Optional[str] = None
        for p_key in ("language_instruction", "prompt", "task", "instruction", "language"):
            if p_key in obs and obs[p_key] is not None:
                prompt = unwrap_prompt_str(obs[p_key])
                break

        return ProcessedObservation(
            slow_obs=slow_obs,
            norm_state=norm_state,
            fast_obs=fast_obs,
            prompt=prompt,
        )

    def postprocess_actions(
        self,
        chunk: torch.Tensor,
        *,
        horizon: Optional[int] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        return self._norm.postprocess_actions(chunk, horizon=horizon, context=context)
