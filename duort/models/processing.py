"""Shared model-agnostic observation preprocessing and LeRobot normalizer primitives."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from safetensors import safe_open
import torch
import torch.nn.functional as F

from ..nvtx import nvtx_range
from .base import PolicyProcessor, ProcessedObservation


def _to_uint8_image_tensor(raw: Any, device: Optional[torch.device] = None) -> torch.Tensor:
    if isinstance(raw, torch.Tensor):
        t = raw.detach()
        dst = device if device is not None else t.device
        if t.device != dst:
            t = t.to(device=dst, non_blocking=(dst.type == "cuda"))
        if t.is_floating_point():
            return t.mul(255.0).clamp(0.0, 255.0).to(torch.uint8).contiguous()
        return t.to(torch.uint8).contiguous()
    import numpy as np

    arr = np.asarray(raw)
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = arr.astype(np.uint8)
    cpu_t = torch.from_numpy(arr.copy())
    if device is not None and device.type != "cpu":
        return cpu_t.to(device=device, non_blocking=True)
    return cpu_t


def _to_float32_1d_tensor(raw: Any) -> torch.Tensor:
    if isinstance(raw, torch.Tensor):
        return raw.detach().cpu().to(dtype=torch.float32).flatten().clone()
    import numpy as np

    return torch.from_numpy(np.asarray(raw, dtype=np.float32).reshape(-1).copy())


def _extract_direct_fast_obs(obs: Dict[str, Any], fast_obs_shape: Tuple[int, ...]) -> Optional[torch.Tensor]:
    raw_f = obs.get("fast_obs")
    if raw_f is None:
        return None
    if isinstance(raw_f, torch.Tensor):
        t = raw_f.detach().cpu().to(dtype=torch.float32).clone()
    else:
        import numpy as np

        t = torch.from_numpy(np.asarray(raw_f, dtype=np.float32).copy())
    if fast_obs_shape and tuple(t.shape) != tuple(fast_obs_shape):
        raise ValueError(f"Expected fast_obs of shape {tuple(fast_obs_shape)}, got {tuple(t.shape)}")
    return t


def pad_or_truncate_fast_obs(norm_state: torch.Tensor, fast_obs_shape: Tuple[int, ...]) -> torch.Tensor:
    target_dim = math.prod(fast_obs_shape)
    flat = norm_state.flatten()
    if flat.numel() < target_dim:
        flat = F.pad(flat, (0, target_dim - flat.numel()), value=0.0)
    else:
        flat = flat[:target_dim]
    return flat.view(fast_obs_shape)


def unwrap_prompt_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    if isinstance(val, bytes):
        return val.decode("utf-8")
    cur: Any = val
    while True:
        if isinstance(cur, (list, tuple)):
            if len(cur) == 0:
                raise ValueError("Empty language prompt container in observation")
            if len(cur) > 1:
                raise ValueError(f"Expected single prompt string per stream, got container of length {len(cur)}")
            cur = cur[0]
            continue
        if not isinstance(cur, torch.Tensor) and hasattr(cur, "ndim") and hasattr(cur, "size"):
            if cur.ndim > 0:
                n = int(cur.size)
                if n == 0:
                    raise ValueError("Empty language prompt container in observation")
                if n > 1:
                    raise ValueError(f"Expected single prompt string per stream, got container of length {n}")
                cur = cur.reshape(-1)[0]
                continue
            cur = cur.item()
            break
        break
    if isinstance(cur, str):
        return cur
    if isinstance(cur, bytes):
        return cur.decode("utf-8")
    raise TypeError(f"Expected string or bytes prompt in observation, got {type(cur).__name__}")


def unpack_camera_frames(val: Any) -> List[Any]:
    if isinstance(val, (list, tuple)):
        frames: List[Any] = []
        for item in val:
            frames.extend(unpack_camera_frames(item))
        return frames
    if isinstance(val, torch.Tensor):
        t = val.detach()
        if t.ndim == 5:
            if t.size(0) != 1:
                raise ValueError(f"Expected single-stream batch size 1 for 5D camera tensor, got shape {tuple(t.shape)}")
            t = t[0]
        if t.ndim == 4:
            return [t[i] for i in range(t.size(0))]
        return [t]
    import numpy as np

    arr_v = np.asarray(val)
    if arr_v.ndim == 5:
        if arr_v.shape[0] != 1:
            raise ValueError(f"Expected single-stream batch size 1 for 5D camera array, got shape {arr_v.shape}")
        arr_v = arr_v[0]
    if arr_v.ndim == 4:
        return [arr_v[i] for i in range(arr_v.shape[0])]
    if arr_v.ndim == 3:
        return [arr_v]
    return [val]


def extract_camera_tensor(
    obs: Dict[str, Any],
    slow_obs_shape: Tuple[int, ...],
    *,
    crop_fraction: Optional[float] = None,
    letter_box: bool = False,
    video_modality_keys: Sequence[str] = (),
    camera_keys: Sequence[str] = (),
    expected_num_cameras: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> Optional[torch.Tensor]:
    target_dev = torch.device(device) if device is not None else None
    raw_s = obs.get("slow_obs")
    if raw_s is not None:
        if isinstance(raw_s, torch.Tensor):
            t_s = raw_s.detach().to(device=target_dev).clone() if target_dev is not None else raw_s.detach().clone()
        else:
            import numpy as np

            t_s = torch.from_numpy(np.asarray(raw_s).copy())
            if target_dev is not None and target_dev.type != "cpu":
                t_s = t_s.to(device=target_dev)
        if slow_obs_shape and tuple(t_s.shape) != tuple(slow_obs_shape):
            raise ValueError(f"Expected slow_obs of shape {tuple(slow_obs_shape)}, got {tuple(t_s.shape)}")
        return t_s

    if len(slow_obs_shape) != 4:
        return None
    num_cams, channels, target_h, target_w = slow_obs_shape
    if channels != 3:
        return None

    def _append_per_view(dst: List[Any], views: List[List[Any]]) -> None:
        if len(views) > 1 and len({len(v) for v in views}) == 1 and len(views[0]) > 1:
            n_t = len(views[0])
            dst.extend(views[v][t] for t in range(n_t) for v in range(len(views)))
        else:
            for v_frames in views:
                dst.extend(v_frames)

    def _is_wrist_key(k: str) -> bool:
        kl = k.lower()
        return "wrist" in kl or "hand" in kl

    _OPENPI_WRIST_KEYS: Tuple[str, ...] = (
        "observation/wrist_image",
        "observation/left_wrist_image",
        "observation/wrist_image_left",
        "observation/right_wrist_image",
        "observation/wrist_image_right",
    )
    _OPENPI_IMAGE_KEYS = {"observation/image", *_OPENPI_WRIST_KEYS}

    ordered_keys: Tuple[str, ...] = tuple(video_modality_keys) or tuple(camera_keys)
    schema_cams = expected_num_cameras if expected_num_cameras is not None else len(ordered_keys)
    strict_schema = bool(ordered_keys) and schema_cams == num_cams
    raw_imgs: List[Any] = []

    has_video_dict = "video" in obs
    if has_video_dict and not isinstance(obs["video"], dict):
        raise TypeError(f"Expected 'video' observation entry to be a dict, got {type(obs['video']).__name__}")
    vid_dict = obs["video"] if has_video_dict else None
    has_video_dot = any(isinstance(k, str) and k.startswith("video.") for k in obs)
    nested_img_dict = (
        obs["images"]
        if isinstance(obs.get("images"), dict)
        else (obs["image"] if isinstance(obs.get("image"), dict) else None)
    )
    top_img_keys = [
        k
        for k, v in obs.items()
        if isinstance(k, str)
        and ("image" in k.lower() or k.startswith("video."))
        and "mask" not in k.lower()
        and "history" not in k.lower()
        and not isinstance(v, (dict, str, bytes, bool))
    ]
    openpi_wrists_present = [k for k in _OPENPI_WRIST_KEYS if k in obs]
    is_openpi_payload = (
        vid_dict is None
        and not has_video_dot
        and nested_img_dict is None
        and "observation/image" in obs
        and not isinstance(obs["observation/image"], (dict, str, bytes, bool))
        and bool(top_img_keys)
        and all(k in _OPENPI_IMAGE_KEYS for k in top_img_keys)
    )
    allow_openpi_fallback = is_openpi_payload and (
        not video_modality_keys
        or not strict_schema
        or not openpi_wrists_present
        or sum(1 for k in video_modality_keys if _is_wrist_key(k)) == len(openpi_wrists_present)
    )

    if ordered_keys:
        if vid_dict is not None:
            src_d: Dict[str, Any] = vid_dict
            in_sub_dict = True
        elif nested_img_dict is not None:
            src_d = nested_img_dict
            in_sub_dict = True
        else:
            src_d = obs
            in_sub_dict = False

        named_views: List[List[Any]] = []
        matched_cands: List[str] = []
        missing_cks: List[str] = []
        single_frame_views = expected_num_cameras is None or expected_num_cameras == len(ordered_keys)
        for ck in ordered_keys:
            short_ck = ck.split(".")[-1].split("/")[-1]
            raw_cands: Tuple[str, ...] = (
                (ck, short_ck)
                if in_sub_dict
                else (
                    ck,
                    f"video.{ck}",
                    f"video.{short_ck}",
                    f"observation/{ck}",
                    f"observation/{short_ck}",
                    f"observation.images.{short_ck}",
                    short_ck,
                )
            )
            cand_list: List[str] = []
            for cand in raw_cands:
                if cand not in cand_list:
                    cand_list.append(cand)
            found_cand: Optional[str] = None
            for cand_k in cand_list:
                if cand_k not in src_d or cand_k in matched_cands:
                    continue
                val_cand = src_d[cand_k]
                if isinstance(val_cand, (dict, str, bytes, bool)):
                    continue
                frames_cand = unpack_camera_frames(val_cand)
                if (
                    not in_sub_dict
                    and num_cams > 1
                    and cand_k in ("image", "images")
                    and (isinstance(val_cand, (list, tuple)) or (single_frame_views and len(frames_cand) > 1))
                ):
                    continue
                found_cand = cand_k
                named_views.append(frames_cand)
                matched_cands.append(found_cand)
                break
            if found_cand is None:
                missing_cks.append(str(ck))

        is_generic_container_only = (
            not in_sub_dict
            and bool(missing_cks)
            and all(c in ("image", "images") for c in matched_cands)
        )
        has_named_top_imgs = num_cams > 1 and any(k not in ("image", "images") for k in top_img_keys)
        explicit_video_mismatch = bool(video_modality_keys) and (
            has_video_dict or has_video_dot or has_named_top_imgs
        )
        if strict_schema:
            if not missing_cks:
                _append_per_view(raw_imgs, named_views)
            elif (
                (matched_cands and not is_generic_container_only) or explicit_video_mismatch
            ) and not allow_openpi_fallback:
                raise KeyError(
                    f"Missing required camera key(s) {missing_cks} in observation (expected {list(ordered_keys)})"
                )
        elif (
            (matched_cands and not is_generic_container_only) or has_video_dict or has_video_dot
        ) and not allow_openpi_fallback:
            if in_sub_dict:
                for k in sorted(src_d.keys()):
                    if k not in matched_cands and not isinstance(src_d[k], (dict, str, bytes, bool)):
                        named_views.append(unpack_camera_frames(src_d[k]))
            else:
                for k in sorted(top_img_keys):
                    if k not in matched_cands:
                        named_views.append(unpack_camera_frames(src_d[k]))
            _append_per_view(raw_imgs, named_views)

    if not raw_imgs and allow_openpi_fallback:
        main_frames = unpack_camera_frames(obs["observation/image"])
        wrist_groups = [unpack_camera_frames(obs[k]) for k in openpi_wrists_present]
        if (
            len(ordered_keys) == 2
            and len(wrist_groups) == 1
            and _is_wrist_key(ordered_keys[0])
            and not _is_wrist_key(ordered_keys[1])
        ):
            _append_per_view(raw_imgs, [wrist_groups[0], main_frames])
        else:
            _append_per_view(raw_imgs, [main_frames, *wrist_groups])

    if not raw_imgs:
        if "images" in obs or "image" in obs:
            imgs = obs["images"] if "images" in obs else obs["image"]
            if isinstance(imgs, dict):
                _append_per_view(raw_imgs, [unpack_camera_frames(imgs[k]) for k in sorted(imgs.keys())])
            elif isinstance(imgs, (list, tuple)):
                for item in imgs:
                    raw_imgs.extend(unpack_camera_frames(item))
            else:
                raw_imgs.extend(unpack_camera_frames(imgs))
        elif top_img_keys:
            _append_per_view(raw_imgs, [unpack_camera_frames(obs[k]) for k in sorted(top_img_keys)])

    if not raw_imgs:
        return None
    if len(raw_imgs) != num_cams:
        raise ValueError(
            f"Model expects {num_cams} camera image(s), got {len(raw_imgs)} in request "
            f"(pass --num-cameras {len(raw_imgs)} if serving a {len(raw_imgs)}-camera setup)"
        )

    with nvtx_range("duort.preprocess.extract_camera_tensor"):
        eff_dev = target_dev
        if eff_dev is None:
            for raw in raw_imgs:
                if isinstance(raw, torch.Tensor) and raw.is_cuda:
                    eff_dev = raw.device
                    break
        if eff_dev is None:
            eff_dev = torch.device("cpu")

        staged: List[Optional[torch.Tensor]] = [None] * num_cams
        resize_groups: Dict[Tuple[int, int], List[Tuple[int, torch.Tensor]]] = {}
        for idx, raw in enumerate(raw_imgs):
            t = _to_uint8_image_tensor(raw, device=eff_dev)
            if t.ndim != 3:
                raise ValueError(f"Expected 3D camera image, got shape {tuple(t.shape)}")
            if t.shape[-1] == 3 and t.shape[0] != 3:
                t = t.permute(2, 0, 1).contiguous()
            if letter_box and t.shape[1] != t.shape[2]:
                h_in, w_in = int(t.shape[1]), int(t.shape[2])
                max_dim = max(h_in, w_in)
                pad_top = (max_dim - h_in) // 2
                pad_bottom = max_dim - h_in - pad_top
                pad_left = (max_dim - w_in) // 2
                pad_right = max_dim - w_in - pad_left
                t = F.pad(t, (pad_left, pad_right, pad_top, pad_bottom), value=0)
            if crop_fraction is not None and 0.0 < crop_fraction < 1.0:
                ch = max(1, int(t.shape[1] * crop_fraction))
                cw = max(1, int(t.shape[2] * crop_fraction))
                y0 = (t.shape[1] - ch) // 2
                x0 = (t.shape[2] - cw) // 2
                t = t[:, y0 : y0 + ch, x0 : x0 + cw]
            h_cur, w_cur = int(t.shape[1]), int(t.shape[2])
            if h_cur != target_h or w_cur != target_w:
                resize_groups.setdefault((h_cur, w_cur), []).append((idx, t))
            else:
                staged[idx] = t

        for group in resize_groups.values():
            batch_in = torch.stack([item[1] for item in group], dim=0).float()
            resized = (
                F.interpolate(
                    batch_in,
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                .round()
                .clamp(0.0, 255.0)
                .to(torch.uint8)
            )
            for g_i, (cam_idx, _) in enumerate(group):
                staged[cam_idx] = resized[g_i]

        return torch.stack([t for t in staged if t is not None], dim=0)


class IdentityPolicyProcessor(PolicyProcessor):
    """Default passthrough processor for custom user architectures without external statistics."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
    ) -> None:
        cfg = config or {}
        default_disc = bool(cfg.get("discrete_state_input", False))
        self.discrete_state_input = (
            bool(discrete_state_override) if discrete_state_override is not None else default_disc
        )
        self.slow_state_input = self.discrete_state_input
        self.embodiment_tag = embodiment_tag
        out_feats = cfg.get("output_features", {})
        act_feat = out_feats.get("action", {}) if isinstance(out_feats, dict) else {}
        self.out_action_dim = (
            int(act_feat["shape"][0]) if isinstance(act_feat, dict) and "shape" in act_feat else None
        )
        self.default_action_horizon = None

    @classmethod
    def from_checkpoint(
        cls,
        config: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
    ) -> "IdentityPolicyProcessor":
        return cls(
            config,
            discrete_state_override=discrete_state_override,
            embodiment_tag=embodiment_tag,
        )

    def model_init_kwargs(self) -> Dict[str, Any]:
        return {"embodiment_tag": self.embodiment_tag} if self.embodiment_tag is not None else {}

    def preprocess_observation(
        self,
        obs: Dict[str, Any],
        *,
        slow_obs_shape: Tuple[int, ...],
        fast_obs_shape: Tuple[int, ...] = (),
        fast_obs_is_noise: bool = True,
    ) -> ProcessedObservation:
        slow_obs = extract_camera_tensor(
            obs,
            slow_obs_shape,
            camera_keys=self.camera_keys,
            expected_num_cameras=self.expected_num_cameras,
        )
        raw_state = obs.get("observation/state", obs.get("state"))
        norm_state = _to_float32_1d_tensor(raw_state) if raw_state is not None else None
        fast_obs = _extract_direct_fast_obs(obs, fast_obs_shape)
        if fast_obs is None and not fast_obs_is_noise:
            if norm_state is None:
                raise ValueError("Model requires state / fast_obs in observation dictionary")
            fast_obs = pad_or_truncate_fast_obs(norm_state, fast_obs_shape)
        prompt = unwrap_prompt_str(obs.get("prompt", obs.get("task", obs.get("language"))))
        return ProcessedObservation(
            slow_obs=slow_obs,
            norm_state=norm_state,
            fast_obs=fast_obs,
            prompt=prompt,
        )


def _inspect_lerobot_processor_json(json_path: Path, feature_type: str) -> Tuple[Optional[str], str, bool]:
    if not json_path.is_file():
        return None, "", False
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None, "", False
    fallback_state_file: Optional[str] = None
    matched_state_file: Optional[str] = None
    norm_mode = ""
    matched_norm_step = False
    for step in data.get("steps", []):
        if not isinstance(step, dict):
            continue
        sf = str(step["state_file"]) if step.get("state_file") else None
        reg_name = str(step.get("registry_name", "")).lower()
        if sf and fallback_state_file is None and ("normalizer" in reg_name or "normalizer" in sf.lower()):
            fallback_state_file = sf
        step_cfg = step.get("config")
        if isinstance(step_cfg, dict):
            nm = step_cfg.get("norm_map")
            if isinstance(nm, dict) and nm.get(feature_type) and not norm_mode:
                norm_mode = str(nm[feature_type])
                matched_norm_step = True
                if sf:
                    matched_state_file = sf
    resolved_sf = matched_state_file or fallback_state_file
    return resolved_sf, norm_mode, bool(matched_norm_step and resolved_sf is None)


def _extract_lerobot_safetensor_stats(
    st_path: Path,
    feature_name: str,
    norm_mode: str,
    *,
    embodiment_tag: Optional[str] = None,
    allow_absent_feature: bool = False,
) -> Tuple[str, Optional[torch.Tensor], Optional[torch.Tensor], Optional[str]]:
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        sanitized = feature_name.replace(".", "_")
        direct_prefixes = (feature_name, f"_buffer.{sanitized}", f"buffer.{feature_name}")
        prefix: Optional[str] = None
        resolved_tag: Optional[str] = None

        for cand in direct_prefixes:
            if any(k.startswith(f"{cand}.") for k in keys):
                prefix = cand
                break

        if prefix is None:
            tag_to_prefix: Dict[str, str] = {}
            for k in keys:
                for mid in (f".buffer.{feature_name}.", f"._buffer.{sanitized}."):
                    idx = k.find(mid)
                    if idx > 0:
                        tag = k[:idx]
                        tag_to_prefix[tag] = k[: idx + len(mid) - 1]
            if tag_to_prefix:
                if embodiment_tag is not None:
                    by_low = {t.lower(): t for t in tag_to_prefix}
                    if embodiment_tag in tag_to_prefix:
                        resolved_tag = embodiment_tag
                    elif embodiment_tag.lower() in by_low:
                        resolved_tag = by_low[embodiment_tag.lower()]
                    else:
                        avail = ", ".join(sorted(tag_to_prefix))
                        raise ValueError(
                            f"Embodiment/dataset tag {embodiment_tag!r} not found in {st_path} (available: {avail})"
                        )
                    prefix = tag_to_prefix[resolved_tag]
                elif len(tag_to_prefix) == 1:
                    resolved_tag, prefix = next(iter(tag_to_prefix.items()))
                else:
                    avail = ", ".join(sorted(tag_to_prefix))
                    raise ValueError(
                        f"Multi-dataset LeRobot checkpoint at {st_path.parent} requires "
                        f"--embodiment-tag <tag> (available: {avail})"
                    )

        if prefix is None:
            has_partial = any(feature_name in k or sanitized in k for k in keys)
            if allow_absent_feature and not has_partial:
                return "none", None, None, None
            raise KeyError(f"Unrecognized {feature_name} normalizer keys in {st_path}: {sorted(keys)}")

        if norm_mode == "MEAN_STD":
            ka, kb, mode = f"{prefix}.mean", f"{prefix}.std", "mean_std"
        elif norm_mode == "QUANTILES":
            ka, kb, mode = f"{prefix}.q01", f"{prefix}.q99", "quantiles"
        elif norm_mode == "MIN_MAX":
            ka, kb, mode = f"{prefix}.min", f"{prefix}.max", "quantiles"
        elif f"{prefix}.mean" in keys and f"{prefix}.std" in keys:
            ka, kb, mode = f"{prefix}.mean", f"{prefix}.std", "mean_std"
        elif f"{prefix}.q01" in keys and f"{prefix}.q99" in keys:
            ka, kb, mode = f"{prefix}.q01", f"{prefix}.q99", "quantiles"
        elif f"{prefix}.min" in keys and f"{prefix}.max" in keys:
            ka, kb, mode = f"{prefix}.min", f"{prefix}.max", "quantiles"
        else:
            raise KeyError(f"Unrecognized {feature_name} normalizer keys in {st_path}: {sorted(keys)}")

        if ka not in keys or kb not in keys:
            raise KeyError(f"Missing {ka} / {kb} in {st_path}")
        return mode, f.get_tensor(ka).float(), f.get_tensor(kb).float(), resolved_tag


class LeRobotPolicyProcessor(PolicyProcessor):
    """Shared processor for LeRobot / OpenPI checkpoints using ``norm_stats.json`` or preprocessor safetensors."""

    default_discrete_state: bool = False
    default_slow_state_input: bool = False

    def __init__(
        self,
        config: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
    ) -> None:
        default_disc = bool(config.get("discrete_state_input", self.default_discrete_state))
        self.discrete_state_input = (
            bool(discrete_state_override) if discrete_state_override is not None else default_disc
        )
        self.slow_state_input = self.discrete_state_input or self.default_slow_state_input
        self.embodiment_tag: Optional[str] = None
        in_feats = config.get("input_features", {})
        if isinstance(in_feats, dict):
            vis_keys = tuple(
                str(k)
                for k, v in in_feats.items()
                if isinstance(v, dict) and v.get("type") == "VISUAL" and "empty_camera" not in str(k)
            )
            self.camera_keys = vis_keys
            self.expected_num_cameras = len(vis_keys) if vis_keys else None
        out_feats = config.get("output_features", {})
        act_feat = out_feats.get("action", {}) if isinstance(out_feats, dict) else {}
        self.out_action_dim = (
            int(act_feat["shape"][0]) if isinstance(act_feat, dict) and "shape" in act_feat else None
        )
        self.default_action_horizon = None

        self.state_mode = "none"
        self.action_mode = "none"
        self._st_a: Optional[torch.Tensor] = None
        self._st_b: Optional[torch.Tensor] = None
        self._ac_a: Optional[torch.Tensor] = None
        self._ac_b: Optional[torch.Tensor] = None

        norm_map = config.get("normalization_mapping") or {}
        cfg_state_norm = str(norm_map.get("STATE", "")) if isinstance(norm_map, dict) else ""
        cfg_action_norm = str(norm_map.get("ACTION", "")) if isinstance(norm_map, dict) else ""
        exp_pre, json_state_norm, stateless_pre = _inspect_lerobot_processor_json(
            ckpt_dir / "policy_preprocessor.json", "STATE"
        )
        exp_post, json_action_norm, stateless_post = _inspect_lerobot_processor_json(
            ckpt_dir / "policy_postprocessor.json", "ACTION"
        )
        state_norm = cfg_state_norm or json_state_norm
        action_norm = cfg_action_norm or json_action_norm

        norm_json = ckpt_dir / "norm_stats.json"
        pre_files = sorted(ckpt_dir.glob("policy_preprocessor_*_normalizer*.safetensors"))
        post_files = sorted(ckpt_dir.glob("policy_postprocessor_*_unnormalizer*.safetensors"))
        resolved_tag: Optional[str] = None

        if norm_json.is_file():
            raw = json.loads(norm_json.read_text(encoding="utf-8"))
            ns = raw.get("norm_stats", raw)
            st_ns = ns.get("state", {})
            ac_ns = ns.get("actions", {})

            if st_ns and state_norm != "IDENTITY":
                if state_norm == "MEAN_STD" or ("q01" not in st_ns and "mean" in st_ns):
                    if "mean" not in st_ns or "std" not in st_ns:
                        raise KeyError(f"Missing state.mean/std in {norm_json}")
                    self._st_a = torch.tensor(st_ns["mean"], dtype=torch.float32)
                    self._st_b = torch.tensor(st_ns["std"], dtype=torch.float32)
                    self.state_mode = "mean_std"
                elif "q01" in st_ns and "q99" in st_ns:
                    self._st_a = torch.tensor(st_ns["q01"], dtype=torch.float32)
                    self._st_b = torch.tensor(st_ns["q99"], dtype=torch.float32)
                    self.state_mode = "quantiles"
                elif state_norm in ("QUANTILES", "MIN_MAX"):
                    raise KeyError(f"Missing state.q01/q99 in {norm_json}")

            if ac_ns and action_norm != "IDENTITY":
                if action_norm == "MEAN_STD" or ("q01" not in ac_ns and "mean" in ac_ns):
                    if "mean" not in ac_ns or "std" not in ac_ns:
                        raise KeyError(f"Missing actions.mean/std in {norm_json}")
                    self._ac_a = torch.tensor(ac_ns["mean"], dtype=torch.float32)
                    self._ac_b = torch.tensor(ac_ns["std"], dtype=torch.float32)
                    self.action_mode = "mean_std"
                elif "q01" in ac_ns and "q99" in ac_ns:
                    self._ac_a = torch.tensor(ac_ns["q01"], dtype=torch.float32)
                    self._ac_b = torch.tensor(ac_ns["q99"], dtype=torch.float32)
                    self.action_mode = "quantiles"
                else:
                    raise KeyError(f"Missing actions.q01/q99 in {norm_json}")
        else:
            pre_path: Optional[Path] = None
            if exp_pre:
                cand_pre = ckpt_dir / exp_pre
                if cand_pre.is_file():
                    pre_path = cand_pre
            elif pre_files:
                pre_path = pre_files[0]

            post_path: Optional[Path] = None
            if exp_post:
                cand_post = ckpt_dir / exp_post
                if cand_post.is_file():
                    post_path = cand_post
            elif post_files:
                post_path = post_files[0]

            if state_norm != "IDENTITY":
                if pre_path is not None:
                    self.state_mode, self._st_a, self._st_b, st_tag = _extract_lerobot_safetensor_stats(
                        pre_path,
                        "observation.state",
                        state_norm,
                        embodiment_tag=embodiment_tag,
                        allow_absent_feature=True,
                    )
                    if st_tag is not None:
                        resolved_tag = st_tag
                elif not stateless_pre and (exp_pre or state_norm in ("QUANTILES", "MEAN_STD", "MIN_MAX")):
                    raise FileNotFoundError(
                        f"Checkpoint {ckpt_dir} declares state normalization "
                        f"({exp_pre or state_norm}), but preprocessor stats file is missing"
                    )

            if action_norm != "IDENTITY":
                if post_path is not None:
                    self.action_mode, self._ac_a, self._ac_b, ac_tag = _extract_lerobot_safetensor_stats(
                        post_path,
                        "action",
                        action_norm,
                        embodiment_tag=embodiment_tag,
                        allow_absent_feature=False,
                    )
                    if ac_tag is not None:
                        resolved_tag = ac_tag
                elif not stateless_post and (exp_post or action_norm in ("QUANTILES", "MEAN_STD", "MIN_MAX")):
                    raise FileNotFoundError(
                        f"Checkpoint {ckpt_dir} declares action normalization "
                        f"({exp_post or action_norm}), but postprocessor stats file is missing"
                    )

        if embodiment_tag is not None and resolved_tag is None:
            raise ValueError(
                f"Checkpoint at {ckpt_dir} is single-dataset and does not accept embodiment_tag={embodiment_tag!r}"
            )
        self.embodiment_tag = resolved_tag
        if self._ac_a is not None and self._ac_a.numel() > 0 and (resolved_tag is not None or self.out_action_dim is None):
            self.out_action_dim = int(self._ac_a.size(-1))

    def model_init_kwargs(self) -> Dict[str, Any]:
        if self.embodiment_tag is None:
            return {}
        kw: Dict[str, Any] = {"embodiment_tag": self.embodiment_tag}
        if self.out_action_dim is not None:
            kw["action_dim"] = self.out_action_dim
        return kw

    @classmethod
    def validate_checkpoint_dir(cls, config: Dict[str, Any], ckpt_dir: Path) -> bool:
        for proc_name in ("policy_preprocessor.json", "policy_postprocessor.json"):
            proc_p = ckpt_dir / proc_name
            if proc_p.is_file():
                try:
                    steps = json.loads(proc_p.read_text(encoding="utf-8")).get("steps", [])
                except Exception:
                    return False
                for step in steps:
                    if isinstance(step, dict) and step.get("state_file"):
                        if not (ckpt_dir / str(step["state_file"])).is_file():
                            return False
        return True

    @classmethod
    def from_checkpoint(
        cls,
        config: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
    ) -> "LeRobotPolicyProcessor":
        return cls(
            config,
            ckpt_dir,
            discrete_state_override=discrete_state_override,
            embodiment_tag=embodiment_tag,
        )

    def normalize_state(self, st: torch.Tensor) -> torch.Tensor:
        st = st.float().flatten()
        if self.state_mode == "quantiles" and self._st_a is not None and self._st_b is not None:
            d = min(st.numel(), self._st_a.numel())
            out = st.clone()
            out[:d] = (st[:d] - self._st_a[:d]) / (self._st_b[:d] - self._st_a[:d] + 1e-6) * 2.0 - 1.0
            return out
        if self.state_mode == "mean_std" and self._st_a is not None and self._st_b is not None:
            d = min(st.numel(), self._st_a.numel())
            out = st.clone()
            out[:d] = (st[:d] - self._st_a[:d]) / (self._st_b[:d] + 1e-8)
            return out
        return st

    def preprocess_observation(
        self,
        obs: Dict[str, Any],
        *,
        slow_obs_shape: Tuple[int, ...],
        fast_obs_shape: Tuple[int, ...] = (),
        fast_obs_is_noise: bool = True,
    ) -> ProcessedObservation:
        with nvtx_range("duort.preprocess.observation"):
            slow_obs = extract_camera_tensor(
                obs,
                slow_obs_shape,
                camera_keys=self.camera_keys,
                expected_num_cameras=self.expected_num_cameras,
            )
            raw_state = obs.get("observation/state", obs.get("state"))
            norm_state = self.normalize_state(_to_float32_1d_tensor(raw_state)) if raw_state is not None else None
            fast_obs = _extract_direct_fast_obs(obs, fast_obs_shape)
            if fast_obs is None and not fast_obs_is_noise:
                if norm_state is None:
                    raise ValueError("Model requires state / fast_obs in request dictionary")
                fast_obs = pad_or_truncate_fast_obs(norm_state, fast_obs_shape)
            prompt = unwrap_prompt_str(obs.get("prompt", obs.get("task", obs.get("language"))))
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
        with nvtx_range("duort.postprocess.actions"):
            out = super().postprocess_actions(chunk, horizon=horizon, context=context)
            if self.action_mode == "quantiles" and self._ac_a is not None and self._ac_b is not None:
                d = min(out.size(-1), self._ac_a.numel())
                out = out.clone()
                out[:, :d] = (out[:, :d] + 1.0) * 0.5 * (self._ac_b[:d] - self._ac_a[:d] + 1e-6) + self._ac_a[:d]
            elif self.action_mode == "mean_std" and self._ac_a is not None and self._ac_b is not None:
                d = min(out.size(-1), self._ac_a.numel())
                out = out.clone()
                out[:, :d] = out[:, :d] * (self._ac_b[:d] + 1e-8) + self._ac_a[:d]
            return out
