from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from safetensors import safe_open
import torch

from ..base import validate_fast_precision
from ..hub import download_hf_file, resolve_checkpoint

_DEFAULT_TOKENIZER_REPO = "allenai/MolmoAct2-LIBERO"
_HALF_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
_HALF_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)


def _cfg_val(d: Mapping[str, Any], key: str, default: Any = None) -> Any:
    val = d.get(key)
    return default if val is None else val


def _round_up_multiple(value: int, multiple_of: int) -> int:
    if multiple_of <= 0:
        return value
    return int(math.ceil(value / float(multiple_of)) * multiple_of)


def _to_f32_tensor(value: Any) -> Optional[torch.Tensor]:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().to(dtype=torch.float32)
    return torch.as_tensor(value, dtype=torch.float32)


def _to_bool_mask(value: Any, fallback_like: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if value is None:
        return None
    mask = value.detach().cpu().to(dtype=torch.bool) if isinstance(value, torch.Tensor) else torch.as_tensor(value, dtype=torch.bool)
    if fallback_like is not None and mask.shape != fallback_like.shape:
        mask = mask.expand_as(fallback_like)
    return mask


def _feature_dim_from_stats(stats: Optional[Mapping[str, Any]]) -> Optional[int]:
    if not isinstance(stats, Mapping):
        return None
    for key in ("mean", "std", "min", "max", "q01", "q99", "q10", "q90", "mask"):
        val = stats.get(key)
        if val is None:
            continue
        t = val if isinstance(val, torch.Tensor) else torch.as_tensor(val)
        if t.ndim >= 1:
            return int(t.shape[-1])
    names = stats.get("names")
    if isinstance(names, Sequence) and not isinstance(names, (str, bytes)) and len(names) > 0:
        return int(len(names))
    return None


class MolmoAct2FeatureNormalizer:
    """Per-tag state/action normalizer matching MolmoAct2's ``norm_stats.json`` modes."""

    def __init__(
        self,
        *,
        mode: str,
        mean: Optional[torch.Tensor] = None,
        std: Optional[torch.Tensor] = None,
        min_val: Optional[torch.Tensor] = None,
        max_val: Optional[torch.Tensor] = None,
        q_low: Optional[torch.Tensor] = None,
        q_high: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        zero_mask: Optional[torch.Tensor] = None,
    ) -> None:
        if mode not in ("none", "mean_std", "min_max", "q01_q99", "q10_q90"):
            raise ValueError(f"Unsupported MolmoAct2 normalization mode {mode!r}")
        self.mode = mode
        self.mean = mean
        self.std = std
        self.min_val = min_val
        self.max_val = max_val
        self.q_low = q_low
        self.q_high = q_high
        self.mask = mask
        self.zero_mask = zero_mask

    @classmethod
    def from_stats(cls, stats: Optional[Mapping[str, Any]], mode: str) -> Optional["MolmoAct2FeatureNormalizer"]:
        if stats is None:
            return None
        raw_mask = stats.get("mask") if isinstance(stats, Mapping) else None
        if mode == "none":
            fallback = None
            for k in ("mean", "std", "min", "max", "q01", "q99", "q10", "q90", "mask"):
                fallback = _to_f32_tensor(stats.get(k))
                if fallback is not None:
                    break
            return cls(mode=mode, mask=_to_bool_mask(raw_mask, fallback))
        if mode == "mean_std":
            mean = _to_f32_tensor(stats.get("mean"))
            std = _to_f32_tensor(stats.get("std"))
            if mean is None or std is None:
                raise ValueError("MolmoAct2 norm_mode='mean_std' requires mean and std stats")
            return cls(mode=mode, mean=mean, std=std, mask=_to_bool_mask(raw_mask, mean))
        if mode == "min_max":
            lo = _to_f32_tensor(stats.get("min"))
            hi = _to_f32_tensor(stats.get("max"))
            if lo is None or hi is None:
                raise ValueError("MolmoAct2 norm_mode='min_max' requires min and max stats")
            return cls(
                mode=mode,
                min_val=lo,
                max_val=hi,
                mask=_to_bool_mask(raw_mask, lo),
                zero_mask=(lo == hi),
            )
        if mode in ("q01_q99", "q10_q90"):
            lk, hk = ("q01", "q99") if mode == "q01_q99" else ("q10", "q90")
            ql = _to_f32_tensor(stats.get(lk))
            qh = _to_f32_tensor(stats.get(hk))
            if ql is None or qh is None:
                raise ValueError(f"MolmoAct2 norm_mode={mode!r} requires {lk} and {hk} stats")
            lo = _to_f32_tensor(stats.get("min"))
            hi = _to_f32_tensor(stats.get("max"))
            fb = lo if lo is not None else ql
            z_mask = None if (lo is None or hi is None) else (lo == hi)
            return cls(
                mode=mode,
                min_val=lo,
                max_val=hi,
                q_low=ql,
                q_high=qh,
                mask=_to_bool_mask(raw_mask, fb),
                zero_mask=z_mask,
            )
        raise ValueError(f"Unsupported MolmoAct2 normalization mode {mode!r}")

    def normalize(self, x: Any) -> Any:
        arr = _to_f32_tensor(x)
        if arr is None:
            return None
        eps = 1e-6
        if self.mode == "none":
            normed = arr
        elif self.mode == "mean_std":
            assert self.mean is not None and self.std is not None
            normed = (arr - self.mean) / torch.clamp(self.std, min=eps)
        elif self.mode == "min_max":
            assert self.min_val is not None and self.max_val is not None
            normed = 2.0 * (arr - self.min_val) / torch.clamp(self.max_val - self.min_val, min=eps) - 1.0
        else:
            assert self.q_low is not None and self.q_high is not None
            normed = 2.0 * (arr - self.q_low) / torch.clamp(self.q_high - self.q_low, min=eps) - 1.0
        if self.mode in ("min_max", "q01_q99", "q10_q90"):
            normed = torch.clamp(normed, -1.0, 1.0)
        if self.mask is not None:
            normed = torch.where(self.mask, normed, arr)
        if self.zero_mask is not None:
            normed = torch.where(self.zero_mask, torch.zeros_like(normed), normed)
        if isinstance(x, torch.Tensor):
            return normed.to(device=x.device, dtype=x.dtype)
        import numpy as np

        return normed.numpy().astype(np.float32, copy=False)

    def unnormalize(self, x: Any) -> Any:
        arr = _to_f32_tensor(x)
        if arr is None:
            return None
        raw = torch.clamp(arr, -1.0, 1.0) if self.mode in ("min_max", "q01_q99", "q10_q90") else arr
        if self.mode == "none":
            out = raw
        elif self.mode == "mean_std":
            assert self.mean is not None and self.std is not None
            out = raw * self.std + self.mean
        elif self.mode == "min_max":
            assert self.min_val is not None and self.max_val is not None
            out = (raw + 1.0) * (self.max_val - self.min_val) / 2.0 + self.min_val
        else:
            assert self.q_low is not None and self.q_high is not None
            out = (raw + 1.0) * (self.q_high - self.q_low) / 2.0 + self.q_low
        if self.mask is not None:
            out = torch.where(self.mask, out, raw)
        if isinstance(x, torch.Tensor):
            return out.to(device=x.device, dtype=x.dtype)
        import numpy as np

        return out.numpy().astype(np.float32, copy=False)


_LEROBOT_NORM_MODE_MAP: Dict[str, str] = {
    "QUANTILES": "q01_q99",
    "QUANTILE10": "q10_q90",
    "MIN_MAX": "min_max",
    "MEAN_STD": "mean_std",
    "IDENTITY": "none",
}


def _extract_safetensors_feature_stats(
    st_path: Path,
    feature_key: str,
    norm_mode: str,
) -> Dict[str, Any]:
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing LeRobot normalizer safetensors file: {st_path}")
    prefix = f"{feature_key}."
    out: Dict[str, Any] = {"norm_mode": norm_mode}
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            if not k.startswith(prefix):
                continue
            field = k[len(prefix) :]
            if field in ("min", "max", "mean", "std", "q01", "q99", "q10", "q90"):
                out[field] = f.get_tensor(k).detach().cpu().to(dtype=torch.float32)
            elif field == "mask":
                out["mask"] = f.get_tensor(k).detach().cpu().to(dtype=torch.float32) > 0.5
    return out


def _parse_joint_frame_transform(
    step_cfg: Mapping[str, Any],
    fallback_cfg: Mapping[str, Any],
) -> Optional[Tuple[Tuple[float, ...], Tuple[float, ...]]]:
    raw_signs = step_cfg.get("joint_signs") if "joint_signs" in step_cfg else fallback_cfg.get("joint_signs")
    raw_offsets = step_cfg.get("joint_offsets") if "joint_offsets" in step_cfg else fallback_cfg.get("joint_offsets")
    if raw_signs is None and raw_offsets is None:
        return None
    if raw_signs is not None and (not isinstance(raw_signs, Sequence) or isinstance(raw_signs, (str, bytes))):
        raise ValueError(f"joint_signs must be a numeric sequence, got {type(raw_signs).__name__}")
    if raw_offsets is not None and (not isinstance(raw_offsets, Sequence) or isinstance(raw_offsets, (str, bytes))):
        raise ValueError(f"joint_offsets must be a numeric sequence, got {type(raw_offsets).__name__}")
    if raw_signs is not None and raw_offsets is not None and len(raw_signs) != len(raw_offsets):
        raise ValueError(
            f"joint_signs length ({len(raw_signs)}) must match joint_offsets length ({len(raw_offsets)})"
        )
    n = len(raw_signs) if raw_signs is not None else len(raw_offsets)  # type: ignore[arg-type]
    if n == 0:
        return None
    signs = tuple(float(x) for x in raw_signs) if raw_signs is not None else (1.0,) * n
    offsets = tuple(float(x) for x in raw_offsets) if raw_offsets is not None else (0.0,) * n
    return signs, offsets


def _load_lerobot_molmoact2_stats_payload(
    checkpoint_dir: Path,
    meta_source: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    pre_p = checkpoint_dir / "policy_preprocessor.json"
    post_p = checkpoint_dir / "policy_postprocessor.json"
    if not (pre_p.is_file() and post_p.is_file()):
        return None
    pre_j = json.loads(pre_p.read_text(encoding="utf-8"))
    post_j = json.loads(post_p.read_text(encoding="utf-8"))
    pre_steps = pre_j.get("steps") if isinstance(pre_j, Mapping) else None
    post_steps = post_j.get("steps") if isinstance(post_j, Mapping) else None
    if not isinstance(pre_steps, list) or not isinstance(post_steps, list):
        raise ValueError(f"Malformed LeRobot processor JSON in {checkpoint_dir}")

    pre_norm_step: Optional[Mapping[str, Any]] = None
    pack_cfg: Mapping[str, Any] = {}
    st_frame_cfg: Mapping[str, Any] = {}
    for st in pre_steps:
        if not isinstance(st, Mapping):
            continue
        rname = str(st.get("registry_name", ""))
        if rname in ("molmoact2_masked_normalizer", "normalizer_processor") and st.get("state_file"):
            pre_norm_step = st
        elif rname == "molmoact2_pack_inputs" and isinstance(st.get("config"), Mapping):
            pack_cfg = st["config"]
        elif rname == "molmoact2_state_frame_transform" and isinstance(st.get("config"), Mapping):
            st_frame_cfg = st["config"]

    post_norm_step: Optional[Mapping[str, Any]] = None
    ac_frame_cfg: Mapping[str, Any] = {}
    for st in post_steps:
        if not isinstance(st, Mapping):
            continue
        rname = str(st.get("registry_name", ""))
        if rname in ("molmoact2_masked_unnormalizer", "unnormalizer_processor") and st.get("state_file"):
            post_norm_step = st
        elif rname == "molmoact2_action_frame_transform" and isinstance(st.get("config"), Mapping):
            ac_frame_cfg = st["config"]

    if pre_norm_step is None or post_norm_step is None:
        raise ValueError(f"LeRobot MolmoAct2 processor JSON in {checkpoint_dir} is missing normalizer state_file steps")

    src = meta_source if isinstance(meta_source, Mapping) else {}
    pre_cfg = pre_norm_step.get("config") if isinstance(pre_norm_step.get("config"), Mapping) else {}
    post_cfg = post_norm_step.get("config") if isinstance(post_norm_step.get("config"), Mapping) else {}
    pre_nmap = pre_cfg.get("norm_map") if isinstance(pre_cfg.get("norm_map"), Mapping) else {}
    post_nmap = post_cfg.get("norm_map") if isinstance(post_cfg.get("norm_map"), Mapping) else pre_nmap

    raw_st_mode = str(pre_nmap.get("STATE", "QUANTILES")).upper()
    raw_ac_mode = str(post_nmap.get("ACTION", pre_nmap.get("ACTION", "QUANTILES"))).upper()
    if raw_st_mode not in _LEROBOT_NORM_MODE_MAP or raw_ac_mode not in _LEROBOT_NORM_MODE_MAP:
        raise ValueError(f"Unsupported LeRobot MolmoAct2 norm_map modes {(raw_st_mode, raw_ac_mode)}")
    st_mode = _LEROBOT_NORM_MODE_MAP[raw_st_mode]
    ac_mode = _LEROBOT_NORM_MODE_MAP[raw_ac_mode]

    st_stats = _extract_safetensors_feature_stats(
        checkpoint_dir / str(pre_norm_step["state_file"]), "observation.state", st_mode
    )
    ac_stats = _extract_safetensors_feature_stats(
        checkpoint_dir / str(post_norm_step["state_file"]), "action", ac_mode
    )

    cam_keys_raw = src.get("image_keys") or pack_cfg.get("image_keys")
    if isinstance(cam_keys_raw, Sequence) and not isinstance(cam_keys_raw, (str, bytes)) and cam_keys_raw:
        cam_keys = [str(x) for x in cam_keys_raw]
    else:
        feats = src.get("input_features") or pre_cfg.get("features") or {}
        cam_keys = [
            str(k)
            for k, v in (feats.items() if isinstance(feats, Mapping) else ())
            if isinstance(v, Mapping) and str(v.get("type", "")).upper() == "VISUAL"
        ]

    st_ft = _parse_joint_frame_transform(st_frame_cfg, src)
    ac_ft = _parse_joint_frame_transform(ac_frame_cfg, src)
    allow_fallback = bool(
        pack_cfg["allow_image_key_fallback"]
        if "allow_image_key_fallback" in pack_cfg
        else src.get("allow_image_key_fallback", False)
    )

    tag_name = str(src.get("norm_tag") or "lerobot")
    tag_entry: Dict[str, Any] = {
        "camera_keys": cam_keys,
        "allow_image_key_fallback": allow_fallback,
        "setup_type": str(src.get("setup_type") if src.get("setup_type") is not None else pack_cfg.get("setup_type", "")),
        "control_mode": str(
            src.get("control_mode") if src.get("control_mode") is not None else pack_cfg.get("control_mode", "")
        ),
        "state_stats": st_stats,
        "action_stats": ac_stats,
    }
    if st_ft is not None:
        tag_entry["state_frame_transform"] = st_ft
    if ac_ft is not None:
        tag_entry["action_frame_transform"] = ac_ft
    chunk_val = src.get("chunk_size") if src.get("chunk_size") is not None else pack_cfg.get("chunk_size")
    if chunk_val is not None:
        tag_entry["action_horizon"] = int(chunk_val)
    if src.get("n_action_steps") is not None:
        tag_entry["n_action_steps"] = int(src["n_action_steps"])
    return {"norm_mode": st_mode, "metadata_by_tag": {tag_name: tag_entry}}


class MolmoAct2RobotStats:
    """Multi-tag robot metadata & normalization table loaded from ``norm_stats.json`` or LeRobot processors."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.norm_mode = str(payload.get("norm_mode", "min_max"))
        self.metadata_by_tag: Dict[str, Dict[str, Any]] = {
            str(tag): dict(meta or {}) for tag, meta in dict(payload.get("metadata_by_tag") or {}).items()
        }
        self.action_normalizers: Dict[str, Optional[MolmoAct2FeatureNormalizer]] = {}
        self.state_normalizers: Dict[str, Optional[MolmoAct2FeatureNormalizer]] = {}
        self.state_frame_transforms: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        self.action_frame_transforms: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for tag, meta in self.metadata_by_tag.items():
            ac_raw = meta.get("action_stats")
            if isinstance(ac_raw, Mapping):
                ac_mode = str(ac_raw.get("norm_mode") or self.norm_mode)
                self.action_normalizers[tag] = MolmoAct2FeatureNormalizer.from_stats(ac_raw, ac_mode)
            st_raw = meta.get("state_stats")
            if isinstance(st_raw, Mapping):
                st_mode = str(st_raw.get("norm_mode") or self.norm_mode)
                self.state_normalizers[tag] = MolmoAct2FeatureNormalizer.from_stats(st_raw, st_mode)
            st_ft = meta.get("state_frame_transform")
            if st_ft is None and ("joint_signs" in meta or "joint_offsets" in meta):
                st_ft = _parse_joint_frame_transform(meta, {})
            if st_ft is not None:
                self.state_frame_transforms[tag] = (
                    torch.tensor(st_ft[0], dtype=torch.float32),
                    torch.tensor(st_ft[1], dtype=torch.float32),
                )
            ac_ft = meta.get("action_frame_transform")
            if ac_ft is None and ("joint_signs" in meta or "joint_offsets" in meta):
                ac_ft = _parse_joint_frame_transform(meta, {})
            if ac_ft is not None:
                self.action_frame_transforms[tag] = (
                    torch.tensor(ac_ft[0], dtype=torch.float32),
                    torch.tensor(ac_ft[1], dtype=torch.float32),
                )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: Optional[Path],
        config: Optional[Mapping[str, Any]] = None,
        *,
        wrapper_meta: Optional[Mapping[str, Any]] = None,
    ) -> Optional["MolmoAct2RobotStats"]:
        if checkpoint_dir is None:
            return None
        fname = str(_cfg_val(config, "norm_stats_filename", "norm_stats.json")) if config is not None else "norm_stats.json"
        stats_p = checkpoint_dir / fname
        if stats_p.is_file():
            raw = json.loads(stats_p.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or not isinstance(raw.get("metadata_by_tag"), Mapping):
                raise ValueError(f"Malformed MolmoAct2 norm_stats JSON in {stats_p}: expected 'metadata_by_tag' mapping")
            return cls(raw)
        lr_payload = _load_lerobot_molmoact2_stats_payload(checkpoint_dir, wrapper_meta or config)
        if lr_payload is not None:
            return cls(lr_payload)
        return None

    def resolve_tag(self, requested_tag: Optional[str] = None, *, allow_unselected: bool = False) -> Optional[str]:
        if not self.metadata_by_tag:
            return None
        tag_str = str(requested_tag or "").strip()
        if tag_str:
            if tag_str in self.metadata_by_tag:
                return tag_str
            by_low = {t.lower(): t for t in self.metadata_by_tag}
            if tag_str.lower() in by_low:
                return by_low[tag_str.lower()]
            allowed = ", ".join(sorted(self.metadata_by_tag))
            raise ValueError(f"Unknown MolmoAct2 norm_tag / embodiment_tag {tag_str!r} (available: {allowed})")
        if len(self.metadata_by_tag) == 1:
            return next(iter(self.metadata_by_tag))
        if allow_unselected:
            return None
        allowed = ", ".join(sorted(self.metadata_by_tag))
        raise ValueError(
            f"Multi-embodiment MolmoAct2 checkpoint requires --embodiment-tag <tag> (available: {allowed})"
        )

    def get_metadata(self, tag: Optional[str]) -> Dict[str, Any]:
        if tag is None:
            return {}
        return dict(self.metadata_by_tag.get(tag, {}) or {})

    def normalize_state(self, state: Any, tag: Optional[str]) -> Any:
        if tag is None:
            return state
        ft = self.state_frame_transforms.get(tag)
        if ft is not None:
            signs, offsets = ft
            n = int(signs.numel())
            if isinstance(state, torch.Tensor):
                if state.shape[-1] < n:
                    raise ValueError(f"State width {state.shape[-1]} is smaller than joint_signs width {n}")
                state = state.clone()
                s_t = signs.to(device=state.device, dtype=state.dtype)
                o_t = offsets.to(device=state.device, dtype=state.dtype)
                state[..., :n] = s_t * state[..., :n] + o_t
            else:
                import numpy as np

                arr = np.array(state, dtype=np.float32, copy=True)
                if arr.shape[-1] < n:
                    raise ValueError(f"State width {arr.shape[-1]} is smaller than joint_signs width {n}")
                arr[..., :n] = signs.numpy() * arr[..., :n] + offsets.numpy()
                state = arr
        norm = self.state_normalizers.get(tag)
        return state if norm is None else norm.normalize(state)

    def unnormalize_action(self, action: Any, tag: Optional[str]) -> Any:
        if tag is None:
            return action
        norm = self.action_normalizers.get(tag)
        out = action if norm is None else norm.unnormalize(action)
        ft = self.action_frame_transforms.get(tag)
        if ft is not None:
            signs, offsets = ft
            n = int(signs.numel())
            if isinstance(out, torch.Tensor):
                if out.shape[-1] < n:
                    raise ValueError(f"Action width {out.shape[-1]} is smaller than joint_signs width {n}")
                out = out.clone()
                s_t = signs.to(device=out.device, dtype=out.dtype)
                o_t = offsets.to(device=out.device, dtype=out.dtype)
                out[..., :n] = s_t * (out[..., :n] - o_t)
            else:
                import numpy as np

                arr = np.array(out, dtype=np.float32, copy=True)
                if arr.shape[-1] < n:
                    raise ValueError(f"Action width {arr.shape[-1]} is smaller than joint_signs width {n}")
                arr[..., :n] = signs.numpy() * (arr[..., :n] - offsets.numpy())
                out = arr
        return out

    def get_action_dim(self, tag: Optional[str]) -> Optional[int]:
        return _feature_dim_from_stats(self.get_metadata(tag).get("action_stats"))

    def get_state_dim(self, tag: Optional[str]) -> Optional[int]:
        return _feature_dim_from_stats(self.get_metadata(tag).get("state_stats"))

    def get_camera_keys(self, tag: Optional[str]) -> Tuple[str, ...]:
        cks = self.get_metadata(tag).get("camera_keys")
        if isinstance(cks, (list, tuple)) and cks:
            return tuple(str(x) for x in cks)
        return ()

    def get_allow_image_key_fallback(self, tag: Optional[str]) -> bool:
        return bool(self.get_metadata(tag).get("allow_image_key_fallback", False))

    def get_positive_int(self, tag: Optional[str], key: str) -> Optional[int]:
        val = self.get_metadata(tag).get(key)
        if val is None:
            return None
        ival = int(val)
        if ival < 1:
            raise ValueError(f"MolmoAct2 metadata for norm_tag={tag!r} must define {key} >= 1, got {ival}")
        return ival


_LEROBOT_WRAPPER_KEYS: Tuple[str, ...] = (
    "norm_tag",
    "num_steps",
    "num_inference_steps",
    "n_action_steps",
    "chunk_size",
    "seq_len",
    "max_sequence_length",
    "enable_depth_reasoning",
    "action_mode",
    "setup_type",
    "control_mode",
    "add_setup_tokens",
    "add_control_tokens",
    "normalize_language",
    "num_state_tokens",
    "n_obs_steps",
    "mask_action_dim_padding",
    "image_keys",
    "allow_image_key_fallback",
    "joint_signs",
    "joint_offsets",
    "input_features",
    "output_features",
)


def _load_base_molmoact2_metadata_only(ckpt_ref: str) -> Dict[str, Any]:
    cand = Path(ckpt_ref).expanduser()
    if cand.is_dir():
        cfg_p = cand / "config.json"
        if not cfg_p.is_file():
            raise FileNotFoundError(f"Missing config.json in base MolmoAct2 directory: {cand}")
        hf_cfg = dict(json.loads(cfg_p.read_text(encoding="utf-8")))
        proc_p = cand / "processor_config.json"
        if proc_p.is_file():
            hf_cfg["_base_processor_config"] = json.loads(proc_p.read_text(encoding="utf-8"))
        if not hf_cfg.get("tokenizer_name") and (cand / "tokenizer.json").is_file():
            hf_cfg["tokenizer_name"] = str(cand)
        return hf_cfg

    cfg_p = download_hf_file(ckpt_ref, "config.json")
    hf_cfg = dict(json.loads(cfg_p.read_text(encoding="utf-8")))
    try:
        proc_p = download_hf_file(ckpt_ref, "processor_config.json")
        hf_cfg["_base_processor_config"] = json.loads(proc_p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        pass
    if not hf_cfg.get("tokenizer_name"):
        hf_cfg["tokenizer_name"] = ckpt_ref
    return hf_cfg


def resolve_molmoact2_checkpoint(
    config: Dict[str, Any],
    checkpoint_dir: Optional[Path],
) -> Tuple[Dict[str, Any], Optional[Path], Dict[str, Any]]:
    """Unwraps LeRobot MolmoAct2 wrapper configs (``checkpoint_path``) onto base architecture metadata."""
    wrapper_meta: Dict[str, Any] = {}
    inf_mode = config.get("inference_action_mode")
    if inf_mode is not None and str(inf_mode) != "continuous":
        raise ValueError(
            f"MolmoAct2 DuoRT plugin requires inference_action_mode='continuous', got {inf_mode!r}"
        )
    ckpt_ref = config.get("checkpoint_path")
    if isinstance(ckpt_ref, str) and ckpt_ref.strip() and "text_config" not in config:
        for k in _LEROBOT_WRAPPER_KEYS:
            if config.get(k) is not None:
                wrapper_meta[k] = config[k]
        has_local_weights = checkpoint_dir is not None and (
            (checkpoint_dir / "model.safetensors").is_file()
            or (checkpoint_dir / "model.safetensors.index.json").is_file()
        )
        if has_local_weights:
            hf_cfg = _load_base_molmoact2_metadata_only(ckpt_ref.strip())
            return hf_cfg, checkpoint_dir, wrapper_meta
        hf_cfg, resolved_dir = resolve_checkpoint(ckpt_ref.strip())
        return dict(hf_cfg), resolved_dir, wrapper_meta
    return config, checkpoint_dir, wrapper_meta


@dataclass(frozen=True)
class MolmoAct2ProcessorMeta:
    image_h: int
    image_w: int
    patch_size: int
    pooling_h: int
    pooling_w: int
    crop_mode: str
    image_mean: Tuple[float, float, float]
    image_std: Tuple[float, float, float]
    use_single_crop_col_tokens: bool


def inspect_molmoact2_processor_meta(
    checkpoint_dir: Optional[Path],
    *,
    default_size: Tuple[int, int] = (378, 378),
    default_patch_size: int = 14,
    inline_processor_config: Optional[Mapping[str, Any]] = None,
) -> MolmoAct2ProcessorMeta:
    img_h, img_w = int(default_size[0]), int(default_size[1])
    patch_size = int(default_patch_size)
    pool_h, pool_w = 2, 2
    crop_mode = "resize"
    mean = _HALF_MEAN
    std = _HALF_STD
    image_use_col_tokens = True
    single_col_raw: Optional[bool] = False

    raw: Optional[Mapping[str, Any]] = None
    if checkpoint_dir is not None and (checkpoint_dir / "processor_config.json").is_file():
        loaded = json.loads((checkpoint_dir / "processor_config.json").read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded
    elif isinstance(inline_processor_config, Mapping):
        raw = inline_processor_config

    if isinstance(raw, Mapping):
        single_col_raw = None
        if raw.get("image_use_col_tokens") is not None:
            image_use_col_tokens = bool(raw["image_use_col_tokens"])
        if "use_single_crop_col_tokens" in raw:
            single_col_raw = (
                None
                if raw["use_single_crop_col_tokens"] is None
                else bool(raw["use_single_crop_col_tokens"])
            )
        ip = raw.get("image_processor")
        if isinstance(ip, Mapping):
            sz = ip.get("size")
            if isinstance(sz, Mapping):
                img_h = int(_cfg_val(sz, "height", img_h))
                img_w = int(_cfg_val(sz, "width", img_h))
            elif isinstance(sz, int):
                img_h = img_w = int(sz)
            if ip.get("patch_size") is not None:
                patch_size = int(ip["patch_size"])
            ps = ip.get("pooling_size")
            if isinstance(ps, (list, tuple)) and len(ps) == 2:
                pool_h, pool_w = int(ps[0]), int(ps[1])
            if ip.get("crop_mode") is not None:
                crop_mode = str(ip["crop_mode"])
            im = ip.get("image_mean")
            if isinstance(im, (list, tuple)) and len(im) == 3:
                mean = (float(im[0]), float(im[1]), float(im[2]))
            ist = ip.get("image_std")
            if isinstance(ist, (list, tuple)) and len(ist) == 3:
                std = (float(ist[0]), float(ist[1]), float(ist[2]))

    use_single_col = image_use_col_tokens if single_col_raw is None else single_col_raw
    return MolmoAct2ProcessorMeta(
        image_h=img_h,
        image_w=img_w,
        patch_size=patch_size,
        pooling_h=pool_h,
        pooling_w=pool_w,
        crop_mode=crop_mode,
        image_mean=mean,
        image_std=std,
        use_single_crop_col_tokens=use_single_col,
    )


@dataclass
class MolmoAct2Config:
    """Configuration for AllenAI MolmoAct2 (SigLIP2 ViT + Qwen3-derived VLM + per-layer DiT ActionExpert)."""

    # Vision backbone + 2x2 attention-pooling adapter
    num_cameras: int = 2
    image_h: int = 378
    image_w: int = 378
    image_patch_size: int = 14
    image_num_pos: int = 729
    pooling_h: int = 2
    pooling_w: int = 2
    crop_mode: str = "resize"
    image_mean: Tuple[float, float, float] = _HALF_MEAN
    image_std: Tuple[float, float, float] = _HALF_STD
    use_single_crop_col_tokens: bool = False

    vit_hidden_size: int = 1152
    vit_intermediate_size: int = 4304
    vit_num_layers: int = 27
    vit_num_heads: int = 16
    vit_num_kv_heads: int = 16
    vit_head_dim: int = 72
    vit_hidden_act: str = "gelu_pytorch_tanh"
    vit_layer_norm_eps: float = 1e-6
    vit_float32_attention: bool = True

    vit_layers: Tuple[int, ...] = (-3, -9)
    pooling_attention_mask: bool = True
    adapter_hidden_size: int = 1152
    adapter_num_heads: int = 16
    adapter_num_kv_heads: int = 16
    adapter_head_dim: int = 72
    adapter_float32_attention: bool = True
    adapter_hidden_act: str = "silu"
    adapter_intermediate_size: int = 9728

    # Language backbone
    hidden_size: int = 2560
    num_layers: int = 36
    num_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 154624
    additional_vocab_size: Optional[int] = 128
    qkv_bias: bool = False
    intermediate_size: int = 9728
    hidden_act: str = "silu"
    max_position_embeddings: int = 16384
    rope_theta: float = 5000000.0
    use_qk_norm: bool = True
    qk_norm_type: str = "qwen3"
    layer_norm_eps: float = 1e-6
    norm_after: bool = False

    # Special tokens & prompt formatting
    bos_token_id: int = 151645
    eos_token_id: int = 151645
    pad_token_id: int = 151643
    image_start_token_id: int = 154624
    image_end_token_id: int = 154625
    image_patch_id: int = 154626
    image_col_id: int = 154627
    low_res_image_start_token_id: int = 154628
    image_low_res_id: int = 154630
    frame_start_token_id: int = 154631
    frame_end_token_id: int = 154632
    action_output_token_id: int = 151931
    action_start_token_id: Optional[int] = 151932
    action_end_token_id: Optional[int] = 151933
    state_start_token_id: Optional[int] = 151673
    state_end_token_id: Optional[int] = 151674
    state_token_start_id: Optional[int] = 151675
    num_state_tokens: int = 256
    depth_output_token_id: Optional[int] = None
    depth_start_token_id: Optional[int] = None
    depth_end_token_id: Optional[int] = None
    depth_token_start_id: Optional[int] = None
    num_depth_tokens: int = 0
    add_setup_tokens: bool = True
    add_control_tokens: bool = True
    normalize_language: bool = True
    action_mode: str = "both"
    setup_type: str = ""
    control_mode: str = ""
    norm_tag: Optional[str] = None
    prompt_len: int = 192
    max_seq_len: int = 640

    # Per-layer flow-matching ActionExpert
    action_hidden_size: int = 768
    action_num_layers: int = 36
    action_num_heads: int = 8
    action_mlp_ratio: float = 4.0
    action_ffn_multiple_of: int = 256
    timestep_embed_dim: int = 256
    context_layer_norm: bool = True
    action_qk_norm: bool = True
    action_qk_norm_eps: float = 1e-6
    action_rope: bool = True
    action_causal_attn: bool = False
    action_expert_depth_gate: bool = False
    action_expert_depth_gate_per_layer: bool = False

    max_action_dim: int = 32
    max_action_horizon: int = 10
    chunk_size: int = 10
    action_dim: int = 7
    state_dim: int = 8
    n_obs_steps: int = 1
    num_inference_steps: int = 10
    mask_action_dim_padding: bool = True

    fast_precision: str = "bf16"
    rtc_conditioning_supported: bool = False
    tokenizer_repo: str = _DEFAULT_TOKENIZER_REPO
    tokenizer_override: bool = False

    def __post_init__(self) -> None:
        validate_fast_precision(self.fast_precision)
        if self.crop_mode != "resize":
            raise ValueError(
                f"MolmoAct2 DuoRT deployment requires crop_mode='resize' for static vision shapes, got {self.crop_mode!r}"
            )
        if self.num_cameras < 1:
            raise ValueError(f"num_cameras must be >= 1, got {self.num_cameras}")
        if self.image_h % self.image_patch_size != 0 or self.image_w % self.image_patch_size != 0:
            raise ValueError(
                f"Image size ({self.image_h}, {self.image_w}) must be divisible by patch_size={self.image_patch_size}"
            )
        if self.action_num_layers != self.num_layers:
            raise ValueError(
                f"MolmoAct2 ActionExpert layers ({self.action_num_layers}) must match LLM layers ({self.num_layers})"
            )
        if self.action_hidden_size % self.action_num_heads != 0:
            raise ValueError(
                f"action_hidden_size ({self.action_hidden_size}) must be divisible by action_num_heads ({self.action_num_heads})"
            )
        if (self.action_hidden_size // self.action_num_heads) % 2 != 0:
            raise ValueError("ActionExpert head_dim must be even for rotary embeddings")
        if not (1 <= self.action_dim <= self.max_action_dim):
            raise ValueError(f"action_dim ({self.action_dim}) must be in [1, {self.max_action_dim}]")
        if not (1 <= self.chunk_size <= self.max_action_horizon):
            raise ValueError(f"chunk_size ({self.chunk_size}) must be in [1, {self.max_action_horizon}]")
        if not (1 <= self.n_obs_steps <= self.chunk_size):
            raise ValueError(f"n_obs_steps ({self.n_obs_steps}) must be in [1, {self.chunk_size}]")
        if self.num_inference_steps < 1:
            raise ValueError(f"num_inference_steps must be >= 1, got {self.num_inference_steps}")
        if self.prompt_len < 1:
            raise ValueError(f"prompt_len must be >= 1, got {self.prompt_len}")
        min_seq = self.num_cameras * (self.image_seq_tokens_per_camera + 4) + 32
        if self.max_seq_len < min_seq:
            raise ValueError(
                f"max_seq_len ({self.max_seq_len}) is too small for {self.num_cameras} cameras (need >= {min_seq})"
            )

    @property
    def patch_grid_h(self) -> int:
        return self.image_h // self.image_patch_size

    @property
    def patch_grid_w(self) -> int:
        return self.image_w // self.image_patch_size

    @property
    def patches_per_crop(self) -> int:
        return self.patch_grid_h * self.patch_grid_w

    @property
    def pooled_grid_h(self) -> int:
        return (self.patch_grid_h + self.pooling_h - 1) // self.pooling_h

    @property
    def pooled_grid_w(self) -> int:
        return (self.patch_grid_w + self.pooling_w - 1) // self.pooling_w

    @property
    def pooled_tokens_per_camera(self) -> int:
        return self.pooled_grid_h * self.pooled_grid_w

    @property
    def image_seq_tokens_per_camera(self) -> int:
        row_w = self.pooled_grid_w + (1 if self.use_single_crop_col_tokens else 0)
        return 2 + self.pooled_grid_h * row_w

    @property
    def resolved_vit_layers(self) -> Tuple[int, ...]:
        out = []
        for idx in self.vit_layers:
            resolved = idx if idx >= 0 else idx + self.vit_num_layers
            if not (0 <= resolved < self.vit_num_layers):
                raise ValueError(f"vit_layer index {idx} out of range for vit_num_layers={self.vit_num_layers}")
            out.append(resolved)
        return tuple(out)

    @property
    def vit_active_layers(self) -> int:
        return max(self.resolved_vit_layers) + 1

    @property
    def total_vocab_size(self) -> int:
        return self.vocab_size + int(self.additional_vocab_size or 0)

    @property
    def llm_kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def action_head_dim(self) -> int:
        return self.action_hidden_size // self.action_num_heads

    @property
    def action_mlp_dim(self) -> int:
        return _round_up_multiple(int(self.action_hidden_size * self.action_mlp_ratio), self.action_ffn_multiple_of)

    @property
    def channel_hidden_dim(self) -> int:
        # Packs all LLM layers' (K, V) vectors plus a 4-element tail carrying the exact encoder_attention_mask
        return self.num_layers * 2 * self.llm_kv_dim + 4

    @property
    def image_special_token_ids(self) -> Tuple[int, ...]:
        ids = (
            self.image_patch_id,
            self.image_col_id,
            self.image_start_token_id,
            self.low_res_image_start_token_id,
            self.frame_start_token_id,
            self.image_end_token_id,
            self.frame_end_token_id,
            self.image_low_res_id,
        )
        return tuple(int(x) for x in ids if x is not None)

    @property
    def depth_gate_token_ids(self) -> Tuple[int, ...]:
        if not self.action_expert_depth_gate:
            return ()
        token_ids: list[int] = []
        for token_id in (
            self.depth_output_token_id,
            self.depth_start_token_id,
            self.depth_end_token_id,
        ):
            if token_id is not None:
                token_ids.append(int(token_id))
        if self.depth_token_start_id is not None and int(self.num_depth_tokens) > 0:
            start = int(self.depth_token_start_id)
            token_ids.extend(range(start, start + int(self.num_depth_tokens)))
        return tuple(dict.fromkeys(token_ids))

    @classmethod
    def from_dict(
        cls,
        d: Dict[str, Any],
        *,
        checkpoint_dir: Optional[Path] = None,
        embodiment_tag: Optional[str] = None,
        wrapper_meta: Optional[Mapping[str, Any]] = None,
        **overrides: Any,
    ) -> "MolmoAct2Config":
        if wrapper_meta is None:
            d, checkpoint_dir, resolved_wrapper = resolve_molmoact2_checkpoint(d, checkpoint_dir)
            wmeta: Dict[str, Any] = dict(resolved_wrapper)
        else:
            wmeta = dict(wrapper_meta)
        overrides = dict(overrides)
        overrides.pop("n_action_steps", None)
        if "seq_len" in overrides:
            seq_ov = overrides.pop("seq_len")
            if seq_ov is not None and "max_seq_len" not in overrides:
                wmeta["seq_len"] = seq_ov
        if "max_sequence_length" in overrides:
            mseq_ov = overrides.pop("max_sequence_length")
            if mseq_ov is not None and "max_seq_len" not in overrides:
                wmeta["max_sequence_length"] = mseq_ov
        if "num_steps" in overrides:
            steps_ov = overrides.pop("num_steps")
            if steps_ov is not None and "num_inference_steps" not in overrides:
                wmeta["num_steps"] = steps_ov
        has_tok_override = "tokenizer_repo" in overrides

        if bool(wmeta.get("enable_depth_reasoning", False)) or bool(overrides.pop("enable_depth_reasoning", False)):
            raise ValueError("DuoRT MolmoAct2 fast-path supports continuous robot_action mode without AR depth decoding")

        if not bool(_cfg_val(d, "add_action_expert", True)):
            raise ValueError("MolmoAct2 checkpoint has add_action_expert=False and cannot run continuous flow-matching")
        act_mode = str(wmeta.get("action_mode") or _cfg_val(d, "action_mode", "both"))
        if act_mode not in ("continuous", "both"):
            raise ValueError(f"MolmoAct2 continuous flow-matching requires action_mode in ('continuous', 'both'), got {act_mode!r}")
        state_fmt = str(_cfg_val(d, "state_format", "discrete"))
        if state_fmt != "discrete":
            raise ValueError(f"MolmoAct2 DuoRT plugin requires state_format='discrete', got {state_fmt!r}")

        vit_cfg = d.get("vit_config") if isinstance(d.get("vit_config"), dict) else {}
        adp_cfg = d.get("adapter_config") if isinstance(d.get("adapter_config"), dict) else {}
        txt_cfg = d.get("text_config") if isinstance(d.get("text_config"), dict) else {}
        exp_cfg = d.get("action_expert_config") if isinstance(d.get("action_expert_config"), dict) else {}

        for rope_d in (txt_cfg.get("rope_scaling"), txt_cfg.get("rope_parameters")):
            if isinstance(rope_d, Mapping):
                rt = rope_d.get("rope_type", rope_d.get("type", "default"))
                if rt is not None and str(rt) != "default":
                    raise ValueError(f"Unsupported MolmoAct2 rope_type={rt!r}; only 'default' RoPE is supported")
        if txt_cfg.get("rope_scaling_layers") is not None and list(txt_cfg["rope_scaling_layers"]):
            raise ValueError("MolmoAct2 rope_scaling_layers is not supported")

        def_sz = _cfg_val(vit_cfg, "image_default_input_size", (378, 378))
        if isinstance(def_sz, int):
            def_sz_tup = (int(def_sz), int(def_sz))
        else:
            def_sz_tup = (int(def_sz[0]), int(def_sz[1]))
        inline_proc = d.get("_base_processor_config") if isinstance(d.get("_base_processor_config"), Mapping) else None
        proc_meta = inspect_molmoact2_processor_meta(
            checkpoint_dir,
            default_size=def_sz_tup,
            default_patch_size=int(_cfg_val(vit_cfg, "image_patch_size", 14)),
            inline_processor_config=inline_proc,
        )

        stats = MolmoAct2RobotStats.from_checkpoint(checkpoint_dir, d, wrapper_meta=wmeta)
        req_tag = overrides.pop("norm_tag", None) or embodiment_tag or wmeta.get("norm_tag") or d.get("norm_tag")
        resolved_tag = (
            stats.resolve_tag(str(req_tag) if req_tag is not None else None, allow_unselected=(checkpoint_dir is None))
            if stats is not None
            else (str(req_tag) if req_tag is not None else None)
        )

        tag_meta = stats.get_metadata(resolved_tag) if stats is not None else {}
        cam_keys = stats.get_camera_keys(resolved_tag) if stats is not None else ()
        wrap_img_keys = wmeta.get("image_keys")
        if (
            not cam_keys
            and isinstance(wrap_img_keys, Sequence)
            and not isinstance(wrap_img_keys, (str, bytes))
            and wrap_img_keys
        ):
            cam_keys = tuple(str(x) for x in wrap_img_keys)
        default_cams = len(cam_keys) if cam_keys else int(_cfg_val(d, "num_cameras", 2))
        max_act_dim = int(_cfg_val(d, "max_action_dim", _cfg_val(exp_cfg, "max_action_dim", 32)))
        base_max_horizon = int(_cfg_val(d, "max_action_horizon", _cfg_val(exp_cfg, "max_action_horizon", 30)))

        tag_act_dim = stats.get_action_dim(resolved_tag) if stats is not None else None
        tag_st_dim = stats.get_state_dim(resolved_tag) if stats is not None else None
        tag_horizon = stats.get_positive_int(resolved_tag, "action_horizon") if stats is not None else None
        wrap_chunk = int(wmeta["chunk_size"]) if wmeta.get("chunk_size") is not None else None
        resolved_chunk = int(
            wrap_chunk
            if wrap_chunk is not None
            else (tag_horizon if tag_horizon is not None else _cfg_val(d, "chunk_size", base_max_horizon))
        )
        max_horizon = max(base_max_horizon, resolved_chunk, int(overrides["chunk_size"]) if overrides.get("chunk_size") is not None else 0)

        num_layers = int(_cfg_val(txt_cfg, "num_hidden_layers", 36))
        rope_params = txt_cfg.get("rope_parameters") if isinstance(txt_cfg.get("rope_parameters"), dict) else {}
        rope_theta = float(_cfg_val(txt_cfg, "rope_theta", _cfg_val(rope_params, "rope_theta", 5000000.0)))

        has_explicit_prompt_len = overrides.get("prompt_len") is not None
        eff_prompt_len = int(_cfg_val(overrides, "prompt_len", _cfg_val(d, "prompt_len", 192)))
        overrides.pop("prompt_len", None)
        if eff_prompt_len < 1:
            raise ValueError(f"prompt_len must be >= 1, got {eff_prompt_len}")

        eff_cams = int(_cfg_val(overrides, "num_cameras", default_cams))
        eff_img_h = int(_cfg_val(overrides, "image_h", proc_meta.image_h))
        eff_img_w = int(_cfg_val(overrides, "image_w", proc_meta.image_w))
        eff_patch = int(_cfg_val(overrides, "image_patch_size", proc_meta.patch_size))
        eff_ph = int(_cfg_val(overrides, "pooling_h", proc_meta.pooling_h))
        eff_pw = int(_cfg_val(overrides, "pooling_w", proc_meta.pooling_w))
        eff_col = bool(_cfg_val(overrides, "use_single_crop_col_tokens", proc_meta.use_single_crop_col_tokens))
        pg_h = (eff_img_h // eff_patch + eff_ph - 1) // eff_ph
        pg_w = (eff_img_w // eff_patch + eff_pw - 1) // eff_pw
        toks_per_cam = 2 + pg_h * (pg_w + (1 if eff_col else 0))
        auto_seq_len = _round_up_multiple(max(512, eff_cams * (toks_per_cam + 6) + eff_prompt_len), 64)

        wrap_seq_raw = wmeta.get("seq_len") if wmeta.get("seq_len") is not None else wmeta.get("max_sequence_length")
        if wrap_seq_raw is not None and "max_seq_len" not in overrides:
            wrap_seq = int(wrap_seq_raw)
            overrides["max_seq_len"] = max(wrap_seq, auto_seq_len) if has_explicit_prompt_len else wrap_seq
        wrap_steps_raw = wmeta.get("num_steps") if wmeta.get("num_steps") is not None else wmeta.get("num_inference_steps")
        if wrap_steps_raw is not None and "num_inference_steps" not in overrides:
            overrides["num_inference_steps"] = int(wrap_steps_raw)

        num_heads = int(_cfg_val(txt_cfg, "num_attention_heads", 32))
        num_kv_heads = int(_cfg_val(txt_cfg, "num_key_value_heads", num_heads))

        kwargs: Dict[str, Any] = {
            "num_cameras": default_cams,
            "image_h": proc_meta.image_h,
            "image_w": proc_meta.image_w,
            "image_patch_size": proc_meta.patch_size,
            "image_num_pos": int(_cfg_val(vit_cfg, "image_num_pos", 729)),
            "pooling_h": proc_meta.pooling_h,
            "pooling_w": proc_meta.pooling_w,
            "crop_mode": proc_meta.crop_mode,
            "image_mean": proc_meta.image_mean,
            "image_std": proc_meta.image_std,
            "use_single_crop_col_tokens": proc_meta.use_single_crop_col_tokens,
            "vit_hidden_size": int(_cfg_val(vit_cfg, "hidden_size", 1152)),
            "vit_intermediate_size": int(_cfg_val(vit_cfg, "intermediate_size", 4304)),
            "vit_num_layers": int(_cfg_val(vit_cfg, "num_hidden_layers", 27)),
            "vit_num_heads": int(_cfg_val(vit_cfg, "num_attention_heads", 16)),
            "vit_num_kv_heads": int(_cfg_val(vit_cfg, "num_key_value_heads", 16)),
            "vit_head_dim": int(_cfg_val(vit_cfg, "head_dim", 72)),
            "vit_hidden_act": str(_cfg_val(vit_cfg, "hidden_act", "gelu_pytorch_tanh")),
            "vit_layer_norm_eps": float(_cfg_val(vit_cfg, "layer_norm_eps", 1e-6)),
            "vit_float32_attention": bool(_cfg_val(vit_cfg, "float32_attention", True)),
            "vit_layers": tuple(int(x) for x in _cfg_val(adp_cfg, "vit_layers", (-3, -9))),
            "pooling_attention_mask": bool(_cfg_val(adp_cfg, "pooling_attention_mask", True)),
            "adapter_hidden_size": int(_cfg_val(adp_cfg, "hidden_size", 1152)),
            "adapter_num_heads": int(_cfg_val(adp_cfg, "num_attention_heads", 16)),
            "adapter_num_kv_heads": int(_cfg_val(adp_cfg, "num_key_value_heads", 16)),
            "adapter_head_dim": int(_cfg_val(adp_cfg, "head_dim", 72)),
            "adapter_float32_attention": bool(_cfg_val(adp_cfg, "float32_attention", True)),
            "adapter_hidden_act": str(_cfg_val(adp_cfg, "hidden_act", "silu")),
            "adapter_intermediate_size": int(_cfg_val(adp_cfg, "intermediate_size", 9728)),
            "hidden_size": int(_cfg_val(txt_cfg, "hidden_size", 2560)),
            "num_layers": num_layers,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "head_dim": int(_cfg_val(txt_cfg, "head_dim", 128)),
            "vocab_size": int(_cfg_val(txt_cfg, "vocab_size", 154624)),
            "additional_vocab_size": (
                int(txt_cfg["additional_vocab_size"])
                if txt_cfg.get("additional_vocab_size") is not None
                else None
            ),
            "qkv_bias": bool(_cfg_val(txt_cfg, "qkv_bias", False)),
            "intermediate_size": int(_cfg_val(txt_cfg, "intermediate_size", 9728)),
            "hidden_act": str(_cfg_val(txt_cfg, "hidden_act", "silu")),
            "max_position_embeddings": int(_cfg_val(txt_cfg, "max_position_embeddings", 16384)),
            "rope_theta": rope_theta,
            "use_qk_norm": bool(_cfg_val(txt_cfg, "use_qk_norm", True)),
            "qk_norm_type": str(_cfg_val(txt_cfg, "qk_norm_type", "qwen3")),
            "layer_norm_eps": float(_cfg_val(txt_cfg, "layer_norm_eps", 1e-6)),
            "norm_after": bool(_cfg_val(txt_cfg, "norm_after", False)),
            "bos_token_id": int(_cfg_val(d, "bos_token_id", _cfg_val(txt_cfg, "bos_token_id", 151645))),
            "eos_token_id": int(_cfg_val(d, "eos_token_id", _cfg_val(txt_cfg, "eos_token_id", 151645))),
            "pad_token_id": int(_cfg_val(d, "pad_token_id", _cfg_val(txt_cfg, "pad_token_id", 151643))),
            "image_start_token_id": int(_cfg_val(d, "image_start_token_id", 154624)),
            "image_end_token_id": int(_cfg_val(d, "image_end_token_id", 154625)),
            "image_patch_id": int(_cfg_val(d, "image_patch_id", 154626)),
            "image_col_id": int(_cfg_val(d, "image_col_id", 154627)),
            "low_res_image_start_token_id": int(_cfg_val(d, "low_res_image_start_token_id", 154628)),
            "image_low_res_id": int(_cfg_val(d, "image_low_res_id", 154630)),
            "frame_start_token_id": int(_cfg_val(d, "frame_start_token_id", 154631)),
            "frame_end_token_id": int(_cfg_val(d, "frame_end_token_id", 154632)),
            "action_output_token_id": int(_cfg_val(d, "action_output_token_id", 151931)),
            "action_start_token_id": (
                int(d["action_start_token_id"]) if d.get("action_start_token_id") is not None else None
            ),
            "action_end_token_id": (
                int(d["action_end_token_id"]) if d.get("action_end_token_id") is not None else None
            ),
            "state_start_token_id": (
                int(d["state_start_token_id"]) if d.get("state_start_token_id") is not None else None
            ),
            "state_end_token_id": int(d["state_end_token_id"]) if d.get("state_end_token_id") is not None else None,
            "state_token_start_id": (
                int(d["state_token_start_id"]) if d.get("state_token_start_id") is not None else None
            ),
            "num_state_tokens": int(_cfg_val(wmeta, "num_state_tokens", _cfg_val(d, "num_state_tokens", 256))),
            "depth_output_token_id": (
                int(d["depth_output_token_id"]) if d.get("depth_output_token_id") is not None else None
            ),
            "depth_start_token_id": (
                int(d["depth_start_token_id"]) if d.get("depth_start_token_id") is not None else None
            ),
            "depth_end_token_id": int(d["depth_end_token_id"]) if d.get("depth_end_token_id") is not None else None,
            "depth_token_start_id": (
                int(d["depth_token_start_id"]) if d.get("depth_token_start_id") is not None else None
            ),
            "num_depth_tokens": int(_cfg_val(d, "num_depth_tokens", 0)),
            "add_setup_tokens": bool(_cfg_val(wmeta, "add_setup_tokens", _cfg_val(d, "add_setup_tokens", True))),
            "add_control_tokens": bool(_cfg_val(wmeta, "add_control_tokens", _cfg_val(d, "add_control_tokens", True))),
            "normalize_language": bool(_cfg_val(wmeta, "normalize_language", _cfg_val(d, "normalize_language", True))),
            "action_mode": act_mode,
            "setup_type": str(wmeta.get("setup_type") or tag_meta.get("setup_type") or d.get("setup_type") or ""),
            "control_mode": str(wmeta.get("control_mode") or tag_meta.get("control_mode") or d.get("control_mode") or ""),
            "norm_tag": resolved_tag,
            "prompt_len": eff_prompt_len,
            "max_seq_len": (
                max(int(d["max_seq_len"]), auto_seq_len)
                if ("max_seq_len" in d and d["max_seq_len"] is not None and has_explicit_prompt_len)
                else int(_cfg_val(d, "max_seq_len", auto_seq_len))
            ),
            "action_hidden_size": int(_cfg_val(exp_cfg, "hidden_size", 768)),
            "action_num_layers": int(_cfg_val(exp_cfg, "num_layers", num_layers)),
            "action_num_heads": int(_cfg_val(exp_cfg, "num_heads", 8)),
            "action_mlp_ratio": float(_cfg_val(exp_cfg, "mlp_ratio", 4.0)),
            "action_ffn_multiple_of": int(_cfg_val(exp_cfg, "ffn_multiple_of", 256)),
            "timestep_embed_dim": int(_cfg_val(exp_cfg, "timestep_embed_dim", 256)),
            "context_layer_norm": bool(_cfg_val(exp_cfg, "context_layer_norm", True)),
            "action_qk_norm": bool(_cfg_val(exp_cfg, "qk_norm", True)),
            "action_qk_norm_eps": float(_cfg_val(exp_cfg, "qk_norm_eps", 1e-6)),
            "action_rope": bool(_cfg_val(exp_cfg, "rope", True)),
            "action_causal_attn": bool(_cfg_val(exp_cfg, "causal_attn", False)),
            "action_expert_depth_gate": bool(_cfg_val(d, "action_expert_depth_gate", False)),
            "action_expert_depth_gate_per_layer": bool(_cfg_val(d, "action_expert_depth_gate_per_layer", False)),
            "max_action_dim": max_act_dim,
            "max_action_horizon": max_horizon,
            "chunk_size": resolved_chunk,
            "action_dim": int(tag_act_dim if tag_act_dim is not None else _cfg_val(d, "action_dim", max_act_dim)),
            "state_dim": int(tag_st_dim if tag_st_dim is not None else _cfg_val(d, "state_dim", 8)),
            "n_obs_steps": int(_cfg_val(wmeta, "n_obs_steps", _cfg_val(d, "n_obs_steps", 1))),
            "num_inference_steps": int(
                _cfg_val(d, "num_inference_steps", _cfg_val(d, "flow_matching_num_steps", 10))
            ),
            "mask_action_dim_padding": bool(
                _cfg_val(wmeta, "mask_action_dim_padding", _cfg_val(d, "mask_action_dim_padding", True))
            ),
            "rtc_conditioning_supported": bool(_cfg_val(d, "rtc_conditioning_supported", False)),
            "tokenizer_repo": str(_cfg_val(d, "tokenizer_name", _DEFAULT_TOKENIZER_REPO)),
            "tokenizer_override": has_tok_override,
        }
        kwargs.update(overrides)
        return cls(**kwargs)
