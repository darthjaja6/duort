"""OpenPI-compatible multi-stream WebSocket policy server powered by duort.Engine."""

from __future__ import annotations

import argparse
import asyncio
import collections
import functools
import http
import importlib.util
import json
from pathlib import Path
import threading
import time
import traceback
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

from safetensors import safe_open
import torch
import torch.nn.functional as F

from .channel import Engine
from .models.gr00t import canonicalize_gr00t_embodiment_tag
from .models.hub import is_gr00t_n17_config, resolve_checkpoint, resolve_gr00t_processor_dir

DEFAULT_SERVER_PROMPT = "manipulate the object"


def _require_serve_deps():
    missing = [pkg for pkg in ("msgpack", "numpy", "websockets") if importlib.util.find_spec(pkg) is None]
    if missing:
        raise ImportError(
            f"duort serve requires {', '.join(missing)}. Install with: pip install 'duort[serve]'"
        )
    import msgpack
    import numpy as np
    import websockets
    import websockets.asyncio.server as ws_server
    import websockets.frames as ws_frames

    return msgpack, np, websockets, ws_server, ws_frames


def _make_msgpack_codec(msgpack, np):
    def _pack_array(obj: Any) -> Any:
        if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported numpy dtype in msgpack payload: {obj.dtype}")
        if isinstance(obj, np.ndarray):
            arr = np.ascontiguousarray(obj)
            return {
                b"__ndarray__": True,
                b"data": arr.tobytes(),
                b"dtype": arr.dtype.str,
                b"shape": arr.shape,
            }
        if isinstance(obj, np.generic):
            return {
                b"__npgeneric__": True,
                b"data": obj.item(),
                b"dtype": obj.dtype.str,
            }
        return obj

    def _unpack_array(obj: Any) -> Any:
        if b"__ndarray__" in obj:
            return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"]).copy()
        if b"__npgeneric__" in obj:
            return np.dtype(obj[b"dtype"]).type(obj[b"data"])
        return obj

    packer_cls = functools.partial(msgpack.Packer, default=_pack_array)
    unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)
    return packer_cls, unpackb


def _inspect_processor_json(json_path: Path, feature_type: str) -> Tuple[Optional[str], str]:
    if not json_path.is_file():
        return None, ""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    state_file: Optional[str] = None
    norm_mode = ""
    for step in data.get("steps", []):
        if not isinstance(step, dict):
            continue
        if step.get("state_file") and state_file is None:
            state_file = str(step["state_file"])
        step_cfg = step.get("config")
        if isinstance(step_cfg, dict):
            nm = step_cfg.get("norm_map")
            if isinstance(nm, dict) and nm.get(feature_type) and not norm_mode:
                norm_mode = str(nm[feature_type])
    return state_file, norm_mode


class _CheckpointNormalizer:
    """Loads independent state and action normalizers from a resolved checkpoint directory."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
    ) -> None:
        default_discrete = bool(cfg.get("discrete_state_input", cfg.get("type") == "pi05"))
        self.discrete_state_input = (
            bool(discrete_state_override) if discrete_state_override is not None else default_discrete
        )
        out_feats = cfg.get("output_features", {})
        act_feat = out_feats.get("action", {}) if isinstance(out_feats, dict) else {}
        self.out_action_dim: Optional[int] = (
            int(act_feat["shape"][0]) if isinstance(act_feat, dict) and "shape" in act_feat else None
        )
        self.default_action_horizon: Optional[int] = None
        self.crop_fraction: Optional[float] = None
        self.letter_box_transform: bool = False
        self.embodiment_tag: Optional[str] = embodiment_tag
        self.video_modality_keys: Tuple[str, ...] = ()
        self.state_modality_keys: Tuple[str, ...] = ()
        self.language_modality_keys: Tuple[str, ...] = ()
        self.exclude_state: bool = False

        self.state_mode = "none"
        self.action_mode = "none"
        self._st_a: Optional[torch.Tensor] = None
        self._st_b: Optional[torch.Tensor] = None
        self._st_clip_outliers: bool = False
        self._ac_a: Optional[torch.Tensor] = None
        self._ac_b: Optional[torch.Tensor] = None
        self._gr00t_state_groups: List[Dict[str, Any]] = []
        self._gr00t_action_groups: List[Dict[str, Any]] = []
        self.state_group_dims: Dict[str, int] = {}
        self.required_ref_state_keys: Tuple[str, ...] = ()

        gr00t_proc_dir = resolve_gr00t_processor_dir(ckpt_dir)
        gr00t_stats_json = gr00t_proc_dir / "statistics.json"
        gr00t_proc_json = gr00t_proc_dir / "processor_config.json"
        if gr00t_stats_json.is_file() and gr00t_proc_json.is_file():
            self._load_gr00t_stats(cfg, gr00t_stats_json, gr00t_proc_json, embodiment_tag)
            return
        if is_gr00t_n17_config(cfg) or gr00t_stats_json.is_file() or gr00t_proc_json.is_file():
            missing = [p.name for p in (gr00t_stats_json, gr00t_proc_json) if not p.is_file()]
            raise FileNotFoundError(
                f"GR00T checkpoint at {ckpt_dir} is missing required processor metadata: {', '.join(missing)}"
            )

        norm_map = cfg.get("normalization_mapping") or {}
        cfg_state_norm = str(norm_map.get("STATE", "")) if isinstance(norm_map, dict) else ""
        cfg_action_norm = str(norm_map.get("ACTION", "")) if isinstance(norm_map, dict) else ""
        exp_pre, json_state_norm = _inspect_processor_json(ckpt_dir / "policy_preprocessor.json", "STATE")
        exp_post, json_action_norm = _inspect_processor_json(ckpt_dir / "policy_postprocessor.json", "ACTION")
        state_norm = cfg_state_norm or json_state_norm
        action_norm = cfg_action_norm or json_action_norm

        norm_json = ckpt_dir / "norm_stats.json"
        pre_files = sorted(ckpt_dir.glob("policy_preprocessor_*_normalizer*.safetensors"))
        post_files = sorted(ckpt_dir.glob("policy_postprocessor_*_unnormalizer*.safetensors"))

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
            if pre_files and state_norm != "IDENTITY":
                with safe_open(str(pre_files[0]), framework="pt", device="cpu") as f:
                    p_keys = set(f.keys())
                    if state_norm == "MEAN_STD":
                        if "observation.state.mean" not in p_keys or "observation.state.std" not in p_keys:
                            raise KeyError(f"Missing observation.state.mean/std in {pre_files[0]}")
                        self._st_a = f.get_tensor("observation.state.mean").float()
                        self._st_b = f.get_tensor("observation.state.std").float()
                        self.state_mode = "mean_std"
                    elif state_norm == "QUANTILES":
                        if "observation.state.q01" not in p_keys or "observation.state.q99" not in p_keys:
                            raise KeyError(f"Missing observation.state.q01/q99 in {pre_files[0]}")
                        self._st_a = f.get_tensor("observation.state.q01").float()
                        self._st_b = f.get_tensor("observation.state.q99").float()
                        self.state_mode = "quantiles"
                    elif state_norm == "MIN_MAX":
                        if "observation.state.min" not in p_keys or "observation.state.max" not in p_keys:
                            raise KeyError(f"Missing observation.state.min/max in {pre_files[0]}")
                        self._st_a = f.get_tensor("observation.state.min").float()
                        self._st_b = f.get_tensor("observation.state.max").float()
                        self.state_mode = "quantiles"
                    elif "observation.state.mean" in p_keys and "observation.state.std" in p_keys:
                        self._st_a = f.get_tensor("observation.state.mean").float()
                        self._st_b = f.get_tensor("observation.state.std").float()
                        self.state_mode = "mean_std"
                    elif "observation.state.q01" in p_keys and "observation.state.q99" in p_keys:
                        self._st_a = f.get_tensor("observation.state.q01").float()
                        self._st_b = f.get_tensor("observation.state.q99").float()
                        self.state_mode = "quantiles"
                    elif "observation.state.min" in p_keys and "observation.state.max" in p_keys:
                        self._st_a = f.get_tensor("observation.state.min").float()
                        self._st_b = f.get_tensor("observation.state.max").float()
                        self.state_mode = "quantiles"
            elif exp_pre or cfg_state_norm in ("QUANTILES", "MEAN_STD", "MIN_MAX"):
                raise FileNotFoundError(
                    f"Checkpoint {ckpt_dir} declares state normalization "
                    f"({exp_pre or cfg_state_norm}), but preprocessor stats file is missing"
                )

            if post_files and action_norm != "IDENTITY":
                with safe_open(str(post_files[0]), framework="pt", device="cpu") as f:
                    u_keys = set(f.keys())
                    if action_norm == "MEAN_STD":
                        if "action.mean" not in u_keys or "action.std" not in u_keys:
                            raise KeyError(f"Missing action.mean/std in {post_files[0]}")
                        self._ac_a = f.get_tensor("action.mean").float()
                        self._ac_b = f.get_tensor("action.std").float()
                        self.action_mode = "mean_std"
                    elif action_norm == "QUANTILES":
                        if "action.q01" not in u_keys or "action.q99" not in u_keys:
                            raise KeyError(f"Missing action.q01/q99 in {post_files[0]}")
                        self._ac_a = f.get_tensor("action.q01").float()
                        self._ac_b = f.get_tensor("action.q99").float()
                        self.action_mode = "quantiles"
                    elif action_norm == "MIN_MAX":
                        if "action.min" not in u_keys or "action.max" not in u_keys:
                            raise KeyError(f"Missing action.min/max in {post_files[0]}")
                        self._ac_a = f.get_tensor("action.min").float()
                        self._ac_b = f.get_tensor("action.max").float()
                        self.action_mode = "quantiles"
                    elif "action.mean" in u_keys and "action.std" in u_keys:
                        self._ac_a = f.get_tensor("action.mean").float()
                        self._ac_b = f.get_tensor("action.std").float()
                        self.action_mode = "mean_std"
                    elif "action.q01" in u_keys and "action.q99" in u_keys:
                        self._ac_a = f.get_tensor("action.q01").float()
                        self._ac_b = f.get_tensor("action.q99").float()
                        self.action_mode = "quantiles"
                    elif "action.min" in u_keys and "action.max" in u_keys:
                        self._ac_a = f.get_tensor("action.min").float()
                        self._ac_b = f.get_tensor("action.max").float()
                        self.action_mode = "quantiles"
                    else:
                        raise KeyError(f"Unrecognized action normalizer keys in {post_files[0]}: {sorted(u_keys)}")
            elif exp_post or cfg_action_norm in ("QUANTILES", "MEAN_STD", "MIN_MAX"):
                raise FileNotFoundError(
                    f"Checkpoint {ckpt_dir} declares action normalization "
                    f"({exp_post or cfg_action_norm}), but postprocessor stats file is missing"
                )

    def _load_gr00t_stats(
        self,
        cfg: Dict[str, Any],
        stats_path: Path,
        proc_path: Path,
        embodiment_tag: Optional[str],
    ) -> None:
        stats_all = json.loads(stats_path.read_text(encoding="utf-8"))
        proc_raw = json.loads(proc_path.read_text(encoding="utf-8"))
        pk = proc_raw.get("processor_kwargs", {})
        mod_configs = pk.get("modality_configs", {})

        raw_alb = pk.get("use_albumentations")
        cfg_alb = cfg.get("use_albumentations")
        use_alb = bool(raw_alb if raw_alb is not None else (cfg_alb if cfg_alb is not None else True))
        raw_lb = pk.get("letter_box_transform")
        self.letter_box_transform = bool(
            raw_lb if raw_lb is not None else (cfg.get("letter_box_transform") or False)
        )

        crop_sz = pk.get("image_crop_size", cfg.get("image_crop_size"))
        tgt_sz = pk.get("image_target_size", cfg.get("image_target_size"))
        ratio_cf = (
            float(crop_sz[0]) / float(tgt_sz[0])
            if isinstance(crop_sz, (list, tuple))
            and isinstance(tgt_sz, (list, tuple))
            and crop_sz
            and tgt_sz
            and crop_sz[0] is not None
            and tgt_sz[0] is not None
            and float(tgt_sz[0]) > 0.0
            else None
        )
        explicit_cf = pk.get("crop_fraction")
        if explicit_cf is None:
            explicit_cf = cfg.get("crop_fraction")
        cf = (
            (float(explicit_cf) if explicit_cf is not None else ratio_cf)
            if use_alb
            else (ratio_cf if ratio_cf is not None else (float(explicit_cf) if explicit_cf is not None else None))
        )
        if cf is not None and 0.0 < float(cf) < 1.0:
            self.crop_fraction = float(cf)

        tag = embodiment_tag
        if tag is None:
            if len(stats_all) == 1:
                tag = next(iter(stats_all))
            else:
                avail = ", ".join(sorted(stats_all))
                raise ValueError(
                    f"Multi-embodiment GR00T checkpoint at {stats_path.parent} requires "
                    f"--embodiment-tag <tag> (available: {avail})"
                )
        else:
            tag = canonicalize_gr00t_embodiment_tag(
                tag,
                list(stats_all.keys()),
                is_n17=is_gr00t_n17_config(cfg),
            )

        if tag not in stats_all:
            avail = ", ".join(sorted(stats_all))
            raise ValueError(f"Embodiment {tag!r} not found in {stats_path} (available: {avail})")
        if tag not in mod_configs:
            avail = ", ".join(sorted(mod_configs))
            raise ValueError(f"Embodiment {tag!r} not found in {proc_path} (available: {avail})")
        self.embodiment_tag = str(tag)

        tag_stats = stats_all[tag]
        tag_mod = mod_configs[tag]
        if bool(pk.get("strict_action_padding_mask") or cfg.get("strict_action_padding_mask")):
            raise ValueError("GR00T checkpoints with strict_action_padding_mask=True are not supported")

        raw_pct = pk.get("use_percentiles")
        use_pct = bool(raw_pct if raw_pct is not None else (cfg.get("use_percentiles") or False))
        raw_clip = pk.get("clip_outliers")
        clip_outliers = bool(raw_clip if raw_clip is not None else True)
        raw_rel = pk.get("use_relative_action")
        use_rel = bool(raw_rel if raw_rel is not None else (cfg.get("use_relative_action") or False))
        raw_sc = pk.get("apply_sincos_state_encoding")
        apply_sincos = bool(
            raw_sc if raw_sc is not None else (cfg.get("apply_sincos_state_encoding") or False)
        )

        vid_mod = tag_mod.get("video") or {}
        if isinstance(vid_mod, dict) and vid_mod.get("modality_keys"):
            self.video_modality_keys = tuple(str(k) for k in vid_mod["modality_keys"])

        lang_mod = tag_mod.get("language") or {}
        if isinstance(lang_mod, dict) and lang_mod.get("modality_keys"):
            self.language_modality_keys = tuple(str(k) for k in lang_mod["modality_keys"])

        st_mod = tag_mod.get("state") or {}
        st_deltas = st_mod.get("delta_indices") if isinstance(st_mod, dict) else None
        st_hist = cfg.get("state_history_length")
        if (isinstance(st_deltas, (list, tuple)) and len(st_deltas) > 1) or (
            st_hist is not None and int(st_hist) != 1
        ):
            raise ValueError(
                f"Embodiment {tag!r} uses multi-step state history "
                f"(delta_indices={st_deltas}, state_history_length={st_hist}), which is not supported"
            )
        self.exclude_state = bool(
            pk.get("exclude_state")
            or cfg.get("exclude_state")
            or (isinstance(st_mod, dict) and st_mod.get("exclude_state"))
        )
        st_keys = st_mod.get("modality_keys") or []
        if st_keys:
            self.state_modality_keys = tuple(str(k) for k in st_keys)
        st_sincos_keys = set(st_mod.get("sin_cos_embedding_keys") or []) if apply_sincos else set()
        st_meanstd_keys = set(st_mod.get("mean_std_embedding_keys") or [])
        if st_keys and "state" in tag_stats:
            raw_offset = 0
            for k in st_keys:
                sk_str = str(k)
                g = tag_stats["state"][sk_str]
                lo_k, hi_k = ("q01", "q99") if use_pct else ("min", "max")
                a_mm = torch.tensor(g[lo_k], dtype=torch.float32).flatten()
                b_mm = torch.tensor(g[hi_k], dtype=torch.float32).flatten()
                raw_dim = int(a_mm.numel())
                self.state_group_dims[sk_str] = raw_dim
                if sk_str in st_sincos_keys:
                    mode = "sincos"
                    a, b = a_mm, b_mm
                elif sk_str in st_meanstd_keys:
                    mode = "meanstd"
                    a = torch.tensor(g["mean"], dtype=torch.float32).flatten()
                    b = torch.tensor(g["std"], dtype=torch.float32).flatten()
                else:
                    mode = "minmax"
                    a, b = a_mm, b_mm
                self._gr00t_state_groups.append(
                    {
                        "key": sk_str,
                        "mode": mode,
                        "raw_offset": raw_offset,
                        "raw_dim": raw_dim,
                        "a": a,
                        "b": b,
                    }
                )
                raw_offset += raw_dim
            self._st_clip_outliers = clip_outliers
            self.state_mode = "gr00t"

        ac_mod = tag_mod.get("action") or {}
        ac_keys = ac_mod.get("modality_keys") or []
        ac_cfgs = ac_mod.get("action_configs") or []
        if ac_mod.get("delta_indices"):
            self.default_action_horizon = len(ac_mod["delta_indices"])
        ac_meanstd_keys = set(ac_mod.get("mean_std_embedding_keys") or [])
        if ac_keys and "action" in tag_stats:
            total_act_dim = 0
            req_refs: List[str] = []
            for idx, k in enumerate(ac_keys):
                ak_str = str(k)
                base_g = tag_stats["action"][ak_str]
                act_dim = int(torch.tensor(base_g["min"], dtype=torch.float32).numel())
                ac_cfg = ac_cfgs[idx] if idx < len(ac_cfgs) and isinstance(ac_cfgs[idx], dict) else {}
                rep = str(ac_cfg.get("rep") or "ABSOLUTE").upper()
                act_type = str(ac_cfg.get("type") or "NON_EEF").upper()
                act_fmt = str(ac_cfg.get("format") or "DEFAULT").upper()
                state_key = str(ac_cfg.get("state_key") or ak_str)
                is_rel = use_rel and rep == "RELATIVE"

                if is_rel:
                    if "relative_action" not in tag_stats or ak_str not in tag_stats["relative_action"]:
                        raise ValueError(
                            f"Relative action statistics required for key {ak_str!r} in embodiment {tag!r}, "
                            f"but 'relative_action.{ak_str}' is missing in {stats_path}"
                        )
                    src_g = tag_stats["relative_action"][ak_str]
                    if act_dim > 0 and state_key not in req_refs:
                        req_refs.append(state_key)
                else:
                    src_g = base_g

                if ak_str in ac_meanstd_keys:
                    mode = "meanstd"
                    a = torch.tensor(src_g["mean"], dtype=torch.float32)
                    b = torch.tensor(src_g["std"], dtype=torch.float32)
                elif is_rel:
                    mode = "minmax"
                    a = torch.tensor(src_g["min"], dtype=torch.float32)
                    b = torch.tensor(src_g["max"], dtype=torch.float32)
                else:
                    mode = "minmax"
                    lo_k, hi_k = ("q01", "q99") if use_pct else ("min", "max")
                    a = torch.tensor(src_g[lo_k], dtype=torch.float32)
                    b = torch.tensor(src_g[hi_k], dtype=torch.float32)

                self._gr00t_action_groups.append(
                    {
                        "key": ak_str,
                        "dim": act_dim,
                        "mode": mode,
                        "is_relative": is_rel,
                        "action_type": act_type,
                        "action_format": act_fmt,
                        "state_key": state_key,
                        "a": a,
                        "b": b,
                    }
                )
                total_act_dim += act_dim
            self.required_ref_state_keys = tuple(req_refs)
            self.out_action_dim = total_act_dim
            self.action_mode = "gr00t"

    def split_raw_state(self, st: torch.Tensor) -> Dict[str, torch.Tensor]:
        flat = st.float().flatten()
        out: Dict[str, torch.Tensor] = {}
        for grp in self._gr00t_state_groups:
            off = int(grp["raw_offset"])
            dim = int(grp["raw_dim"])
            if dim == 0:
                out[grp["key"]] = torch.zeros((0,), dtype=torch.float32)
            elif off + dim <= flat.numel():
                out[grp["key"]] = flat[off : off + dim].clone()
        return out

    def normalize_state(self, st: torch.Tensor) -> torch.Tensor:
        st = st.float().flatten()
        if self.exclude_state:
            if self.state_mode == "gr00t" and self._gr00t_state_groups:
                enc_dim = sum(
                    int(g["raw_dim"]) * (2 if g["mode"] == "sincos" else 1) for g in self._gr00t_state_groups
                )
                return torch.zeros((max(enc_dim, st.numel()),), dtype=torch.float32)
            return torch.zeros_like(st)
        if self.state_mode == "gr00t" and self._gr00t_state_groups:
            total_raw = sum(int(g["raw_dim"]) for g in self._gr00t_state_groups)
            chunks: List[torch.Tensor] = []
            for grp in self._gr00t_state_groups:
                off = int(grp["raw_offset"])
                dim = int(grp["raw_dim"])
                if dim == 0 or off >= st.numel():
                    continue
                take = min(dim, st.numel() - off)
                x = st[off : off + take]
                mode = grp["mode"]
                if mode == "sincos":
                    chunks.append(torch.cat([torch.sin(x), torch.cos(x)], dim=0))
                elif mode == "meanstd":
                    a = grp["a"][:take]
                    b = grp["b"][:take]
                    valid = b != 0.0
                    chunks.append(torch.where(valid, (x - a) / torch.where(valid, b, torch.ones_like(b)), x))
                else:
                    a = grp["a"][:take]
                    b = grp["b"][:take]
                    span = b - a
                    valid = ~torch.isclose(b, a)
                    val = torch.where(
                        valid,
                        (x - a) / torch.where(valid, span, torch.ones_like(span)) * 2.0 - 1.0,
                        torch.zeros_like(x),
                    )
                    if self._st_clip_outliers:
                        val = val.clamp(-1.0, 1.0)
                    chunks.append(val)
            if st.numel() > total_raw:
                chunks.append(st[total_raw:])
            return torch.cat(chunks, dim=0) if chunks else torch.zeros((0,), dtype=torch.float32)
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

    def unnormalize_actions(
        self,
        chunk: torch.Tensor,
        *,
        horizon: Optional[int] = None,
        raw_state_by_key: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        out = chunk.detach().cpu().float()
        eff_h = horizon if horizon is not None else self.default_action_horizon
        if eff_h is not None:
            out = out[:eff_h]
        if self.out_action_dim is not None:
            out = out[:, : self.out_action_dim]
        if self.action_mode == "gr00t" and self._gr00t_action_groups:
            H = out.size(0)
            col = 0
            pieces: List[torch.Tensor] = []
            for grp in self._gr00t_action_groups:
                dim = int(grp["dim"])
                if dim == 0:
                    continue
                if col >= out.size(1):
                    break
                take = min(dim, out.size(1) - col)
                y = out[:, col : col + take]
                col += take
                a = grp["a"]
                b = grp["b"]
                a_h = a[:H, :take] if a.ndim == 2 else a[:take].unsqueeze(0)
                b_h = b[:H, :take] if b.ndim == 2 else b[:take].unsqueeze(0)
                if grp["mode"] == "meanstd":
                    valid = b_h != 0.0
                    unnorm = torch.where(valid, y * b_h + a_h, y)
                else:
                    unnorm = (y.clamp(-1.0, 1.0) + 1.0) * 0.5 * (b_h - a_h) + a_h

                if grp["is_relative"]:
                    s_key = str(grp["state_key"])
                    if raw_state_by_key is None or s_key not in raw_state_by_key:
                        raise ValueError(
                            f"Embodiment {self.embodiment_tag!r} requires raw reference state {s_key!r} "
                            f"to convert relative action group {grp['key']!r} to absolute actions"
                        )
                    ref = raw_state_by_key[s_key].float().flatten()
                    if ref.numel() != take:
                        raise ValueError(
                            f"Reference state {s_key!r} has dim {ref.numel()}, expected {take} for action {grp['key']!r}"
                        )
                    unnorm = _gr00t_rel_to_abs_group(
                        unnorm,
                        ref,
                        action_type=str(grp["action_type"]),
                        action_format=str(grp["action_format"]),
                    )
                pieces.append(unnorm)
            return torch.cat(pieces, dim=-1) if pieces else out[:, :0]
        if self.action_mode == "quantiles" and self._ac_a is not None and self._ac_b is not None:
            d = min(out.size(-1), self._ac_a.numel())
            out = out.clone()
            out[:, :d] = (out[:, :d] + 1.0) * 0.5 * (self._ac_b[:d] - self._ac_a[:d] + 1e-6) + self._ac_a[:d]
        elif self.action_mode == "mean_std" and self._ac_a is not None and self._ac_b is not None:
            d = min(out.size(-1), self._ac_a.numel())
            out = out.clone()
            out[:, :d] = out[:, :d] * (self._ac_b[:d] + 1e-8) + self._ac_a[:d]
        return out


def _rot6d_to_matrix_f64(rot6d: torch.Tensor) -> torch.Tensor:
    m23 = rot6d.reshape(*rot6d.shape[:-1], 2, 3)
    r1 = F.normalize(m23[..., 0, :], dim=-1, eps=1e-12)
    r2 = m23[..., 1, :] - (r1 * m23[..., 1, :]).sum(dim=-1, keepdim=True) * r1
    r2 = F.normalize(r2, dim=-1, eps=1e-12)
    r3 = torch.linalg.cross(r1, r2, dim=-1)
    return torch.stack([r1, r2, r3], dim=-2)


def _rotvec_to_matrix_f64(rv: torch.Tensor) -> torch.Tensor:
    theta = torch.linalg.norm(rv, dim=-1, keepdim=True)
    theta2 = theta * theta
    a = torch.where(theta < 1e-7, 1.0 - theta2 / 6.0, torch.sin(theta) / theta.clamp_min(1e-12))
    b = torch.where(theta < 1e-7, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / theta2.clamp_min(1e-24))
    wx, wy, wz = rv.unbind(-1)
    z = torch.zeros_like(wx)
    k = torch.stack(
        [
            torch.stack([z, -wz, wy], dim=-1),
            torch.stack([wz, z, -wx], dim=-1),
            torch.stack([-wy, wx, z], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, dtype=torch.float64, device=rv.device)
    return eye + a.unsqueeze(-1) * k + b.unsqueeze(-1) * torch.matmul(k, k)


def _matrix_to_rotvec_f64(r_mat: torch.Tensor) -> torch.Tensor:
    m00, m01, m02 = r_mat[..., 0, 0], r_mat[..., 0, 1], r_mat[..., 0, 2]
    m10, m11, m12 = r_mat[..., 1, 0], r_mat[..., 1, 1], r_mat[..., 1, 2]
    m20, m21, m22 = r_mat[..., 2, 0], r_mat[..., 2, 1], r_mat[..., 2, 2]
    tr = m00 + m11 + m22

    s0 = torch.sqrt((tr + 1.0).clamp_min(1e-30)) * 2.0
    q0 = torch.stack([0.25 * s0, (m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0], dim=-1)

    s1 = torch.sqrt((1.0 + m00 - m11 - m22).clamp_min(1e-30)) * 2.0
    q1 = torch.stack([(m21 - m12) / s1, 0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1], dim=-1)

    s2 = torch.sqrt((1.0 + m11 - m00 - m22).clamp_min(1e-30)) * 2.0
    q2 = torch.stack([(m02 - m20) / s2, (m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2], dim=-1)

    s3 = torch.sqrt((1.0 + m22 - m00 - m11).clamp_min(1e-30)) * 2.0
    q3 = torch.stack([(m10 - m01) / s3, (m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3], dim=-1)

    q = torch.where((m11 >= m22).unsqueeze(-1), q2, q3)
    q = torch.where(((m00 >= m11) & (m00 >= m22)).unsqueeze(-1), q1, q)
    q = torch.where((tr > 0.0).unsqueeze(-1), q0, q)
    q = F.normalize(q, dim=-1, eps=1e-15)
    q = torch.where(q[..., 0:1] < 0.0, -q, q)

    w = q[..., 0:1]
    v = q[..., 1:4]
    vn = torch.linalg.norm(v, dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(vn, w)
    scale = torch.where(vn < 1e-10, 2.0 / w.clamp_min(0.5), angle / vn.clamp_min(1e-30))
    return scale * v


def _eef_to_homogeneous_f64(data: torch.Tensor, action_format: str) -> torch.Tensor:
    d64 = data.to(dtype=torch.float64)
    lead = d64.shape[:-1]
    t = torch.zeros((*lead, 4, 4), dtype=torch.float64, device=d64.device)
    t[..., 3, 3] = 1.0
    if action_format == "XYZ_ROT6D":
        if d64.shape[-1] != 9:
            raise ValueError(f"XYZ_ROT6D expects dim 9, got {d64.shape[-1]}")
        t[..., :3, 3] = d64[..., :3]
        t[..., :3, :3] = _rot6d_to_matrix_f64(d64[..., 3:9])
    elif action_format == "XYZ_ROTVEC":
        if d64.shape[-1] != 6:
            raise ValueError(f"XYZ_ROTVEC expects dim 6, got {d64.shape[-1]}")
        t[..., :3, 3] = d64[..., :3]
        t[..., :3, :3] = _rotvec_to_matrix_f64(d64[..., 3:6])
    elif action_format == "DEFAULT":
        if d64.shape[-1] != 16:
            raise ValueError(f"Homogeneous DEFAULT EEF format expects dim 16, got {d64.shape[-1]}")
        m44 = d64.reshape(*lead, 4, 4)
        u, _, vh = torch.linalg.svd(m44[..., :3, :3])
        det = torch.linalg.det(torch.matmul(u, vh))
        corr = torch.ones((*lead, 3), dtype=torch.float64, device=d64.device)
        corr[..., 2] = torch.where(det < 0.0, -1.0, 1.0)
        t[..., :3, :3] = torch.matmul(u * corr.unsqueeze(-2), vh)
        t[..., :3, 3] = m44[..., :3, 3]
    else:
        raise ValueError(f"Unsupported EEF ActionFormat: {action_format!r}")
    return t


def _gr00t_rel_to_abs_group(
    rel_act: torch.Tensor,
    ref_state: torch.Tensor,
    *,
    action_type: str,
    action_format: str,
) -> torch.Tensor:
    if action_type == "NON_EEF":
        if action_format != "DEFAULT":
            raise ValueError(f"Unsupported NON_EEF ActionFormat: {action_format!r}")
        return rel_act + ref_state.unsqueeze(0)
    if action_type == "EEF":
        t_ref = _eef_to_homogeneous_f64(ref_state, action_format)
        t_rel = _eef_to_homogeneous_f64(rel_act, action_format)
        t_abs = torch.matmul(t_ref.unsqueeze(0), t_rel)
        if action_format == "XYZ_ROT6D":
            out64 = torch.cat([t_abs[..., :3, 3], t_abs[..., :2, :3].reshape(t_abs.size(0), 6)], dim=-1)
        elif action_format == "XYZ_ROTVEC":
            out64 = torch.cat([t_abs[..., :3, 3], _matrix_to_rotvec_f64(t_abs[..., :3, :3])], dim=-1)
        elif action_format == "DEFAULT":
            out64 = t_abs.reshape(t_abs.size(0), 16)
        else:
            raise ValueError(f"Unsupported EEF ActionFormat: {action_format!r}")
        return out64.to(dtype=torch.float32)
    raise ValueError(f"Unknown GR00T ActionType: {action_type!r}")


def _unpack_camera_frames(val: Any, np: Any) -> List[Any]:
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


def _extract_camera_tensor(
    obs: Dict[str, Any],
    slow_obs_shape: Tuple[int, ...],
    np,
    *,
    crop_fraction: Optional[float] = None,
    letter_box: bool = False,
    video_modality_keys: Sequence[str] = (),
) -> Optional[torch.Tensor]:
    if "slow_obs" in obs:
        arr = np.asarray(obs["slow_obs"])
        return torch.from_numpy(arr.copy())

    if len(slow_obs_shape) != 4:
        return None
    num_cams, channels, target_h, target_w = slow_obs_shape
    if channels != 3:
        return None

    raw_imgs: List[Any] = []
    if video_modality_keys:
        has_video_dict = "video" in obs
        if has_video_dict and not isinstance(obs["video"], dict):
            raise TypeError(f"Expected 'video' observation entry to be a dict, got {type(obs['video']).__name__}")
        vid_dict = obs["video"] if has_video_dict else None
        has_video_dot = any(isinstance(k, str) and k.startswith("video.") for k in obs)
        per_view: List[List[Any]] = []
        missing_vks: List[str] = []
        for vk in video_modality_keys:
            found = False
            val: Any = None
            if vid_dict is not None and vk in vid_dict:
                val = vid_dict[vk]
                found = True
            else:
                for cand_k in (f"video.{vk}", f"observation/{vk}", vk):
                    if cand_k in obs:
                        val = obs[cand_k]
                        found = True
                        break
            if found:
                per_view.append(_unpack_camera_frames(val, np))
            else:
                missing_vks.append(str(vk))
        if not missing_vks:
            if len(per_view) > 1 and len({len(v) for v in per_view}) == 1 and len(per_view[0]) > 1:
                n_t = len(per_view[0])
                raw_imgs.extend(per_view[v][t] for t in range(n_t) for v in range(len(per_view)))
            else:
                for v_frames in per_view:
                    raw_imgs.extend(v_frames)
        elif has_video_dict or has_video_dot or per_view:
            raise KeyError(
                f"Missing required camera modality key(s) {missing_vks} in observation "
                f"(expected video_modality_keys={list(video_modality_keys)})"
            )

    if not raw_imgs:
        if "observation/image" in obs:
            raw_imgs.extend(_unpack_camera_frames(obs["observation/image"], np))
            for k in ("observation/wrist_image", "observation/left_wrist_image", "observation/right_wrist_image"):
                if k in obs:
                    raw_imgs.extend(_unpack_camera_frames(obs[k], np))
        elif "images" in obs or "image" in obs:
            imgs = obs["images"] if "images" in obs else obs["image"]
            if isinstance(imgs, dict):
                for k in sorted(imgs.keys()):
                    raw_imgs.extend(_unpack_camera_frames(imgs[k], np))
            elif isinstance(imgs, (list, tuple)):
                for item in imgs:
                    raw_imgs.extend(_unpack_camera_frames(item, np))
            else:
                raw_imgs.extend(_unpack_camera_frames(imgs, np))
        else:
            img_keys = sorted(
                k
                for k, v in obs.items()
                if isinstance(k, str)
                and ("image" in k.lower() or k.startswith("video."))
                and "mask" not in k.lower()
                and "history" not in k.lower()
                and not isinstance(v, (dict, str, bytes, bool))
            )
            for k in img_keys:
                raw_imgs.extend(_unpack_camera_frames(obs[k], np))

    if not raw_imgs:
        return None
    if len(raw_imgs) != num_cams:
        raise ValueError(
            f"Model expects {num_cams} camera image(s), got {len(raw_imgs)} in request "
            f"(pass --num-cameras {len(raw_imgs)} if serving a {len(raw_imgs)}-camera setup)"
        )

    cam_tensors: List[torch.Tensor] = []
    for raw in raw_imgs:
        arr = np.asarray(raw)
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        t = torch.from_numpy(arr.copy())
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
        if t.shape[1] != target_h or t.shape[2] != target_w:
            t = (
                F.interpolate(
                    t.unsqueeze(0).float(),
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                .round()
                .clamp(0.0, 255.0)
                .to(torch.uint8)
                .squeeze(0)
            )
        cam_tensors.append(t)

    return torch.stack(cam_tensors, dim=0)


def _unwrap_prompt_str(val: Any, np: Any) -> Optional[str]:
    if val is None:
        return None
    cur: Any = val
    while isinstance(cur, (list, tuple)) or (isinstance(cur, np.ndarray) and cur.ndim > 0):
        n = len(cur) if isinstance(cur, (list, tuple)) else int(cur.size)
        if n == 0:
            raise ValueError("Empty language prompt container in observation")
        if n > 1:
            raise ValueError(f"Expected single prompt string per stream, got container of length {n}")
        cur = cur[0] if isinstance(cur, (list, tuple)) else cur.item()
    if isinstance(cur, np.ndarray) and cur.ndim == 0:
        cur = cur.item()
    if isinstance(cur, bytes):
        return cur.decode("utf-8")
    return str(cur)


class DuoRTPolicyServer:
    """Concurrent multi-stream WebSocket policy server speaking the OpenPI msgpack-numpy protocol."""

    def __init__(
        self,
        engine: Engine,
        *,
        model_id: str,
        normalizer: Optional[_CheckpointNormalizer] = None,
        action_horizon: Optional[int] = None,
        default_prompt: str = DEFAULT_SERVER_PROMPT,
        idle_evict_s: float = 0.5,
        host: str = "0.0.0.0",
        port: int = 8000,
    ) -> None:
        self.engine = engine
        self.model_id = model_id
        self.normalizer = normalizer
        self.action_horizon = action_horizon
        self.default_prompt = default_prompt
        self.idle_evict_s = float(idle_evict_s)
        self.host = host
        self.port = port

        n = engine.num_streams
        self._pool_lock = threading.Lock()
        self._next_conn_id = 1
        self._free_streams: Deque[int] = collections.deque(range(n))
        self._owner_conn: List[Optional[int]] = [None] * n
        self._conn_sid: Dict[int, int] = {}
        self._in_flight: List[bool] = [False] * n
        self._last_used_t: List[float] = [0.0] * n
        self._stream_locks = [threading.Lock() for _ in range(n)]
        self._last_prompt: List[str] = [default_prompt] * n
        self._needs_slow_sync: List[bool] = [True] * n

    def _new_conn_id(self) -> int:
        with self._pool_lock:
            cid = self._next_conn_id
            self._next_conn_id += 1
            return cid

    def _slow_has_slot_state(self, stream_id: int) -> bool:
        stg0 = self.engine._slow_stage0_for_stream(stream_id)
        return bool(stg0 is not None and getattr(stg0, "accepts_slow_state", False))

    def _slow_accepts_state(self, stream_id: int) -> bool:
        if self.normalizer is not None and self.normalizer.discrete_state_input:
            return True
        return self._slow_has_slot_state(stream_id)

    def _scrub_stream_locked(self, stream_id: int) -> None:
        if self._slow_has_slot_state(stream_id):
            self.engine.set_prompt(
                self.default_prompt,
                state=torch.zeros(1, dtype=torch.float32),
                stream_id=stream_id,
            )
            self._last_prompt[stream_id] = self.default_prompt
        elif self._last_prompt[stream_id] != self.default_prompt or (
            self.normalizer is not None and self.normalizer.discrete_state_input
        ):
            self.engine.set_prompt(self.default_prompt, stream_id=stream_id)
            self._last_prompt[stream_id] = self.default_prompt
        self._needs_slow_sync[stream_id] = True

    def _acquire_for_conn(self, conn_id: int) -> int:
        now = time.monotonic()
        reclaimed = False
        with self._pool_lock:
            cur_sid = self._conn_sid.get(conn_id)
            if cur_sid is not None:
                self._in_flight[cur_sid] = True
                self._last_used_t[cur_sid] = now
                return cur_sid

            if self._free_streams:
                sid = self._free_streams.popleft()
                self._owner_conn[sid] = conn_id
                self._conn_sid[conn_id] = sid
                self._in_flight[sid] = True
                self._last_used_t[sid] = now
                self._needs_slow_sync[sid] = True
                return sid

            # Reclaim the least-recently-used stream whose previous client has been idle >= idle_evict_s
            lru_sid: Optional[int] = None
            lru_t = now
            for s in range(self.engine.num_streams):
                if not self._in_flight[s] and (now - self._last_used_t[s]) >= self.idle_evict_s:
                    if lru_sid is None or self._last_used_t[s] < lru_t:
                        lru_sid = s
                        lru_t = self._last_used_t[s]

            if lru_sid is None:
                raise RuntimeError(
                    f"All {self.engine.num_streams} engine stream(s) are occupied by active clients; "
                    "launch 'duort serve --streams <N>' with higher concurrency"
                )

            sid = lru_sid
            prev_conn = self._owner_conn[sid]
            if prev_conn is not None and prev_conn > 0:
                self._conn_sid.pop(prev_conn, None)
            self._owner_conn[sid] = conn_id
            self._conn_sid[conn_id] = sid
            self._in_flight[sid] = True
            self._last_used_t[sid] = now
            reclaimed = True

        if reclaimed:
            with self._stream_locks[sid]:
                self._scrub_stream_locked(sid)
        return sid

    def _finish_call(self, conn_id: int, sid: int) -> None:
        with self._pool_lock:
            if self._owner_conn[sid] == conn_id:
                self._in_flight[sid] = False
                self._last_used_t[sid] = time.monotonic()

    def _release_conn(self, conn_id: int) -> None:
        with self._pool_lock:
            sid = self._conn_sid.pop(conn_id, None)
            if sid is None:
                return
            self._owner_conn[sid] = -1
            self._in_flight[sid] = True
        with self._stream_locks[sid]:
            self._scrub_stream_locked(sid)
        with self._pool_lock:
            self._owner_conn[sid] = None
            self._in_flight[sid] = False
            self._free_streams.append(sid)

    def infer_for_conn(
        self,
        obs: Dict[str, Any],
        *,
        conn_id: int,
        np,
    ) -> Tuple[int, Dict[str, Any]]:
        sid = self._acquire_for_conn(conn_id)
        try:
            res = self.infer_dict(obs, stream_id=sid, np=np)
            return sid, res
        finally:
            self._finish_call(conn_id, sid)

    def infer_dict(self, obs: Dict[str, Any], *, stream_id: int, np) -> Dict[str, Any]:
        sid = int(stream_id)
        if sid < 0 or sid >= self.engine.num_streams:
            raise IndexError(f"stream_id {sid} out of range [0, {self.engine.num_streams})")

        slow_obs = _extract_camera_tensor(
            obs,
            self.engine.slow_obs_shape,
            np,
            crop_fraction=self.normalizer.crop_fraction if self.normalizer is not None else None,
            letter_box=self.normalizer.letter_box_transform if self.normalizer is not None else False,
            video_modality_keys=self.normalizer.video_modality_keys if self.normalizer is not None else (),
        )
        raw_state = obs.get("observation/state", obs.get("state", obs.get("fast_obs")))
        if isinstance(raw_state, dict):
            st_dict: Optional[Dict[str, Any]] = raw_state
            raw_state = None
        else:
            st_dict = None
        has_state_dot = any(isinstance(k, str) and k.startswith("state.") for k in obs)
        raw_state_by_key: Dict[str, torch.Tensor] = {}
        if raw_state is None and self.normalizer is not None and self.normalizer.state_modality_keys:
            parts = []
            missing_sks: List[str] = []
            for sk in self.normalizer.state_modality_keys:
                exp_dim = self.normalizer.state_group_dims.get(sk)
                if exp_dim == 0:
                    z0 = np.zeros((0,), dtype=np.float32)
                    parts.append(z0)
                    raw_state_by_key[sk] = torch.zeros((0,), dtype=torch.float32)
                    continue
                cand = (
                    st_dict.get(sk)
                    if st_dict is not None and sk in st_dict
                    else obs.get(f"state.{sk}", obs.get(sk))
                )
                if cand is None:
                    missing_sks.append(str(sk))
                else:
                    arr_s = np.asarray(cand, dtype=np.float32)
                    if exp_dim is not None and exp_dim > 0 and arr_s.size > exp_dim and arr_s.shape[-1] == exp_dim:
                        arr_1d = arr_s.reshape(-1, exp_dim)[-1]
                    else:
                        arr_1d = arr_s.reshape(-1)
                    parts.append(arr_1d)
                    raw_state_by_key[sk] = torch.from_numpy(arr_1d.copy())
            if not missing_sks:
                raw_state = np.concatenate(parts, axis=0)
            elif st_dict is not None or has_state_dot or parts:
                raise KeyError(
                    f"Missing required state modality key(s) {missing_sks} in observation "
                    f"(expected state_modality_keys={list(self.normalizer.state_modality_keys)})"
                )
        norm_state: Optional[torch.Tensor] = None
        if raw_state is not None:
            st_t = torch.from_numpy(np.asarray(raw_state, dtype=np.float32).copy())
            if self.normalizer is not None:
                if not raw_state_by_key and self.normalizer.state_mode == "gr00t":
                    raw_state_by_key = self.normalizer.split_raw_state(st_t)
                norm_state = self.normalizer.normalize_state(st_t)
            else:
                norm_state = st_t
        elif self.normalizer is not None and self.normalizer.exclude_state:
            norm_state = self.normalizer.normalize_state(torch.zeros((0,), dtype=torch.float32))

        if self.normalizer is not None and self.normalizer.required_ref_state_keys:
            for req_sk in self.normalizer.required_ref_state_keys:
                if req_sk not in raw_state_by_key:
                    cand_ref = (
                        st_dict.get(req_sk)
                        if st_dict is not None and req_sk in st_dict
                        else obs.get(f"state.{req_sk}", obs.get(req_sk))
                    )
                    if cand_ref is not None:
                        arr_r = np.asarray(cand_ref, dtype=np.float32)
                        exp_d = self.normalizer.state_group_dims.get(req_sk)
                        if exp_d is not None and exp_d > 0 and arr_r.size > exp_d and arr_r.shape[-1] == exp_d:
                            arr_r = arr_r.reshape(-1, exp_d)[-1]
                        else:
                            arr_r = arr_r.reshape(-1)
                        raw_state_by_key[req_sk] = torch.from_numpy(arr_r.copy())

        raw_prompt = obs.get("prompt", obs.get("task"))
        if raw_prompt is None:
            lang_field = obs.get("language")
            lang_dict = lang_field if isinstance(lang_field, dict) else None
            if self.normalizer is not None and self.normalizer.language_modality_keys:
                for lk in self.normalizer.language_modality_keys:
                    cand = (
                        lang_dict.get(lk)
                        if lang_dict is not None and lk in lang_dict
                        else obs.get(f"language.{lk}", obs.get(lk))
                    )
                    if cand is not None:
                        raw_prompt = cand
                        break
            if raw_prompt is None and isinstance(lang_field, (str, bytes)):
                raw_prompt = lang_field
        prompt_str = _unwrap_prompt_str(raw_prompt, np)
        reset_req = bool(obs.get("reset", False))

        fast_obs: Optional[torch.Tensor] = None
        assert self.engine._fast_spec is not None
        if not self.engine._fast_spec.fast_obs_is_noise:
            if norm_state is None:
                raise ValueError("Model requires state / fast_obs in request dictionary")
            target_dim = self.engine.fast_obs_shape[-1]
            st_flat = norm_state.flatten()
            if st_flat.numel() < target_dim:
                st_flat = F.pad(st_flat, (0, target_dim - st_flat.numel()), value=0.0)
            else:
                st_flat = st_flat[:target_dim]
            fast_obs = st_flat.view(self.engine.fast_obs_shape)

        with self._stream_locks[sid]:
            prompt_changed = prompt_str is not None and prompt_str != self._last_prompt[sid]
            eff_prompt = prompt_str if prompt_str is not None else self._last_prompt[sid]
            eff_wait_slow = reset_req or self._needs_slow_sync[sid] or prompt_changed
            if eff_wait_slow and slow_obs is None:
                raise ValueError("Camera observation is required on stream initialization, reset, or prompt change")

            will_push_slow = eff_wait_slow or (slow_obs is not None and self.engine.should_refresh_slow(sid))
            slow_takes_state = self._slow_accepts_state(sid)
            if will_push_slow and slow_takes_state and norm_state is not None:
                self.engine.set_prompt(eff_prompt, state=norm_state, stream_id=sid)
                self._last_prompt[sid] = eff_prompt
            elif reset_req and norm_state is None and slow_takes_state:
                reset_kw = {"state": torch.zeros(1, dtype=torch.float32)} if self._slow_has_slot_state(sid) else {}
                self.engine.set_prompt(eff_prompt, stream_id=sid, **reset_kw)
                self._last_prompt[sid] = eff_prompt
            elif prompt_changed:
                self.engine.set_prompt(eff_prompt, stream_id=sid)
                self._last_prompt[sid] = eff_prompt

            chunk = self.engine.infer_chunk(
                slow_obs if will_push_slow else None,
                fast_obs,
                stream_id=sid,
                wait_slow=eff_wait_slow,
                cpu=True,
            )
            self._needs_slow_sync[sid] = False

        if self.normalizer is not None:
            actions_t = self.normalizer.unnormalize_actions(
                chunk,
                horizon=self.action_horizon,
                raw_state_by_key=raw_state_by_key,
            )
        else:
            actions_t = chunk[: self.action_horizon] if self.action_horizon is not None else chunk
        return {"actions": actions_t.numpy()}

    async def run(self) -> None:
        msgpack, np, websockets, ws_server, ws_frames = _require_serve_deps()
        packer_cls, unpackb = _make_msgpack_codec(msgpack, np)

        def _health_check(connection, request):
            if request.path == "/healthz":
                return connection.respond(http.HTTPStatus.OK, "OK\n")
            return None

        async def _handler(websocket):
            conn_id = self._new_conn_id()
            packer = packer_cls()
            try:
                out_dim = (
                    self.normalizer.out_action_dim
                    if self.normalizer is not None and self.normalizer.out_action_dim is not None
                    else self.engine.action_dim
                )
                eff_horizon = (
                    self.action_horizon
                    if self.action_horizon is not None
                    else (
                        self.normalizer.default_action_horizon
                        if self.normalizer is not None and self.normalizer.default_action_horizon is not None
                        else self.engine.horizon_steps
                    )
                )
                metadata = {
                    "engine": "duort",
                    "model": self.model_id,
                    "num_streams": self.engine.num_streams,
                    "action_horizon": eff_horizon,
                    "action_dim": out_dim,
                }
                await websocket.send(packer.pack(metadata))
                prev_total_s: Optional[float] = None
                while True:
                    t_start = time.monotonic()
                    raw_msg = await websocket.recv()
                    obs = unpackb(raw_msg)
                    t_infer0 = time.monotonic()
                    sid, result = await asyncio.to_thread(
                        self.infer_for_conn,
                        obs,
                        conn_id=conn_id,
                        np=np,
                    )
                    infer_ms = (time.monotonic() - t_infer0) * 1000.0
                    timing: Dict[str, float] = {"infer_ms": infer_ms, "stream_id": float(sid)}
                    if prev_total_s is not None:
                        timing["prev_total_ms"] = prev_total_s * 1000.0
                    result["server_timing"] = timing
                    await websocket.send(packer.pack(result))
                    prev_total_s = time.monotonic() - t_start
            except websockets.ConnectionClosed:
                return
            except Exception:
                try:
                    await websocket.send(traceback.format_exc())
                    await websocket.close(
                        code=ws_frames.CloseCode.INTERNAL_ERROR,
                        reason="Internal server error. Traceback sent in previous frame.",
                    )
                except websockets.ConnectionClosed:
                    return
                raise
            finally:
                await asyncio.to_thread(self._release_conn, conn_id)

        async with ws_server.serve(
            _handler,
            self.host,
            self.port,
            compression=None,
            max_size=None,
            ping_interval=None,
            ping_timeout=None,
            process_request=_health_check,
        ):
            print(
                f"[duort serve] Listening on ws://{self.host}:{self.port} "
                f"(healthcheck: http://{self.host}:{self.port}/healthz | "
                f"model={self.model_id} | streams={self.engine.num_streams})",
                flush=True,
            )
            await asyncio.Future()


def _parse_device_list(spec: Optional[str]) -> Optional[List[int]]:
    if not spec:
        return None
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def add_serve_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        type=str,
        default="lerobot/smolvla_base",
        help="Hugging Face repo ID, repo:subpath (safetensors or Orbax), or local checkpoint directory",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="WebSocket / HTTP healthcheck port (default: 8000)")
    parser.add_argument("--streams", type=int, default=8, help="Max concurrent robot streams (default: 8)")
    parser.add_argument("--slow-hz", type=float, default=5.0, help="Max background Slow VLM refresh rate per stream")
    parser.add_argument("--fast-hz", type=float, default=20.0, help="Target Fast chunk rate per stream")
    parser.add_argument("--deadline-ms", type=float, default=35.0, help="Fast batching deadline in ms")
    parser.add_argument("--chunk-size", type=int, default=None, help="Optional override for denoised chunk length")
    parser.add_argument("--action-horizon", type=int, default=None, help="Optional output action chunk length slice")
    parser.add_argument("--num-cameras", type=int, default=None, help="Optional override for active camera count")
    parser.add_argument(
        "--embodiment-tag",
        type=str,
        default=None,
        help="Embodiment tag for multi-embodiment checkpoints such as GR00T-N1.7 (e.g. 'libero_sim')",
    )
    parser.add_argument(
        "--embodiment-id",
        type=int,
        default=None,
        help="Optional explicit integer embodiment projector ID override",
    )
    parser.add_argument(
        "--discrete-state",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override discrete state prompt tokenization (--discrete-state / --no-discrete-state)",
    )
    parser.add_argument(
        "--prompt-len",
        type=int,
        default=None,
        help="Optional override for static prompt token capacity per stream",
    )
    parser.add_argument("--precision", choices=["bf16", "fp8", "auto"], default="bf16", help="Fast head precision")
    parser.add_argument("--slow-devices", type=str, default=None, help="Comma-separated Slow GPU IDs (e.g. '0')")
    parser.add_argument("--fast-devices", type=str, default=None, help="Comma-separated Fast GPU IDs (e.g. '1,2,3')")


def run_from_args(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("duort serve requires at least one NVIDIA CUDA GPU")
    _require_serve_deps()
    cfg, ckpt_dir = resolve_checkpoint(args.model)
    normalizer = _CheckpointNormalizer(
        cfg,
        ckpt_dir,
        discrete_state_override=args.discrete_state,
        embodiment_tag=args.embodiment_tag,
    )

    slow_devs = _parse_device_list(args.slow_devices)
    fast_devs = _parse_device_list(args.fast_devices)
    eff_fast = fast_devs if fast_devs is not None else (slow_devs if slow_devs is not None else [0])

    prec = args.precision
    if prec == "auto":
        prec = "fp8" if min(torch.cuda.get_device_capability(d) for d in eff_fast) >= (8, 9) else "bf16"

    model_kw: Dict[str, Any] = {}
    eff_emb_tag = normalizer.embodiment_tag or args.embodiment_tag
    if eff_emb_tag is not None:
        model_kw["embodiment_tag"] = eff_emb_tag
    if args.embodiment_id is not None:
        model_kw["embodiment_id"] = args.embodiment_id
    if args.prompt_len is not None:
        model_kw["prompt_len"] = args.prompt_len
    if args.chunk_size is not None:
        model_kw["chunk_size"] = args.chunk_size
    if args.num_cameras is not None:
        model_kw["num_cameras"] = args.num_cameras

    with Engine(
        str(ckpt_dir),
        num_streams=args.streams,
        slow_devices=slow_devs,
        fast_devices=fast_devs,
        slow_rate_hz=args.slow_hz,
        fast_rate_hz=args.fast_hz,
        deadline_ms=args.deadline_ms,
        slow_batch_size=min(4, args.streams),
        fast_precision=prec,
        rtc_inpaint=False,
        prompt=DEFAULT_SERVER_PROMPT,
        model_kwargs=model_kw or None,
    ) as engine:
        server = DuoRTPolicyServer(
            engine,
            model_id=args.model,
            normalizer=normalizer,
            action_horizon=args.action_horizon,
            default_prompt=DEFAULT_SERVER_PROMPT,
            host=args.host,
            port=args.port,
        )
        asyncio.run(server.run())


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="duort serve", description="Launch OpenPI-compatible DuoRT policy server")
    add_serve_args(parser)
    run_from_args(parser.parse_args(argv))


if __name__ == "__main__":
    main()
