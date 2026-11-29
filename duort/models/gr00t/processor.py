from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from ..base import PolicyProcessor, ProcessedObservation
from ..hub import load_hf_tokenizer
from ..processing import (
    _extract_direct_fast_obs,
    _to_float32_1d_tensor,
    extract_camera_tensor,
    pad_or_truncate_fast_obs,
    unwrap_prompt_str,
)
from .config import (
    GR00TConfig,
    _QWEN3_TOKENIZER_REPO,
    _QWEN3_VL_TOKENIZER_REPO,
    canonicalize_gr00t_embodiment_tag,
    is_gr00t_n17_config,
    resolve_gr00t_processor_dir,
)


def _to_state_group_tensor(cand: Any, exp_dim: Optional[int]) -> torch.Tensor:
    if isinstance(cand, torch.Tensor):
        t = cand.detach().cpu().to(dtype=torch.float32)
    else:
        import numpy as np

        t = torch.from_numpy(np.asarray(cand, dtype=np.float32).copy())
    if exp_dim is not None and exp_dim > 0 and t.numel() > exp_dim and t.ndim >= 2 and t.size(-1) == exp_dim:
        return t.reshape(-1, exp_dim)[-1].clone()
    return t.reshape(-1).clone()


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


class GR00TProcessor(PolicyProcessor):
    """Observation preprocessor, multi-embodiment normalizer, and SE(3) relative action unnormalizer for GR00T."""

    discrete_state_input: bool = False
    slow_state_input: bool = False

    def __init__(
        self,
        config: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
    ) -> None:
        if discrete_state_override is True:
            raise ValueError("GR00T does not support discrete state prompt tokenization (--discrete-state)")
        self.ckpt_dir = ckpt_dir
        self._is_n17 = is_gr00t_n17_config(config)
        default_tok = _QWEN3_VL_TOKENIZER_REPO if self._is_n17 else _QWEN3_TOKENIZER_REPO
        self.tokenizer_repo = str(config.get("tokenizer_repo", default_tok))
        self.formalize_language = bool(config.get("formalize_language", self._is_n17))
        self._tokenizer: Any = None

        self.out_action_dim: Optional[int] = None
        self.default_action_horizon: Optional[int] = (
            int(config["action_horizon"]) if "action_horizon" in config else None
        )
        self.max_action_horizon: Optional[int] = None
        self.crop_fraction: Optional[float] = None
        self.letter_box_transform: bool = False
        self.embodiment_tag: Optional[str] = embodiment_tag
        self.video_modality_keys: Tuple[str, ...] = ()
        self.state_modality_keys: Tuple[str, ...] = ()
        self.language_modality_keys: Tuple[str, ...] = ()
        self.camera_keys: Tuple[str, ...] = ()
        self.expected_num_cameras: Optional[int] = None
        self.action_gripper_range: Optional[Tuple[float, float]] = None
        self.exclude_state: bool = False

        self.state_mode = "none"
        self.action_mode = "none"
        self._st_clip_outliers: bool = False
        self._gr00t_state_groups: List[Dict[str, Any]] = []
        self._gr00t_action_groups: List[Dict[str, Any]] = []
        self.state_group_dims: Dict[str, int] = {}
        self.required_ref_state_keys: Tuple[str, ...] = ()

        proc_dir = resolve_gr00t_processor_dir(ckpt_dir)
        stats_json = proc_dir / "statistics.json"
        proc_json = proc_dir / "processor_config.json"
        if stats_json.is_file() and proc_json.is_file():
            self._load_gr00t_stats(config, stats_json, proc_json, embodiment_tag)
            return
        if self._is_n17 or stats_json.is_file() or proc_json.is_file():
            missing = [p.name for p in (stats_json, proc_json) if not p.is_file()]
            raise FileNotFoundError(
                f"GR00T checkpoint at {ckpt_dir} is missing required processor metadata: {', '.join(missing)}"
            )

    @classmethod
    def validate_checkpoint_dir(cls, config: Dict[str, Any], ckpt_dir: Path) -> bool:
        proc_dir = resolve_gr00t_processor_dir(ckpt_dir)
        has_stats = (proc_dir / "statistics.json").is_file()
        has_proc = (proc_dir / "processor_config.json").is_file()
        if is_gr00t_n17_config(config):
            return has_stats and has_proc
        if has_stats != has_proc:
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
    ) -> "GR00TProcessor":
        return cls(
            config,
            ckpt_dir,
            discrete_state_override=discrete_state_override,
            embodiment_tag=embodiment_tag,
        )

    def model_init_kwargs(self) -> Dict[str, Any]:
        return {"embodiment_tag": self.embodiment_tag} if self.embodiment_tag is not None else {}

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = load_hf_tokenizer(self.tokenizer_repo, checkpoint_dir=self.ckpt_dir)
        return self._tokenizer

    def prompt_capacity_for(self, instruction: str) -> int:
        tok = self._get_tokenizer()
        text = re.sub(r"[^\w\s]", "", instruction.lower()) if self.formalize_language else instruction.strip()
        raw_len = len(tok.encode(text, add_special_tokens=False).ids) + (2 if self._is_n17 else 0) + 8
        return max(GR00TConfig.prompt_len, ((raw_len + 7) // 8) * 8)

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

        if pk.get("formalize_language") is not None:
            self.formalize_language = bool(pk["formalize_language"])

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
                is_n17=self._is_n17,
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
            self.camera_keys = self.video_modality_keys
            vid_deltas = vid_mod.get("delta_indices") or [0]
            self.expected_num_cameras = len(self.video_modality_keys) * max(1, len(vid_deltas))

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
                min_t = torch.tensor(base_g["min"], dtype=torch.float32)
                act_dim = int(min_t.size(-1)) if min_t.numel() > 0 else 0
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

                if act_dim > 0 and (is_rel or a.ndim == 2 or b.ndim == 2):
                    self.supports_stepwise_postprocess = False
                if a.ndim == 2 or b.ndim == 2:
                    h_bounds = [int(t.size(0)) for t in (a, b) if t.ndim == 2]
                    if h_bounds and act_dim > 0:
                        grp_max_h = min(h_bounds)
                        self.max_action_horizon = (
                            grp_max_h if self.max_action_horizon is None else min(self.max_action_horizon, grp_max_h)
                        )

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
            non_empty_grps = [
                g for g in self._gr00t_action_groups if int(g["dim"]) > 0 and g["a"].numel() > 0 and g["b"].numel() > 0
            ]
            if non_empty_grps:
                g_grp = non_empty_grps[-1]
                ga = float(g_grp["a"].min().item())
                gb = float(g_grp["b"].max().item())
                if (
                    "gripper" in str(g_grp["key"]).lower()
                    and g_grp["mode"] == "minmax"
                    and not g_grp["is_relative"]
                    and -1e-4 <= ga <= 0.05
                    and 0.95 <= gb <= 1.0 + 1e-4
                ):
                    self.action_gripper_range = (0.0, 1.0)

    def split_raw_state(self, st: torch.Tensor) -> Dict[str, torch.Tensor]:
        flat = st.float().flatten()
        total_raw = sum(int(g["raw_dim"]) for g in self._gr00t_state_groups)
        if flat.numel() != total_raw:
            raise ValueError(
                f"Expected flat state of dim {total_raw} for embodiment {self.embodiment_tag!r}, got {flat.numel()}"
            )
        out: Dict[str, torch.Tensor] = {}
        for grp in self._gr00t_state_groups:
            off = int(grp["raw_offset"])
            dim = int(grp["raw_dim"])
            if dim == 0:
                out[grp["key"]] = torch.zeros((0,), dtype=torch.float32)
            else:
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
            if st.numel() != total_raw:
                raise ValueError(
                    f"Expected flat state of dim {total_raw} for embodiment {self.embodiment_tag!r}, got {st.numel()}"
                )
            chunks: List[torch.Tensor] = []
            for grp in self._gr00t_state_groups:
                off = int(grp["raw_offset"])
                dim = int(grp["raw_dim"])
                if dim == 0:
                    continue
                x = st[off : off + dim]
                mode = grp["mode"]
                if mode == "sincos":
                    chunks.append(torch.cat([torch.sin(x), torch.cos(x)], dim=0))
                elif mode == "meanstd":
                    a = grp["a"]
                    b = grp["b"]
                    valid = b != 0.0
                    chunks.append(torch.where(valid, (x - a) / torch.where(valid, b, torch.ones_like(b)), x))
                else:
                    a = grp["a"]
                    b = grp["b"]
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
            return torch.cat(chunks, dim=0) if chunks else torch.zeros((0,), dtype=torch.float32)
        return st

    def unnormalize_actions(
        self,
        chunk: torch.Tensor,
        *,
        horizon: Optional[int] = None,
        raw_state_by_key: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        out = super().postprocess_actions(chunk, horizon=horizon)
        if self.action_mode == "gr00t" and self._gr00t_action_groups:
            if self.out_action_dim is not None and out.size(1) < self.out_action_dim:
                raise ValueError(
                    f"Expected action chunk dim >= {self.out_action_dim} for embodiment {self.embodiment_tag!r}, "
                    f"got {out.size(1)}"
                )
            H = out.size(0)
            col = 0
            pieces: List[torch.Tensor] = []
            for grp in self._gr00t_action_groups:
                dim = int(grp["dim"])
                if dim == 0:
                    continue
                y = out[:, col : col + dim]
                col += dim
                a = grp["a"]
                b = grp["b"]
                if a.ndim == 2 or b.ndim == 2:
                    max_h = min(a.size(0) if a.ndim == 2 else H, b.size(0) if b.ndim == 2 else H)
                    if H > max_h:
                        raise ValueError(
                            f"Action horizon ({H}) exceeds statistics horizon ({max_h}) "
                            f"for action group {grp['key']!r} in embodiment {self.embodiment_tag!r}"
                        )
                a_h = a[:H, :dim] if a.ndim == 2 else a[:dim].unsqueeze(0)
                b_h = b[:H, :dim] if b.ndim == 2 else b[:dim].unsqueeze(0)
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
                    if ref.numel() != dim:
                        raise ValueError(
                            f"Reference state {s_key!r} has dim {ref.numel()}, expected {dim} for action {grp['key']!r}"
                        )
                    unnorm = _gr00t_rel_to_abs_group(
                        unnorm,
                        ref,
                        action_type=str(grp["action_type"]),
                        action_format=str(grp["action_format"]),
                    )
                pieces.append(unnorm)
            return torch.cat(pieces, dim=-1) if pieces else out[:, :0]
        return out

    def preprocess_observation(
        self,
        obs: Dict[str, Any],
        *,
        slow_obs_shape: Tuple[int, ...],
        fast_obs_shape: Tuple[int, ...] = (),
        fast_obs_is_noise: bool = False,
    ) -> ProcessedObservation:
        slow_obs = extract_camera_tensor(
            obs,
            slow_obs_shape,
            crop_fraction=self.crop_fraction,
            letter_box=self.letter_box_transform,
            video_modality_keys=self.video_modality_keys,
            expected_num_cameras=self.expected_num_cameras,
        )

        raw_state = obs.get("observation/state", obs.get("state"))
        if isinstance(raw_state, dict):
            st_dict: Optional[Dict[str, Any]] = raw_state
            raw_state = None
        else:
            st_dict = None
        has_state_dot = any(isinstance(k, str) and k.startswith("state.") for k in obs)
        raw_state_by_key: Dict[str, torch.Tensor] = {}

        if raw_state is None and self.state_modality_keys:
            parts: List[torch.Tensor] = []
            missing_sks: List[str] = []
            for sk in self.state_modality_keys:
                exp_dim = self.state_group_dims.get(sk)
                if exp_dim == 0:
                    z0 = torch.zeros((0,), dtype=torch.float32)
                    parts.append(z0)
                    raw_state_by_key[sk] = z0
                    continue
                cand = (
                    st_dict.get(sk)
                    if st_dict is not None and sk in st_dict
                    else obs.get(f"state.{sk}", obs.get(sk))
                )
                if cand is None:
                    missing_sks.append(str(sk))
                else:
                    t_1d = _to_state_group_tensor(cand, exp_dim)
                    parts.append(t_1d)
                    raw_state_by_key[sk] = t_1d
            if not missing_sks:
                raw_state = torch.cat(parts, dim=0) if parts else torch.zeros((0,), dtype=torch.float32)
            elif st_dict is not None or has_state_dot or parts:
                raise KeyError(
                    f"Missing required state modality key(s) {missing_sks} in observation "
                    f"(expected state_modality_keys={list(self.state_modality_keys)})"
                )

        norm_state: Optional[torch.Tensor] = None
        if raw_state is not None:
            st_t = _to_float32_1d_tensor(raw_state)
            if not raw_state_by_key and self.state_mode == "gr00t":
                raw_state_by_key = self.split_raw_state(st_t)
            norm_state = self.normalize_state(st_t)
        elif self.exclude_state:
            norm_state = self.normalize_state(torch.zeros((0,), dtype=torch.float32))

        if self.required_ref_state_keys:
            for req_sk in self.required_ref_state_keys:
                if req_sk not in raw_state_by_key:
                    cand_ref = (
                        st_dict.get(req_sk)
                        if st_dict is not None and req_sk in st_dict
                        else obs.get(f"state.{req_sk}", obs.get(req_sk))
                    )
                    if cand_ref is not None:
                        raw_state_by_key[req_sk] = _to_state_group_tensor(cand_ref, self.state_group_dims.get(req_sk))

        raw_prompt = obs.get("prompt", obs.get("task"))
        if raw_prompt is None:
            lang_field = obs.get("language")
            lang_dict = lang_field if isinstance(lang_field, dict) else None
            if self.language_modality_keys:
                for lk in self.language_modality_keys:
                    cand = (
                        lang_dict.get(lk)
                        if lang_dict is not None and lk in lang_dict
                        else obs.get(f"language.{lk}", obs.get(lk))
                    )
                    if cand is not None:
                        raw_prompt = cand
                        break
                if raw_prompt is None and lang_dict is not None:
                    raise KeyError(
                        f"Missing required language modality key(s) {list(self.language_modality_keys)} "
                        f"in observation['language']"
                    )
            if raw_prompt is None and lang_field is not None:
                raw_prompt = lang_field
        prompt_str = unwrap_prompt_str(raw_prompt)

        fast_obs = _extract_direct_fast_obs(obs, fast_obs_shape)
        if fast_obs is None and not fast_obs_is_noise:
            if norm_state is None:
                raise ValueError("Model requires state / fast_obs in request dictionary")
            fast_obs = pad_or_truncate_fast_obs(norm_state, fast_obs_shape)

        return ProcessedObservation(
            slow_obs=slow_obs,
            norm_state=norm_state,
            fast_obs=fast_obs,
            prompt=prompt_str,
            context={"raw_state_by_key": raw_state_by_key},
        )

    def postprocess_actions(
        self,
        chunk: torch.Tensor,
        *,
        horizon: Optional[int] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        raw_by_key = context.get("raw_state_by_key") if isinstance(context, dict) else None
        return self.unnormalize_actions(chunk, horizon=horizon, raw_state_by_key=raw_by_key)
