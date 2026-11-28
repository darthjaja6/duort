from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..channel import SemanticStateView, SlowCaptureContext, TemporalChannel, mark_sliceable
from .base import DualSystemDeployment, FastHead, ModelRegistry, SlowBackbone, validate_fast_precision
from .hub import SafetensorLoader, is_gr00t_n17_config, load_hf_tokenizer, resolve_gr00t_processor_dir
from .layers import (
    FP8Linear,
    Qwen3VLVisionTower,
    RMSNorm,
    SigLIPVisionTower,
    apply_rope_cos_sin,
    calibrate_fp8_submodules,
    capture_slow_calibration_sample,
)

_QWEN3_TOKENIZER_REPO = "Qwen/Qwen3-1.7B"
_QWEN3_VL_TOKENIZER_REPO = "Qwen/Qwen3-VL-2B-Instruct"

_QWEN_PAD_ID = 151643
_QWEN_IM_START_ID = 151644
_QWEN_IM_END_ID = 151645
_QWEN_VISION_START_ID = 151652
_QWEN_VISION_END_ID = 151653
_QWEN_USER_ID = 872
_QWEN_NEWLINE_ID = 198

_DEFAULT_N15_EMBODIMENT_IDS: Dict[str, int] = {
    "gr1": 24,
    "oxe_droid": 17,
    "agibot_genie1": 26,
    "new_embodiment": 31,
}

_DEFAULT_N17_EMBODIMENT_IDS: Dict[str, int] = {
    "simpler_env_google": 0,
    "simpler_env_widowx": 1,
    "libero_sim": 2,
    "droid_sim": 3,
    "new_embodiment": 10,
    "robocasa_panda_omron": 10,
    "robocasa_gr1_tabletop": 10,
    "unitree_g1_sonic": 11,
    "oxe_droid_relative_eef_relative_joint": 24,
    "real_g1_relative_eef_relative_joints": 25,
    "unitree_g1_full_body_with_waist_height_nav_cmd": 25,
    "real_r1_pro_sharpa_relative_eef": 26,
    "real_r1_pro_sharpa_relative_eef_human": 26,
    "real_r1_pro_sharpa_relative_eef_maxinsights": 26,
    "real_r1_pro_sharpa_relative_eef_mecka": 26,
    "xdof_relative_eef_relative_joint": 27,
    "xdof_relative_eef_relative_joint_subtask": 27,
}

_N17_ENUM_TAG_ALIASES: Dict[str, str] = {
    "oxe_droid_relative_eef_relative_joint": "oxe_droid_relative_eef_relative_joint",
    "xdof": "xdof_relative_eef_relative_joint",
    "xdof_subtask": "xdof_relative_eef_relative_joint_subtask",
    "real_g1": "real_g1_relative_eef_relative_joints",
    "real_r1_pro_sharpa": "real_r1_pro_sharpa_relative_eef",
    "real_r1_pro_sharpa_human": "real_r1_pro_sharpa_relative_eef_human",
    "real_r1_pro_sharpa_maxinsights": "real_r1_pro_sharpa_relative_eef_maxinsights",
    "real_r1_pro_sharpa_mecka": "real_r1_pro_sharpa_relative_eef_mecka",
    "unitree_g1": "unitree_g1_full_body_with_waist_height_nav_cmd",
    "unitree_g1_sonic": "unitree_g1_sonic",
    "simpler_env_google": "simpler_env_google",
    "simpler_env_widowx": "simpler_env_widowx",
    "libero_panda": "libero_sim",
    "new_embodiment": "new_embodiment",
    "robocasa_gr1_tabletop": "robocasa_gr1_tabletop",
    "robocasa_panda_omron": "robocasa_panda_omron",
}


def canonicalize_gr00t_embodiment_tag(
    tag: str,
    available_keys: Sequence[str] = (),
    *,
    is_n17: bool = True,
) -> str:
    raw = tag.strip()
    low = raw.lower()
    avail_by_low = {str(k).lower(): str(k) for k in available_keys}
    if is_n17 and low in _N17_ENUM_TAG_ALIASES:
        aliased = _N17_ENUM_TAG_ALIASES[low]
        if not avail_by_low or aliased.lower() in avail_by_low:
            return avail_by_low.get(aliased.lower(), aliased)
    if low in avail_by_low:
        return avail_by_low[low]
    if is_n17 and low in _N17_ENUM_TAG_ALIASES:
        return _N17_ENUM_TAG_ALIASES[low]
    return low if not is_n17 and low in _DEFAULT_N15_EMBODIMENT_IDS else raw


def _cfg_val(mapping: Dict[str, Any], key: str, default: Any = None) -> Any:
    v = mapping.get(key)
    return default if v is None else v


def _resolve_gr00t_embodiment_info(
    checkpoint_dir: Optional[Path],
    embodiment_tag: Optional[str],
    *,
    is_n17: bool = False,
    require_tag_on_multi: bool = True,
) -> Tuple[Optional[int], Optional[int], Optional[str], Dict[str, Any]]:
    if checkpoint_dir is not None and not is_n17 and (checkpoint_dir / "config.json").is_file():
        cfg_disk = json.loads((checkpoint_dir / "config.json").read_text(encoding="utf-8"))
        if isinstance(cfg_disk, dict):
            is_n17 = is_gr00t_n17_config(cfg_disk)

    mapping = dict(_DEFAULT_N17_EMBODIMENT_IDS if is_n17 else _DEFAULT_N15_EMBODIMENT_IDS)
    mod_cfgs: Dict[str, Any] = {}
    proc_kwargs: Dict[str, Any] = {}
    stats_tags: List[str] = []
    if checkpoint_dir is not None:
        proc_dir = resolve_gr00t_processor_dir(checkpoint_dir)
        emb_file = (
            proc_dir / "embodiment_id.json"
            if (proc_dir / "embodiment_id.json").is_file()
            else checkpoint_dir / "embodiment_id.json"
        )
        proc_file = proc_dir / "processor_config.json"
        stats_file = proc_dir / "statistics.json"
        if is_n17 and (embodiment_tag is not None or require_tag_on_multi):
            missing = [p.name for p in (proc_file, stats_file) if not p.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"GR00T-N1.7 checkpoint at {checkpoint_dir} is missing required metadata: {', '.join(missing)}"
                )
        if emb_file.is_file():
            loaded = json.loads(emb_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                for k, v in loaded.items():
                    mapping[str(k)] = int(v)
        if proc_file.is_file():
            p_cfg = json.loads(proc_file.read_text(encoding="utf-8"))
            raw_pk = p_cfg.get("processor_kwargs", {})
            if isinstance(raw_pk, dict):
                proc_kwargs = raw_pk
                raw_mc = raw_pk.get("modality_configs", {})
                if isinstance(raw_mc, dict):
                    mod_cfgs = raw_mc
        if stats_file.is_file():
            s_cfg = json.loads(stats_file.read_text(encoding="utf-8"))
            if isinstance(s_cfg, dict):
                stats_tags = sorted(str(k) for k in s_cfg)
        if not embodiment_tag:
            avail_tags = stats_tags if stats_tags else sorted(str(k) for k in mod_cfgs)
            if len(avail_tags) == 1:
                embodiment_tag = avail_tags[0]
            elif len(avail_tags) > 1 and require_tag_on_multi:
                raise ValueError(
                    f"Multi-embodiment GR00T checkpoint at {checkpoint_dir} requires "
                    f"embodiment_tag (or --embodiment-tag <tag>). Available tags: {', '.join(avail_tags)}"
                )
    if not embodiment_tag:
        return None, None, None, proc_kwargs

    pref_keys = stats_tags or list(mod_cfgs.keys()) or list(mapping.keys())
    canon_tag = canonicalize_gr00t_embodiment_tag(embodiment_tag, pref_keys, is_n17=is_n17)

    num_cams: Optional[int] = None
    tag_cfg = mod_cfgs.get(canon_tag)
    if isinstance(tag_cfg, dict):
        st_cfg = tag_cfg.get("state") or {}
        st_deltas = st_cfg.get("delta_indices") if isinstance(st_cfg, dict) else None
        if isinstance(st_deltas, (list, tuple)) and len(st_deltas) > 1:
            raise ValueError(
                f"Embodiment {canon_tag!r} uses multi-step state history "
                f"(delta_indices={st_deltas}), which is not supported"
            )
        vid_cfg = tag_cfg.get("video", {})
        if isinstance(vid_cfg, dict):
            v_keys = vid_cfg.get("modality_keys") or []
            v_deltas = vid_cfg.get("delta_indices") or [0]
            if v_keys:
                num_cams = len(v_keys) * max(1, len(v_deltas))
    map_by_low = {k.lower(): v for k, v in mapping.items()}
    if canon_tag not in mapping and canon_tag.lower() not in map_by_low:
        valid = ", ".join(sorted(mapping))
        raise ValueError(f"Unknown GR00T embodiment_tag {embodiment_tag!r}. Available tags: {valid}")
    eid = mapping[canon_tag] if canon_tag in mapping else map_by_low[canon_tag.lower()]
    return int(eid), num_cams, canon_tag, proc_kwargs


def resolve_gr00t_embodiment(
    checkpoint_dir: Optional[Path],
    embodiment_tag: Optional[str],
    *,
    is_n17: bool = False,
    require_tag_on_multi: bool = True,
) -> Tuple[Optional[int], Optional[int]]:
    """Resolves ``(embodiment_id, num_cameras)`` from ``embodiment_id.json`` and ``processor_config.json``."""
    eid, num_cams, _, _ = _resolve_gr00t_embodiment_info(
        checkpoint_dir,
        embodiment_tag,
        is_n17=is_n17,
        require_tag_on_multi=require_tag_on_multi,
    )
    return eid, num_cams


@dataclass
class GR00TConfig:
    """Configuration for NVIDIA Isaac GR00T-N1.5-3B and GR00T-N1.7-3B."""

    backbone_type: str = "eagle2"
    num_cameras: int = 2
    image_size: int = 224
    patch_size: int = 14
    spatial_merge_size: int = 1
    temporal_patch_size: int = 2
    num_vision_pos_embeds: int = 2304
    deepstack_visual_indexes: Tuple[int, ...] = (5, 11, 17)
    vision_width: int = 1152
    vision_mlp_dim: int = 4304
    vision_layers: int = 27
    vision_heads: int = 16

    llm_width: int = 2048
    llm_mlp_dim: int = 6144
    llm_layers: int = 12
    llm_heads: int = 16
    llm_kv_heads: int = 8
    llm_head_dim: int = 128
    llm_rope_theta: float = 1000000.0
    mrope_section: Tuple[int, int, int] = (24, 20, 20)
    vocab_size: int = 151680

    use_vlln: bool = True
    vl_sa_layers: int = 4
    vl_sa_heads: int = 32
    vl_sa_head_dim: int = 64
    vl_sa_mlp_dim: int = 8192

    dit_layers: int = 16
    dit_heads: int = 32
    dit_head_dim: int = 48
    dit_output_dim: int = 1024
    use_future_tokens: bool = True
    num_future_tokens: int = 32
    use_alternate_vl_dit: bool = False
    attend_text_every_n_blocks: int = 2
    add_pos_embed: bool = True
    num_embodiments: int = 32
    embodiment_id: int = 0
    max_pos_embeds: int = 1024

    chunk_size: int = 16
    action_dim: int = 32
    state_dim: int = 64
    num_inference_steps: int = 4
    num_timestep_buckets: int = 1000
    prompt_len: int = 32
    formalize_language: bool = False
    fast_precision: str = "bf16"
    rtc_conditioning_supported: bool = False
    tokenizer_repo: str = _QWEN3_TOKENIZER_REPO

    def __post_init__(self) -> None:
        validate_fast_precision(self.fast_precision)
        if self.backbone_type not in ("eagle2", "qwen3_vl"):
            raise ValueError(f"Unsupported GR00T backbone_type={self.backbone_type!r}; expected 'eagle2' or 'qwen3_vl'")

    @classmethod
    def n1_7(cls, **overrides: Any) -> "GR00TConfig":
        """Constructs a default NVIDIA Isaac GR00T-N1.7-3B configuration."""
        defaults: Dict[str, Any] = {
            "backbone_type": "qwen3_vl",
            "image_size": 256,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_vision_pos_embeds": 2304,
            "deepstack_visual_indexes": (5, 11, 17),
            "vision_width": 1024,
            "vision_mlp_dim": 4096,
            "vision_layers": 24,
            "vision_heads": 16,
            "llm_layers": 16,
            "llm_rope_theta": 5000000.0,
            "mrope_section": (24, 20, 20),
            "vocab_size": 151936,
            "dit_layers": 32,
            "use_future_tokens": False,
            "num_future_tokens": 0,
            "use_alternate_vl_dit": True,
            "attend_text_every_n_blocks": 2,
            "chunk_size": 40,
            "action_dim": 132,
            "state_dim": 132,
            "formalize_language": True,
            "tokenizer_repo": _QWEN3_VL_TOKENIZER_REPO,
        }
        defaults.update(overrides)
        return cls(**defaults)

    @property
    def dit_dim(self) -> int:
        return self.dit_heads * self.dit_head_dim

    @property
    def patches_per_camera(self) -> int:
        side = (self.image_size // self.patch_size) // self.spatial_merge_size
        return side * side

    @property
    def vision_prefix_len(self) -> int:
        if self.backbone_type == "qwen3_vl":
            return 3 + self.num_cameras * (2 + self.patches_per_camera)
        return self.num_cameras * self.patches_per_camera

    @property
    def prefix_seq_len(self) -> int:
        return self.vision_prefix_len + self.prompt_len

    def image_token_indices(self) -> List[int]:
        ppc = self.patches_per_camera
        if self.backbone_type == "qwen3_vl":
            out: List[int] = []
            for v in range(self.num_cameras):
                start = 3 + v * (2 + ppc) + 1
                out.extend(range(start, start + ppc))
            return out
        return list(range(self.num_cameras * ppc))

    @classmethod
    def from_dict(cls, d: Dict[str, Any], **overrides: Any) -> "GR00TConfig":
        if bool(_cfg_val(d, "strict_action_padding_mask", False)):
            raise ValueError("GR00T checkpoints with strict_action_padding_mask=True are not supported")
        state_hist = int(_cfg_val(d, "state_history_length", 1))
        if state_hist != 1:
            raise ValueError(
                f"GR00T checkpoints with state_history_length={state_hist} (!= 1) are not supported"
            )

        if is_gr00t_n17_config(d):
            dm = _cfg_val(d, "diffusion_model_cfg", {})
            vlsa = _cfg_val(d, "vl_self_attention_cfg", {})
            use_vl_sa = bool(_cfg_val(d, "use_vl_self_attention", True))
            use_alb = bool(_cfg_val(d, "use_albumentations", _cfg_val(d, "use_albumentations_transforms", True)))
            tgt_sz = d.get("image_target_size")
            tgt_edge = (
                int(tgt_sz[0])
                if isinstance(tgt_sz, (list, tuple)) and tgt_sz and tgt_sz[0] is not None
                else None
            )
            short_raw = d.get("shortest_image_edge")
            short_edge = int(short_raw) if short_raw is not None else None
            if use_alb:
                img_sz = short_edge if short_edge is not None else (tgt_edge if tgt_edge is not None else 256)
            else:
                img_sz = tgt_edge if tgt_edge is not None else (short_edge if short_edge is not None else 256)
            raw_chunk = overrides.get("chunk_size")
            chunk = int(raw_chunk if raw_chunk is not None else _cfg_val(d, "action_horizon", 40))
            use_fut = bool(_cfg_val(d, "use_future_tokens", False))
            n17_kw: Dict[str, Any] = {
                "image_size": img_sz,
                "llm_width": int(_cfg_val(d, "backbone_embedding_dim", 2048)),
                "llm_layers": int(_cfg_val(d, "select_layer", 16)),
                "use_vlln": bool(_cfg_val(d, "use_vlln", True)),
                "vl_sa_layers": int(_cfg_val(vlsa, "num_layers", 4)) if use_vl_sa else 0,
                "vl_sa_heads": int(_cfg_val(vlsa, "num_attention_heads", 32)),
                "vl_sa_head_dim": int(_cfg_val(vlsa, "attention_head_dim", 64)),
                "dit_layers": int(_cfg_val(dm, "num_layers", 32)),
                "dit_heads": int(_cfg_val(dm, "num_attention_heads", 32)),
                "dit_head_dim": int(_cfg_val(dm, "attention_head_dim", 48)),
                "dit_output_dim": int(_cfg_val(dm, "output_dim", _cfg_val(d, "hidden_size", 1024))),
                "use_future_tokens": use_fut,
                "num_future_tokens": int(_cfg_val(d, "num_target_vision_tokens", 32)) if use_fut else 0,
                "use_alternate_vl_dit": bool(_cfg_val(d, "use_alternate_vl_dit", True)),
                "attend_text_every_n_blocks": int(_cfg_val(d, "attend_text_every_n_blocks", 2)),
                "add_pos_embed": bool(_cfg_val(d, "add_pos_embed", True)),
                "num_embodiments": int(_cfg_val(d, "max_num_embodiments", 32)),
                "max_pos_embeds": int(_cfg_val(d, "max_seq_len", 1024)),
                "chunk_size": chunk,
                "action_dim": int(_cfg_val(d, "max_action_dim", 132)),
                "state_dim": int(_cfg_val(d, "max_state_dim", 132)),
                "num_inference_steps": int(_cfg_val(d, "num_inference_timesteps", 4)),
                "num_timestep_buckets": int(_cfg_val(d, "num_timestep_buckets", 1000)),
                "formalize_language": bool(_cfg_val(d, "formalize_language", True)),
                "rtc_conditioning_supported": bool(_cfg_val(d, "rtc_conditioning_supported", False)),
            }
            n17_kw.update(overrides)
            return cls.n1_7(**n17_kw)

        ah = _cfg_val(d, "action_head_cfg", {})
        dm = _cfg_val(ah, "diffusion_model_cfg", {})
        vlsa = _cfg_val(ah, "vl_self_attention_cfg", {})
        bb = _cfg_val(d, "backbone_cfg", {})

        raw_chunk = overrides.get("chunk_size")
        chunk = int(
            raw_chunk
            if raw_chunk is not None
            else _cfg_val(d, "action_horizon", _cfg_val(ah, "action_horizon", 16))
        )
        use_fut = bool(_cfg_val(ah, "use_future_tokens", True))

        kwargs: Dict[str, Any] = {
            "llm_layers": int(_cfg_val(bb, "select_layer", 12)),
            "use_vlln": bool(_cfg_val(ah, "use_vlln", True)),
            "vl_sa_layers": int(_cfg_val(vlsa, "num_layers", 4)),
            "vl_sa_heads": int(_cfg_val(vlsa, "num_attention_heads", 32)),
            "vl_sa_head_dim": int(_cfg_val(vlsa, "attention_head_dim", 64)),
            "dit_layers": int(_cfg_val(dm, "num_layers", 16)),
            "dit_heads": int(_cfg_val(dm, "num_attention_heads", 32)),
            "dit_head_dim": int(_cfg_val(dm, "attention_head_dim", 48)),
            "dit_output_dim": int(_cfg_val(dm, "output_dim", 1024)),
            "use_future_tokens": use_fut,
            "num_future_tokens": int(_cfg_val(ah, "num_target_vision_tokens", 32)) if use_fut else 0,
            "use_alternate_vl_dit": bool(_cfg_val(ah, "use_alternate_vl_dit", False)),
            "attend_text_every_n_blocks": int(_cfg_val(ah, "attend_text_every_n_blocks", 2)),
            "add_pos_embed": bool(_cfg_val(ah, "add_pos_embed", True)),
            "chunk_size": chunk,
            "action_dim": int(_cfg_val(d, "action_dim", _cfg_val(ah, "action_dim", 32))),
            "state_dim": int(_cfg_val(ah, "max_state_dim", 64)),
            "num_inference_steps": int(_cfg_val(ah, "num_inference_timesteps", 4)),
            "num_timestep_buckets": int(_cfg_val(ah, "num_timestep_buckets", 1000)),
            "rtc_conditioning_supported": bool(_cfg_val(d, "rtc_conditioning_supported", False)),
        }
        kwargs.update(overrides)
        return cls(**kwargs)


def _build_slow_rope_cos_sin(cfg: GR00TConfig, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        cfg.llm_rope_theta ** (torch.arange(0, cfg.llm_head_dim, 2, dtype=torch.float32, device=device) / float(cfg.llm_head_dim))
    )
    if cfg.backbone_type == "qwen3_vl":
        llm_side = (cfg.image_size // cfg.patch_size) // cfg.spatial_merge_size
        pos_blocks: List[torch.Tensor] = [
            torch.arange(3, dtype=torch.float32, device=device).view(1, -1).expand(3, -1)
        ]
        cur = 3
        for _ in range(cfg.num_cameras):
            pos_blocks.append(torch.full((3, 1), float(cur), dtype=torch.float32, device=device))
            cur += 1
            t_grid = torch.full((llm_side, llm_side), float(cur), dtype=torch.float32, device=device)
            h_ax = torch.arange(llm_side, dtype=torch.float32, device=device) + float(cur)
            w_ax = torch.arange(llm_side, dtype=torch.float32, device=device) + float(cur)
            h_grid, w_grid = torch.meshgrid(h_ax, w_ax, indexing="ij")
            pos_blocks.append(torch.stack([t_grid, h_grid, w_grid], dim=0).reshape(3, -1))
            cur += llm_side
            pos_blocks.append(torch.full((3, 1), float(cur), dtype=torch.float32, device=device))
            cur += 1
        pos_blocks.append(
            (torch.arange(cfg.prompt_len, dtype=torch.float32, device=device) + float(cur)).view(1, -1).expand(3, -1)
        )
        pos_3d = torch.cat(pos_blocks, dim=1)
        freqs = pos_3d.unsqueeze(-1) * inv_freq.view(1, 1, -1)
        merged = freqs[0].clone()
        for axis, offset in ((1, 1), (2, 2)):
            upper = min(cfg.mrope_section[axis] * 3, freqs.size(-1))
            merged[:, offset:upper:3] = freqs[axis, :, offset:upper:3]
        angles = torch.cat([merged, merged], dim=-1).unsqueeze(0)
    else:
        pos_1d = torch.arange(cfg.prefix_seq_len, dtype=torch.float32, device=device)
        freqs = pos_1d.unsqueeze(-1) * inv_freq.unsqueeze(0)
        angles = torch.cat([freqs, freqs], dim=-1).unsqueeze(0)
    return torch.cos(angles), torch.sin(angles)


class _Qwen3SlowAttn(nn.Module):
    def __init__(self, cfg: GR00TConfig, device: torch.device) -> None:
        super().__init__()
        self.num_heads = cfg.llm_heads
        self.num_kv_heads = cfg.llm_kv_heads
        self.head_dim = cfg.llm_head_dim
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        self.input_layernorm = RMSNorm(cfg.llm_width, eps=1e-6, device=device)
        self.q_proj = nn.Linear(cfg.llm_width, q_dim, bias=False, device=device, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(cfg.llm_width, kv_dim, bias=False, device=device, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(cfg.llm_width, kv_dim, bias=False, device=device, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(q_dim, cfg.llm_width, bias=False, device=device, dtype=torch.bfloat16)
        self.q_norm = RMSNorm(self.head_dim, eps=1e-6, device=device)
        self.k_norm = RMSNorm(self.head_dim, eps=1e-6, device=device)
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_norm(self.q_proj(h).view(B, S, self.num_heads, self.head_dim))
        k = self.k_norm(self.k_proj(h).view(B, S, self.num_kv_heads, self.head_dim))
        v = self.v_proj(h).view(B, S, self.num_kv_heads, self.head_dim)
        q = apply_rope_cos_sin(q, rope_cos, rope_sin)
        k = apply_rope_cos_sin(k, rope_cos, rope_sin)
        groups = self.num_heads // self.num_kv_heads
        k_exp = k.transpose(1, 2).repeat_interleave(groups, dim=1)
        v_exp = v.transpose(1, 2).repeat_interleave(groups, dim=1)
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k_exp, v_exp, is_causal=True).transpose(1, 2)
        return x + self.o_proj(attn.reshape(B, S, self.num_heads * self.head_dim))


class _Qwen3SlowMLP(nn.Module):
    def __init__(self, cfg: GR00TConfig, device: torch.device) -> None:
        super().__init__()
        self.post_attention_layernorm = RMSNorm(cfg.llm_width, eps=1e-6, device=device)
        self.gate_proj = mark_sliceable(
            nn.Linear(cfg.llm_width, cfg.llm_mlp_dim, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.up_proj = mark_sliceable(
            nn.Linear(cfg.llm_width, cfg.llm_mlp_dim, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.down_proj = mark_sliceable(
            nn.Linear(cfg.llm_mlp_dim, cfg.llm_width, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.post_attention_layernorm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, cfg: GR00TConfig, device: torch.device) -> None:
        super().__init__()
        self.attn = mark_sliceable(_Qwen3SlowAttn(cfg, device))
        self.mlp = mark_sliceable(_Qwen3SlowMLP(cfg, device))
        self.requires_grad_(False)

    def load_weights(self, loader: SafetensorLoader, prefix: str, device: torch.device) -> None:
        with torch.no_grad():
            self.attn.input_layernorm.weight.copy_(
                loader.tensor(f"{prefix}.input_layernorm.weight", device=device)
            )
            self.attn.q_norm.weight.copy_(loader.tensor(f"{prefix}.self_attn.q_norm.weight", device=device))
            self.attn.k_norm.weight.copy_(loader.tensor(f"{prefix}.self_attn.k_norm.weight", device=device))
            loader.load_linear(self.attn.q_proj, f"{prefix}.self_attn.q_proj", device=device)
            loader.load_linear(self.attn.k_proj, f"{prefix}.self_attn.k_proj", device=device)
            loader.load_linear(self.attn.v_proj, f"{prefix}.self_attn.v_proj", device=device)
            loader.load_linear(self.attn.o_proj, f"{prefix}.self_attn.o_proj", device=device)
            self.mlp.post_attention_layernorm.weight.copy_(
                loader.tensor(f"{prefix}.post_attention_layernorm.weight", device=device)
            )
            loader.load_linear(self.mlp.gate_proj, f"{prefix}.mlp.gate_proj", device=device)
            loader.load_linear(self.mlp.up_proj, f"{prefix}.mlp.up_proj", device=device)
            loader.load_linear(self.mlp.down_proj, f"{prefix}.mlp.down_proj", device=device)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.attn(x, rope_cos, rope_sin))


class VLSelfAttnBlock(nn.Module):
    """4-layer VL refinement Transformer at the top of GR00T's Slow encoder."""

    def __init__(self, cfg: GR00TConfig, device: torch.device) -> None:
        super().__init__()
        self.heads = cfg.vl_sa_heads
        self.head_dim = cfg.vl_sa_head_dim
        dim = self.heads * self.head_dim
        self.norm1 = nn.LayerNorm(dim, eps=1e-5, device=device, dtype=torch.bfloat16)
        self.to_q = nn.Linear(dim, dim, bias=True, device=device, dtype=torch.bfloat16)
        self.to_k = nn.Linear(dim, dim, bias=True, device=device, dtype=torch.bfloat16)
        self.to_v = nn.Linear(dim, dim, bias=True, device=device, dtype=torch.bfloat16)
        self.to_out = mark_sliceable(nn.Linear(dim, dim, bias=True, device=device, dtype=torch.bfloat16))
        self.norm3 = nn.LayerNorm(dim, eps=1e-5, device=device, dtype=torch.bfloat16)
        self.ff_in = mark_sliceable(
            nn.Linear(dim, cfg.vl_sa_mlp_dim, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.ff_out = mark_sliceable(
            nn.Linear(cfg.vl_sa_mlp_dim, dim, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.requires_grad_(False)

    def load_weights(self, loader: SafetensorLoader, prefix: str, device: torch.device) -> None:
        with torch.no_grad():
            self.norm1.weight.copy_(loader.tensor(f"{prefix}.norm1.weight", device=device))
            self.norm1.bias.copy_(loader.tensor(f"{prefix}.norm1.bias", device=device))
            self.norm3.weight.copy_(loader.tensor(f"{prefix}.norm3.weight", device=device))
            self.norm3.bias.copy_(loader.tensor(f"{prefix}.norm3.bias", device=device))
            loader.load_linear(self.to_q, f"{prefix}.attn1.to_q", device=device)
            loader.load_linear(self.to_k, f"{prefix}.attn1.to_k", device=device)
            loader.load_linear(self.to_v, f"{prefix}.attn1.to_v", device=device)
            loader.load_linear(self.to_out, f"{prefix}.attn1.to_out.0", device=device)
            loader.load_linear(self.ff_in, f"{prefix}.ff.net.0.proj", device=device)
            loader.load_linear(self.ff_out, f"{prefix}.ff.net.2", device=device)

    def forward(
        self,
        x: torch.Tensor,
        pos_ids: torch.Tensor,
        seq_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        q = self.to_q(h).view(B, S, self.heads, self.head_dim).transpose(1, 2)
        k = self.to_k(h).view(B, S, self.heads, self.head_dim).transpose(1, 2)
        v = self.to_v(h).view(B, S, self.heads, self.head_dim).transpose(1, 2)
        attn_mask = (
            pos_ids.view(1, 1, 1, S) < seq_lens.to(torch.int64).clamp(1, S).view(B, 1, 1, 1)
            if seq_lens is not None
            else None
        )
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask).transpose(1, 2).reshape(B, S, D)
        x = x + self.to_out(attn)
        h2 = F.gelu(self.ff_in(self.norm3(x)), approximate="tanh")
        return x + self.ff_out(h2)


class GR00TSlowStage(SlowBackbone):
    """Pipeline-capable System-2 Slow encoder for GR00T-N1.5 (Eagle2) and GR00T-N1.7 (Cosmos-Reason2 / Qwen3-VL)."""

    def __init__(
        self,
        cfg: GR00TConfig,
        *,
        layer_start: int = 0,
        layer_end: Optional[int] = None,
        is_first_stage: bool = True,
        is_last_stage: bool = True,
        device: Union[str, torch.device] = "cuda:0",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.cfg = cfg
        self.layer_start = layer_start
        self.layer_end = cfg.llm_layers if layer_end is None else layer_end
        self.is_first_stage = is_first_stage
        self.is_last_stage = is_last_stage

        if cfg.backbone_type == "qwen3_vl" and is_first_stage and self.layer_end < len(cfg.deepstack_visual_indexes):
            raise ValueError(
                f"Stage 0 of GR00T Qwen3-VL must cover at least {len(cfg.deepstack_visual_indexes)} LLM layers "
                f"for DeepStack visual fusion (got layer_end={self.layer_end})"
            )

        self.channel = TemporalChannel(
            hidden_dim=cfg.llm_width,
            seq_len=cfg.prefix_seq_len,
            mode="hidden",
        )
        self.obs_shape = (cfg.num_cameras, 3, cfg.image_size, cfg.image_size)

        if is_first_stage:
            if cfg.backbone_type == "qwen3_vl":
                self.vision_tower: Optional[nn.Module] = Qwen3VLVisionTower(
                    hidden_size=cfg.vision_width,
                    out_hidden_size=cfg.llm_width,
                    intermediate_size=cfg.vision_mlp_dim,
                    num_layers=cfg.vision_layers,
                    num_heads=cfg.vision_heads,
                    image_size=cfg.image_size,
                    patch_size=cfg.patch_size,
                    spatial_merge_size=cfg.spatial_merge_size,
                    temporal_patch_size=cfg.temporal_patch_size,
                    num_position_embeddings=cfg.num_vision_pos_embeds,
                    deepstack_visual_indexes=cfg.deepstack_visual_indexes,
                    device=dev,
                )
                self.mlp1: Optional[nn.Linear] = None
                self.register_buffer(
                    "user_hdr_emb",
                    torch.zeros((1, 3, cfg.llm_width), dtype=torch.bfloat16, device=dev),
                )
                self.register_buffer(
                    "vstart_emb",
                    torch.zeros((1, 1, cfg.llm_width), dtype=torch.bfloat16, device=dev),
                )
                self.register_buffer(
                    "vend_emb",
                    torch.zeros((1, 1, cfg.llm_width), dtype=torch.bfloat16, device=dev),
                )
                self.register_buffer(
                    "img_token_idx",
                    torch.tensor(cfg.image_token_indices(), dtype=torch.long, device=dev),
                )
            else:
                self.vision_tower = SigLIPVisionTower(
                    hidden_size=cfg.vision_width,
                    intermediate_size=cfg.vision_mlp_dim,
                    num_layers=cfg.vision_layers,
                    num_heads=cfg.vision_heads,
                    image_size=cfg.image_size,
                    patch_size=cfg.patch_size,
                    device=dev,
                )
                self.mlp1 = mark_sliceable(
                    nn.Linear(cfg.vision_width, cfg.llm_width, bias=True, device=dev, dtype=torch.bfloat16)
                )
            self._init_prompt_ring(cfg.prompt_len, cfg.llm_width, cfg.prefix_seq_len, dev)
        else:
            self.vision_tower = None
            self.mlp1 = None

        rope_cos, rope_sin = _build_slow_rope_cos_sin(cfg, dev)
        self.register_buffer("rope_cos", rope_cos)
        self.register_buffer("rope_sin", rope_sin)
        self.register_buffer("pos_ids", torch.arange(cfg.prefix_seq_len, dtype=torch.int64, device=dev))
        self.llm_layers = nn.ModuleList(
            [Qwen3DecoderLayer(cfg, dev) for _ in range(self.layer_start, self.layer_end)]
        )

        if is_last_stage:
            # Upstream Qwen3Backbone (GR00T-N1.7) returns pre-norm hidden_states[-1] directly into vlln,
            # whereas EagleBackbone (GR00T-N1.5) returns post-norm hidden_states[select_layer].
            self.llm_norm: Optional[RMSNorm] = (
                None
                if cfg.backbone_type == "qwen3_vl"
                else RMSNorm(cfg.llm_width, eps=1e-6, device=dev)
            )
            self.vlln: Optional[nn.LayerNorm] = (
                nn.LayerNorm(cfg.llm_width, eps=1e-5, device=dev, dtype=torch.bfloat16)
                if cfg.use_vlln
                else None
            )
            self.vl_blocks: Optional[nn.ModuleList] = nn.ModuleList(
                [mark_sliceable(VLSelfAttnBlock(cfg, dev)) for _ in range(cfg.vl_sa_layers)]
            )
        else:
            self.llm_norm = None
            self.vlln = None
            self.vl_blocks = None

        self._embed_weight_cpu: Optional[torch.Tensor] = None
        self._checkpoint_dir: Optional[Path] = None
        self._tokenizer: Any = None
        self.requires_grad_(False)

    def load_weights(
        self,
        loader: SafetensorLoader,
        device: Union[str, torch.device],
        *,
        embed_weight_cpu: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dev = torch.device(device)
        self._checkpoint_dir = loader.ckpt_dir
        is_qwen3_vl = self.cfg.backbone_type == "qwen3_vl"
        llm_root = (
            "backbone.model.model.language_model"
            if is_qwen3_vl
            else "backbone.eagle_model.language_model.model"
        )

        if embed_weight_cpu is None:
            embed_weight_cpu = loader.tensor(
                f"{llm_root}.embed_tokens.weight",
                device="cpu",
                dtype=torch.bfloat16,
            )

        if self.is_first_stage:
            assert self.vision_tower is not None
            if is_qwen3_vl:
                assert isinstance(self.vision_tower, Qwen3VLVisionTower)
                self.vision_tower.load_weights(loader, "backbone.model.model.visual", dev)
                with torch.no_grad():
                    hdr_ids = torch.tensor([_QWEN_IM_START_ID, _QWEN_USER_ID, _QWEN_NEWLINE_ID], dtype=torch.long)
                    self.user_hdr_emb.copy_(F.embedding(hdr_ids, embed_weight_cpu).unsqueeze(0).to(device=dev))
                    self.vstart_emb.copy_(
                        embed_weight_cpu[_QWEN_VISION_START_ID].view(1, 1, -1).to(device=dev)
                    )
                    self.vend_emb.copy_(
                        embed_weight_cpu[_QWEN_VISION_END_ID].view(1, 1, -1).to(device=dev)
                    )
            else:
                assert isinstance(self.vision_tower, SigLIPVisionTower) and self.mlp1 is not None
                self.vision_tower.load_weights(loader, "backbone.eagle_model.vision_model.vision_model", dev)
                loader.load_linear(self.mlp1, "backbone.eagle_model.mlp1.0", device=dev)
            self._embed_weight_cpu = embed_weight_cpu

        for local_i, layer in enumerate(self.llm_layers):
            g_idx = self.layer_start + local_i
            layer.load_weights(loader, f"{llm_root}.layers.{g_idx}", dev)

        if self.is_last_stage:
            assert self.vl_blocks is not None
            with torch.no_grad():
                if self.llm_norm is not None:
                    self.llm_norm.weight.copy_(loader.tensor(f"{llm_root}.norm.weight", device=dev))
                if self.vlln is not None:
                    self.vlln.weight.copy_(loader.tensor("action_head.vlln.weight", device=dev))
                    self.vlln.bias.copy_(loader.tensor("action_head.vlln.bias", device=dev))
            for idx, blk in enumerate(self.vl_blocks):
                blk.load_weights(loader, f"action_head.vl_self_attention.transformer_blocks.{idx}", dev)

        return embed_weight_cpu

    def _get_tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = load_hf_tokenizer(self.cfg.tokenizer_repo, checkpoint_dir=self._checkpoint_dir)
        return self._tokenizer

    @torch.no_grad()
    def set_prompt(
        self,
        prompt: Union[str, Sequence[int], torch.Tensor],
        *,
        stream_id: Optional[int] = None,
        busy_rows: Tuple[int, int] = (-1, -1),
    ) -> None:
        if not self.is_first_stage:
            return
        vis_pref = self.cfg.vision_prefix_len
        if isinstance(prompt, torch.Tensor) and prompt.is_floating_point():
            emb_in = prompt.squeeze(0) if prompt.ndim == 3 and prompt.size(0) == 1 else prompt
            if emb_in.ndim != 2 or emb_in.size(1) != self.cfg.llm_width:
                raise ValueError(
                    f"Floating-point prompt embedding must have shape [L, {self.cfg.llm_width}], "
                    f"got {tuple(prompt.shape)}"
                )
            emb = emb_in.to(dtype=torch.bfloat16)
            valid_prompt_len = max(1, min(int(emb.size(0)), self.cfg.prompt_len))
            if emb.size(0) >= self.cfg.prompt_len:
                emb = emb[: self.cfg.prompt_len]
            else:
                emb = F.pad(emb, (0, 0, 0, self.cfg.prompt_len - emb.size(0)), value=0.0)
            self._write_prompt_slot(emb, vis_pref + valid_prompt_len, stream_id, busy_rows)
            return

        if self._embed_weight_cpu is None:
            raise RuntimeError(
                "GR00TSlowBackbone cannot embed text or token IDs without loaded vocabulary weights; "
                "load a checkpoint or pass 2D floating-point prompt embeddings [L, llm_width]"
            )

        if isinstance(prompt, str):
            text = re.sub(r"[^\w\s]", "", prompt.lower()) if self.cfg.formalize_language else prompt
            tok = self._get_tokenizer()
            ids = tok.encode(text, add_special_tokens=False).ids
        elif isinstance(prompt, torch.Tensor):
            ids = [int(v) for v in prompt.flatten().tolist()]
        else:
            ids = [int(v) for v in prompt]

        if self.cfg.backbone_type == "qwen3_vl" and _QWEN_IM_END_ID not in ids:
            max_body = max(0, self.cfg.prompt_len - 2)
            ids = ids[:max_body] + [_QWEN_IM_END_ID, _QWEN_NEWLINE_ID]

        valid_prompt_len = max(1, min(len(ids), self.cfg.prompt_len))
        if len(ids) >= self.cfg.prompt_len:
            ids = ids[: self.cfg.prompt_len]
        else:
            ids = ids + [_QWEN_PAD_ID] * (self.cfg.prompt_len - len(ids))

        idx_t = torch.tensor(ids, dtype=torch.long)
        emb_cpu = F.embedding(idx_t, self._embed_weight_cpu)
        self._write_prompt_slot(emb_cpu, vis_pref + valid_prompt_len, stream_id, busy_rows)

    def encode_vl_hidden(
        self,
        obs_or_hidden: torch.Tensor,
        prompt_slot_ids: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        deepstack_outs: Optional[List[torch.Tensor]] = None
        if self.is_first_stage:
            assert self.vision_tower is not None
            B = obs_or_hidden.size(0)
            if prompt_slot_ids is None:
                prompt_slot_ids = self._resolve_prompt_slot_ids(B, obs_or_hidden.device)
            if seq_lens is None:
                seq_lens = self.stream_seq_lens_gpu.index_select(0, prompt_slot_ids.to(torch.int64))
            lang = self.lang_embeds.index_select(0, prompt_slot_ids.to(torch.int64))

            if self.cfg.backbone_type == "qwen3_vl":
                assert isinstance(self.vision_tower, Qwen3VLVisionTower)
                vis_merged, deepstack_outs = self.vision_tower(obs_or_hidden)
                segs: List[torch.Tensor] = [self.user_hdr_emb.expand(B, -1, -1)]
                vstart = self.vstart_emb.expand(B, -1, -1)
                vend = self.vend_emb.expand(B, -1, -1)
                for cam_i in range(self.cfg.num_cameras):
                    segs.extend((vstart, vis_merged[:, cam_i], vend))
                segs.append(lang)
                x = torch.cat(segs, dim=1)
            else:
                assert self.mlp1 is not None
                vis = self.vision_tower(obs_or_hidden)
                img_embs = self.mlp1(vis.reshape(B, -1, self.cfg.vision_width))
                x = torch.cat([img_embs, lang], dim=1)
        else:
            x = obs_or_hidden

        for local_i, layer in enumerate(self.llm_layers):
            x = layer(x, self.rope_cos, self.rope_sin)
            g_idx = self.layer_start + local_i
            if deepstack_outs is not None and g_idx < len(deepstack_outs):
                x = x.index_add(1, self.img_token_idx, deepstack_outs[g_idx].to(x.dtype))

        if self.is_last_stage:
            assert self.vl_blocks is not None
            if self.llm_norm is not None:
                x = self.llm_norm(x)
            if self.vlln is not None:
                x = self.vlln(x)
            for blk in self.vl_blocks:
                x = blk(x, self.pos_ids, seq_lens)
        return x

    def forward(self, obs_or_hidden: torch.Tensor, ctx: SlowCaptureContext) -> torch.Tensor:
        B = obs_or_hidden.size(0)
        probe_mode = bool(ctx._probe_mode)
        slot_ids = (
            self._resolve_prompt_slot_ids(B, obs_or_hidden.device, ctx)
            if self.is_first_stage
            else None
        )
        seq_lens = ctx.seq_lens
        if seq_lens is None and not probe_mode and self.is_first_stage:
            assert slot_ids is not None
            seq_lens = self.stream_seq_lens_gpu.index_select(0, slot_ids)
            ctx.seq_lens = seq_lens
        x = self.encode_vl_hidden(obs_or_hidden, prompt_slot_ids=slot_ids, seq_lens=seq_lens)
        if self.is_last_stage:
            ctx.write_hidden_state(x)
        return x

    def split_pipeline(self, stage_devices: Sequence[int]) -> List[nn.Module]:
        P = len(stage_devices)
        if P == 1:
            dev0 = torch.device(f"cuda:{int(stage_devices[0])}")
            for param in self.parameters():
                if param.is_floating_point() and param.dtype != torch.bfloat16:
                    param.data = param.data.to(dtype=torch.bfloat16)
            return [self.to(device=dev0)]
        if not (self.is_first_stage and self.is_last_stage):
            raise RuntimeError("split_pipeline requires a full unsplit GR00TSlowBackbone")
        L = len(self.llm_layers)
        if P > L:
            raise ValueError(f"Cannot split {L} Qwen3 layers across {P} pipeline stages")

        stages: List[nn.Module] = []
        for p in range(P):
            lo = (p * L) // P
            hi = ((p + 1) * L) // P
            dev = torch.device(f"cuda:{int(stage_devices[p])}")
            stg = GR00TSlowStage(
                self.cfg,
                layer_start=lo,
                layer_end=hi,
                is_first_stage=(p == 0),
                is_last_stage=(p == P - 1),
                device=dev,
            )
            with torch.no_grad():
                if p == 0:
                    assert stg.vision_tower is not None and self.vision_tower is not None
                    stg._copy_prompt_ring_from(self, dev)
                    stg.vision_tower.load_state_dict(self.vision_tower.state_dict())
                    if self.mlp1 is not None and stg.mlp1 is not None:
                        stg.mlp1.load_state_dict(self.mlp1.state_dict())
                    if self.cfg.backbone_type == "qwen3_vl":
                        stg.user_hdr_emb.copy_(self.user_hdr_emb.to(device=dev))
                        stg.vstart_emb.copy_(self.vstart_emb.to(device=dev))
                        stg.vend_emb.copy_(self.vend_emb.to(device=dev))
                    stg._embed_weight_cpu = self._embed_weight_cpu
                    stg._checkpoint_dir = self._checkpoint_dir
                    stg._tokenizer = self._tokenizer
                for idx_local in range(hi - lo):
                    stg.llm_layers[idx_local].load_state_dict(self.llm_layers[lo + idx_local].state_dict())
                if p == P - 1:
                    assert stg.vl_blocks is not None and self.vl_blocks is not None
                    if self.llm_norm is not None and stg.llm_norm is not None:
                        stg.llm_norm.load_state_dict(self.llm_norm.state_dict())
                    if self.vlln is not None and stg.vlln is not None:
                        stg.vlln.load_state_dict(self.vlln.state_dict())
                    stg.vl_blocks.load_state_dict(self.vl_blocks.state_dict())
            stages.append(stg)
        return stages


GR00TSlowBackbone = GR00TSlowStage


class CategoryLinear(nn.Module):
    def __init__(self, num_cats: int, in_dim: int, out_dim: int, device: torch.device) -> None:
        super().__init__()
        self.W = nn.Parameter(
            torch.randn((num_cats, in_dim, out_dim), dtype=torch.bfloat16, device=device) * 0.02,
            requires_grad=False,
        )
        self.b = nn.Parameter(
            torch.zeros((num_cats, out_dim), dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )

    def load_weights(self, loader: SafetensorLoader, prefix: str, device: torch.device) -> None:
        with torch.no_grad():
            self.W.copy_(loader.tensor(f"{prefix}.W", device=device))
            self.b.copy_(loader.tensor(f"{prefix}.b", device=device))

    def forward(self, x: torch.Tensor, cat_id: int) -> torch.Tensor:
        return torch.matmul(x, self.W[cat_id]) + self.b[cat_id]


class GR00TDiTBlock(nn.Module):
    def __init__(
        self,
        cfg: GR00TConfig,
        *,
        is_cross_attn: bool,
        use_fp8: bool,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.heads = cfg.dit_heads
        self.head_dim = cfg.dit_head_dim
        self.dim = cfg.dit_dim
        self.is_cross_attn = is_cross_attn
        kv_in_dim = cfg.llm_width if is_cross_attn else self.dim

        self.ada_linear = nn.Linear(self.dim, self.dim * 2, bias=True, device=device, dtype=torch.bfloat16)
        self.norm1 = nn.LayerNorm(self.dim, elementwise_affine=False, eps=1e-5)
        self.to_q = FP8Linear(self.dim, self.dim, bias=True, use_fp8=use_fp8, device=device)
        self.to_k = FP8Linear(kv_in_dim, self.dim, bias=True, use_fp8=use_fp8, device=device)
        self.to_v = FP8Linear(kv_in_dim, self.dim, bias=True, use_fp8=use_fp8, device=device)
        self.to_out = FP8Linear(self.dim, self.dim, bias=True, use_fp8=use_fp8, device=device)

        self.norm3 = nn.LayerNorm(self.dim, elementwise_affine=False, eps=1e-5)
        self.ff_in = FP8Linear(self.dim, self.dim * 4, bias=True, use_fp8=use_fp8, device=device)
        self.ff_out = FP8Linear(self.dim * 4, self.dim, bias=True, use_fp8=use_fp8, device=device)
        self.requires_grad_(False)

    def load_weights(self, loader: SafetensorLoader, prefix: str, device: torch.device) -> None:
        loader.load_linear(self.ada_linear, f"{prefix}.norm1.linear", device=device)
        self.to_q.set_weight(
            loader.tensor(f"{prefix}.attn1.to_q.weight", device=device),
            loader.tensor(f"{prefix}.attn1.to_q.bias", device=device),
        )
        self.to_k.set_weight(
            loader.tensor(f"{prefix}.attn1.to_k.weight", device=device),
            loader.tensor(f"{prefix}.attn1.to_k.bias", device=device),
        )
        self.to_v.set_weight(
            loader.tensor(f"{prefix}.attn1.to_v.weight", device=device),
            loader.tensor(f"{prefix}.attn1.to_v.bias", device=device),
        )
        self.to_out.set_weight(
            loader.tensor(f"{prefix}.attn1.to_out.0.weight", device=device),
            loader.tensor(f"{prefix}.attn1.to_out.0.bias", device=device),
        )
        self.ff_in.set_weight(
            loader.tensor(f"{prefix}.ff.net.0.proj.weight", device=device),
            loader.tensor(f"{prefix}.ff.net.0.proj.bias", device=device),
        )
        self.ff_out.set_weight(
            loader.tensor(f"{prefix}.ff.net.2.weight", device=device),
            loader.tensor(f"{prefix}.ff.net.2.bias", device=device),
        )

    def project_cross_kv(self, vl_embs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S, _ = vl_embs.shape
        k = self.to_k(vl_embs).view(B, S, self.heads, self.head_dim).transpose(1, 2)
        v = self.to_v(vl_embs).view(B, S, self.heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        temb: torch.Tensor,
        cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cross_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        scale, shift = self.ada_linear(F.silu(temb)).chunk(2, dim=-1)
        h = (self.norm1(x.float()) * (1.0 + scale.float().unsqueeze(1)) + shift.float().unsqueeze(1)).to(
            torch.bfloat16
        )
        q = self.to_q(h).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        if self.is_cross_attn:
            assert cross_kv is not None
            k, v = cross_kv
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=cross_mask).transpose(1, 2).reshape(B, T, D)
        else:
            k = self.to_k(h).view(B, T, self.heads, self.head_dim).transpose(1, 2)
            v = self.to_v(h).view(B, T, self.heads, self.head_dim).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D)
        x = x + self.to_out(attn)
        h2 = self.norm3(x.float()).to(torch.bfloat16)
        x = x + self.ff_out(F.gelu(self.ff_in(h2), approximate="tanh"))
        return x


class GR00TFastHead(FastHead):
    """System-1 Cross-Attention DiT / AlternateVL-DiT Action Head for NVIDIA GR00T-N1.5 & N1.7."""

    def __init__(
        self,
        cfg: GR00TConfig,
        *,
        device: Union[str, torch.device] = "cuda:0",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.cfg = cfg
        self.action_dim = cfg.action_dim
        self.chunk_size = cfg.chunk_size
        self.obs_shape = (cfg.state_dim,)
        n_fut = cfg.num_future_tokens if cfg.use_future_tokens else 0
        self.max_q_len = max(64, 1 + n_fut + cfg.chunk_size)
        self.max_q_heads = cfg.dit_heads
        self.embodiment_id = cfg.embodiment_id
        self.rtc_conditioning_supported = bool(cfg.rtc_conditioning_supported)

        validate_fast_precision(cfg.fast_precision)
        use_fp8 = cfg.fast_precision == "fp8"
        dim = cfg.dit_dim  # 1536
        hid = cfg.dit_output_dim  # 1024

        self.state_fc1 = CategoryLinear(cfg.num_embodiments, cfg.state_dim, hid, dev)
        self.state_fc2 = CategoryLinear(cfg.num_embodiments, hid, dim, dev)

        self.act_W1 = CategoryLinear(cfg.num_embodiments, cfg.action_dim, dim, dev)
        self.act_W2 = CategoryLinear(cfg.num_embodiments, dim * 2, dim, dev)
        self.act_W3 = CategoryLinear(cfg.num_embodiments, dim, dim, dev)

        self.dec_fc1 = CategoryLinear(cfg.num_embodiments, hid, hid, dev)
        self.dec_fc2 = CategoryLinear(cfg.num_embodiments, hid, cfg.action_dim, dev)

        self.future_tokens: Optional[nn.Embedding] = (
            nn.Embedding(cfg.num_future_tokens, dim, device=dev, dtype=torch.bfloat16)
            if cfg.use_future_tokens and cfg.num_future_tokens > 0
            else None
        )
        self.position_embedding: Optional[nn.Embedding] = (
            nn.Embedding(cfg.max_pos_embeds, dim, device=dev, dtype=torch.bfloat16)
            if cfg.add_pos_embed
            else None
        )

        self.time_fc1 = nn.Linear(256, dim, bias=True, device=dev, dtype=torch.bfloat16)
        self.time_fc2 = nn.Linear(dim, dim, bias=True, device=dev, dtype=torch.bfloat16)

        self.blocks = nn.ModuleList(
            [
                GR00TDiTBlock(cfg, is_cross_attn=(idx % 2 == 0), use_fp8=use_fp8, device=dev)
                for idx in range(cfg.dit_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(dim, dim * 2, bias=True, device=dev, dtype=torch.bfloat16)
        self.proj_out_2 = nn.Linear(dim, hid, bias=True, device=dev, dtype=torch.bfloat16)

        act_half = dim // 2
        act_exp = -torch.arange(act_half, dtype=torch.float32, device=dev) * (math.log(10000.0) / act_half)
        self.register_buffer("act_pos_freqs", torch.exp(act_exp))

        t_exp = -math.log(10000.0) * torch.arange(128, dtype=torch.float32, device=dev) / 127.0
        self.register_buffer("dit_time_freqs", torch.exp(t_exp))
        self.register_buffer("action_pos_ids", torch.arange(cfg.chunk_size, dtype=torch.long, device=dev))

        img_idx = cfg.image_token_indices()
        is_img = torch.zeros(cfg.prefix_seq_len, dtype=torch.bool, device=dev)
        if img_idx:
            is_img[torch.tensor(img_idx, dtype=torch.long, device=dev)] = True
        self.register_buffer("img_token_idx", torch.tensor(img_idx, dtype=torch.long, device=dev))
        self.register_buffer("non_img_mask_1d", ~is_img)

        gen = torch.Generator().manual_seed(202615)
        init_eps = torch.randn((1, cfg.chunk_size, cfg.action_dim), generator=gen, dtype=torch.bfloat16)
        self.register_buffer("base_noise", init_eps.to(device=dev))
        self.requires_grad_(False)

    def load_weights(self, loader: SafetensorLoader, device: Union[str, torch.device]) -> None:
        dev = torch.device(device)
        self.state_fc1.load_weights(loader, "action_head.state_encoder.layer1", dev)
        self.state_fc2.load_weights(loader, "action_head.state_encoder.layer2", dev)
        self.act_W1.load_weights(loader, "action_head.action_encoder.W1", dev)
        self.act_W2.load_weights(loader, "action_head.action_encoder.W2", dev)
        self.act_W3.load_weights(loader, "action_head.action_encoder.W3", dev)
        self.dec_fc1.load_weights(loader, "action_head.action_decoder.layer1", dev)
        self.dec_fc2.load_weights(loader, "action_head.action_decoder.layer2", dev)

        with torch.no_grad():
            if self.future_tokens is not None:
                self.future_tokens.weight.copy_(loader.tensor("action_head.future_tokens.weight", device=dev))
            if self.position_embedding is not None:
                self.position_embedding.weight.copy_(
                    loader.tensor("action_head.position_embedding.weight", device=dev)
                )
        loader.load_linear(
            self.time_fc1, "action_head.model.timestep_encoder.timestep_embedder.linear_1", device=dev
        )
        loader.load_linear(
            self.time_fc2, "action_head.model.timestep_encoder.timestep_embedder.linear_2", device=dev
        )
        for idx, blk in enumerate(self.blocks):
            blk.load_weights(loader, f"action_head.model.transformer_blocks.{idx}", dev)
        loader.load_linear(self.proj_out_1, "action_head.model.proj_out_1", device=dev)
        loader.load_linear(self.proj_out_2, "action_head.model.proj_out_2", device=dev)

    def validate_channel(self, channel: TemporalChannel) -> None:
        if channel.mode != "hidden":
            raise ValueError(f"GR00TFastHead requires TemporalChannel(mode='hidden'), got '{channel.mode}'")
        if channel.feature_dim != self.cfg.llm_width:
            raise ValueError(
                f"GR00TFastHead expects hidden_dim={self.cfg.llm_width}, got {channel.feature_dim}"
            )
        if self.cfg.use_alternate_vl_dit and channel.max_seq_len != self.cfg.prefix_seq_len:
            raise ValueError(
                f"AlternateVL-DiT GR00TFastHead expects channel seq_len={self.cfg.prefix_seq_len}, "
                f"got {channel.max_seq_len}"
            )

    def calibrate_fp8(
        self,
        channel: TemporalChannel,
        device: torch.device,
        sample_hidden: Optional[torch.Tensor] = None,
        sample_seq_len: Optional[int] = None,
    ) -> None:
        if self.cfg.fast_precision != "fp8":
            return
        B = 4
        eff_seq = (
            max(1, min(int(sample_seq_len), channel.max_seq_len))
            if sample_seq_len is not None
            else channel.max_seq_len
        )
        dummy_obs = torch.randn((B, self.cfg.state_dim), dtype=torch.bfloat16, device=device) * 0.2
        if sample_hidden is not None:
            reps = (B + sample_hidden.size(0) - 1) // sample_hidden.size(0)
            dummy_vl = sample_hidden.repeat(reps, 1, 1)[:B].to(device=device, dtype=torch.bfloat16).contiguous()
        else:
            dummy_vl = (
                torch.randn((B, channel.max_seq_len, channel.feature_dim), dtype=torch.bfloat16, device=device) * 0.5
            )
        seq_t = torch.full((B,), eff_seq, dtype=torch.int32, device=device)
        S = dummy_vl.size(1)
        if eff_seq < S:
            valid = torch.arange(S, device=device).view(1, S, 1) < seq_t.view(B, 1, 1)
            dummy_vl = torch.where(valid, dummy_vl, torch.zeros_like(dummy_vl))
        dummy_noise = self.base_noise.expand(B, -1, -1)
        p_len = min(8, self.chunk_size - 1) if self.rtc_conditioning_supported else 0
        dummy_pref = torch.zeros((B, p_len, self.action_dim), dtype=torch.bfloat16, device=device)
        calibrate_fp8_submodules(
            self,
            lambda: self.forward_with_noise(
                dummy_obs, dummy_vl, dummy_noise, frozen_prefix=dummy_pref, seq_lens=seq_t
            ),
        )

    def _encode_dit_timestep(self, t_disc: int, batch_size: int, device: torch.device) -> torch.Tensor:
        angles = float(t_disc) * self.dit_time_freqs
        proj = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1).to(torch.bfloat16)
        temb = self.time_fc2(F.silu(self.time_fc1(proj.unsqueeze(0))))
        return temb.expand(batch_size, -1)

    def _encode_actions(self, actions: torch.Tensor, t_disc: int) -> torch.Tensor:
        B, T, _ = actions.shape
        cat = self.embodiment_id
        a_emb = self.act_W1(actions, cat)
        freqs = float(t_disc) * self.act_pos_freqs
        tau = torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1).to(torch.bfloat16)
        tau_exp = tau.view(1, 1, -1).expand(B, T, -1)
        x = F.silu(self.act_W2(torch.cat([a_emb, tau_exp], dim=-1), cat))
        out = self.act_W3(x, cat)
        if self.position_embedding is not None:
            out = out + self.position_embedding(self.action_pos_ids).unsqueeze(0)
        return out

    def _attends_text(self, block_idx: int) -> bool:
        return (block_idx % (2 * self.cfg.attend_text_every_n_blocks)) == 0

    def forward_with_noise(
        self,
        fast_obs: torch.Tensor,
        vl_embs: torch.Tensor,
        noise: torch.Tensor,
        *,
        frozen_prefix: Optional[torch.Tensor] = None,
        prefix_valid: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = fast_obs.size(0)
        cat = self.embodiment_id
        state_tok = self.state_fc2(F.relu(self.state_fc1(fast_obs.unsqueeze(1), cat)), cat)
        fut_tok = (
            self.future_tokens.weight.unsqueeze(0).expand(B, -1, -1)
            if self.future_tokens is not None
            else None
        )

        S = vl_embs.size(1)
        pos_row = torch.arange(S, device=vl_embs.device).view(1, 1, 1, S)
        cross_kvs: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
        cross_masks: List[Optional[torch.Tensor]] = []

        if self.cfg.use_alternate_vl_dit:
            min_valid = min(S, self.cfg.vision_prefix_len + 1)
            valid_mask = (
                pos_row < seq_lens.to(torch.int64).clamp(min_valid, S).view(B, 1, 1, 1)
                if seq_lens is not None
                else None
            )
            non_img_base = self.non_img_mask_1d[:S].view(1, 1, 1, S)
            text_mask = (non_img_base & valid_mask) if valid_mask is not None else non_img_base
            vl_img = vl_embs.index_select(1, self.img_token_idx)
            for idx, blk in enumerate(self.blocks):
                if not blk.is_cross_attn:
                    cross_kvs.append(None)
                    cross_masks.append(None)
                elif self._attends_text(idx):
                    cross_kvs.append(blk.project_cross_kv(vl_embs))
                    cross_masks.append(text_mask)
                else:
                    cross_kvs.append(blk.project_cross_kv(vl_img))
                    cross_masks.append(None)
        else:
            full_mask = (
                pos_row < seq_lens.to(torch.int64).clamp(1, S).view(B, 1, 1, 1)
                if seq_lens is not None
                else None
            )
            for blk in self.blocks:
                if blk.is_cross_attn:
                    cross_kvs.append(blk.project_cross_kv(vl_embs))
                    cross_masks.append(full_mask)
                else:
                    cross_kvs.append(None)
                    cross_masks.append(None)

        actions = noise.to(torch.bfloat16).clone()
        num_steps = self.cfg.num_inference_steps
        dt = 1.0 / float(num_steps)
        P_len = frozen_prefix.size(1) if frozen_prefix is not None else 0

        for step in range(num_steps):
            t_disc = int((step / float(num_steps)) * self.cfg.num_timestep_buckets)
            temb = self._encode_dit_timestep(t_disc, B, actions.device)
            act_feats = self._encode_actions(actions, t_disc)
            h = (
                torch.cat([state_tok, fut_tok, act_feats], dim=1)
                if fut_tok is not None
                else torch.cat([state_tok, act_feats], dim=1)
            )

            for idx, blk in enumerate(self.blocks):
                h = blk(h, temb, cross_kvs[idx], cross_masks[idx])

            shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=-1)
            h_norm = (
                self.norm_out(h.float()) * (1.0 + scale.float().unsqueeze(1)) + shift.float().unsqueeze(1)
            ).to(torch.bfloat16)
            out_hid = self.proj_out_2(h_norm[:, -self.chunk_size :, :])
            vel = self.dec_fc2(F.relu(self.dec_fc1(out_hid, cat)), cat)
            actions = actions + dt * vel

            if frozen_prefix is not None and P_len > 0:
                t_next = (step + 1) / float(num_steps)
                inpaint = ((1.0 - t_next) * noise[:, :P_len].float() + t_next * frozen_prefix.float()).to(
                    torch.bfloat16
                )
                if prefix_valid is not None:
                    if prefix_valid.ndim != 1 or prefix_valid.size(0) != B:
                        raise ValueError(
                            f"prefix_valid must have 1D shape [B={B}], got {tuple(prefix_valid.shape)}"
                        )
                    mask = prefix_valid.view(B, *([1] * (inpaint.ndim - 1)))
                    inpaint = torch.where(mask, inpaint, actions[:, :P_len])
                actions = torch.cat([inpaint, actions[:, P_len:]], dim=1)

        return actions

    def forward(
        self,
        fast_obs: torch.Tensor,
        state: SemanticStateView,
        frozen_prefix: torch.Tensor,
    ) -> torch.Tensor:
        if fast_obs.ndim != 2 or fast_obs.size(1) != self.cfg.state_dim:
            raise ValueError(
                f"GR00TFastHead expects fast_obs of shape (B, {self.cfg.state_dim}), got {tuple(fast_obs.shape)}"
            )
        vl_embs, _delta_sec = state.read_hidden()
        noise = self.base_noise.expand(fast_obs.size(0), -1, -1)
        return self.forward_with_noise(
            fast_obs,
            vl_embs,
            noise,
            frozen_prefix=frozen_prefix,
            prefix_valid=state.prefix_valid,
            seq_lens=state.seq_lens,
        )


@ModelRegistry.register("gr00t_n1_7", "Gr00tN1d7", "gr00t_n1d7", "gr00t_n1_5", "GR00T_N1_5", "gr00t")
def build_gr00t(
    config: Dict[str, Any],
    checkpoint_dir: Optional[Path],
    *,
    slow_devices: Sequence[Sequence[int]],
    fast_devices: Sequence[int],
    fast_precision: str = "bf16",
    prompt: Optional[Union[str, Sequence[int], torch.Tensor]] = None,
    **model_kwargs: Any,
) -> DualSystemDeployment:
    validate_fast_precision(fast_precision)
    is_n17 = is_gr00t_n17_config(config) or model_kwargs.get("backbone_type") == "qwen3_vl"
    emb_tag = model_kwargs.pop("embodiment_tag", None)
    eff_config = dict(config)
    if emb_tag is not None or checkpoint_dir is not None:
        resolved_eid, resolved_cams, _, proc_kwargs = _resolve_gr00t_embodiment_info(
            checkpoint_dir,
            str(emb_tag) if emb_tag is not None else None,
            is_n17=is_n17,
            require_tag_on_multi=("embodiment_id" not in model_kwargs),
        )
        for pk_key in (
            "formalize_language",
            "use_albumentations",
            "shortest_image_edge",
            "image_target_size",
            "strict_action_padding_mask",
        ):
            if proc_kwargs.get(pk_key) is not None:
                eff_config[pk_key] = proc_kwargs[pk_key]
        if resolved_eid is not None and "embodiment_id" not in model_kwargs:
            model_kwargs["embodiment_id"] = resolved_eid
        if resolved_cams is not None and "num_cameras" not in model_kwargs:
            model_kwargs["num_cameras"] = resolved_cams

    default_tok_repo = _QWEN3_VL_TOKENIZER_REPO if is_n17 else _QWEN3_TOKENIZER_REPO
    tok_repo = str(_cfg_val(model_kwargs, "tokenizer_repo", default_tok_repo))
    formalize = bool(_cfg_val(model_kwargs, "formalize_language", _cfg_val(eff_config, "formalize_language", is_n17)))

    if prompt is not None and "prompt_len" not in model_kwargs:
        if isinstance(prompt, str):
            tok = load_hf_tokenizer(tok_repo, checkpoint_dir=checkpoint_dir)
            text = re.sub(r"[^\w\s]", "", prompt.lower()) if formalize else prompt
            req_len = len(tok.encode(text, add_special_tokens=False).ids) + (2 if is_n17 else 0)
        elif isinstance(prompt, torch.Tensor) and prompt.is_floating_point():
            req_len = int(prompt.size(-2))
        else:
            seq = prompt.flatten().tolist() if isinstance(prompt, torch.Tensor) else list(prompt)
            req_len = len(seq) + (2 if is_n17 and _QWEN_IM_END_ID not in seq else 0)
        model_kwargs["prompt_len"] = max(GR00TConfig.prompt_len, req_len)

    cfg = GR00TConfig.from_dict(eff_config, fast_precision=fast_precision, **model_kwargs)
    P = len(slow_devices[0])
    L = cfg.llm_layers
    if P > L:
        raise ValueError(f"Cannot split {L} GR00T Qwen3 layers across {P} pipeline stages")

    eff_prompt = prompt if prompt is not None else "manipulate the object"
    slow_replicas: List[List[nn.Module]] = []
    fast_shards: List[FastHead] = []

    if checkpoint_dir is not None:
        with SafetensorLoader(checkpoint_dir) as loader:
            embed_cpu: Optional[torch.Tensor] = None
            for pipe_devs in slow_devices:
                stages: List[nn.Module] = []
                for p, dev_id in enumerate(pipe_devs):
                    lo = (p * L) // P
                    hi = ((p + 1) * L) // P
                    stg = GR00TSlowStage(
                        cfg,
                        layer_start=lo,
                        layer_end=hi,
                        is_first_stage=(p == 0),
                        is_last_stage=(p == P - 1),
                        device=f"cuda:{int(dev_id)}",
                    )
                    embed_cpu = stg.load_weights(loader, f"cuda:{int(dev_id)}", embed_weight_cpu=embed_cpu)
                    if p == 0:
                        stg.set_prompt(eff_prompt)
                    stg.eval()
                    stages.append(stg)
                slow_replicas.append(stages)

            ch_cal = slow_replicas[0][0].channel  # type: ignore[attr-defined]
            cal_seq_len = slow_replicas[0][0].get_stream_prompt_meta(0)[0]  # type: ignore[attr-defined]
            sample_hidden = (
                capture_slow_calibration_sample(
                    slow_replicas[0], ch_cal, (cfg.num_cameras, 3, cfg.image_size, cfg.image_size)
                )[1]
                if fast_precision == "fp8"
                else None
            )
            for dev_id in fast_devices:
                f_dev = torch.device(f"cuda:{int(dev_id)}")
                head = GR00TFastHead(cfg, device=f_dev)
                head.load_weights(loader, f_dev)
                head.eval()
                head.calibrate_fp8(ch_cal, f_dev, sample_hidden=sample_hidden, sample_seq_len=cal_seq_len)
                fast_shards.append(head)

            if cfg.backbone_type == "qwen3_vl":
                loader.verify_all_consumed(
                    ignore_keys=(
                        "backbone.model.lm_head.weight",
                        "backbone.model.model.language_model.norm.weight",
                    ),
                    ignore_prefixes=tuple(
                        f"backbone.model.model.language_model.layers.{i}."
                        for i in range(cfg.llm_layers, 64)
                    ),
                )
            else:
                loader.verify_all_consumed(
                    ignore_keys=("backbone.eagle_model.language_model.lm_head.weight",),
                    ignore_prefixes=(
                        "backbone.eagle_model.vision_model.vision_model.head.",
                        *(
                            f"backbone.eagle_model.language_model.model.layers.{i}."
                            for i in range(cfg.llm_layers, 64)
                        ),
                    ),
                )
    else:
        for pipe_devs in slow_devices:
            stages = []
            for p, dev_id in enumerate(pipe_devs):
                lo = (p * L) // P
                hi = ((p + 1) * L) // P
                stg = GR00TSlowStage(
                    cfg,
                    layer_start=lo,
                    layer_end=hi,
                    is_first_stage=(p == 0),
                    is_last_stage=(p == P - 1),
                    device=f"cuda:{int(dev_id)}",
                )
                if p == 0 and prompt is not None:
                    stg.set_prompt(prompt)
                stg.eval()
                stages.append(stg)
            slow_replicas.append(stages)

        ch_cal = slow_replicas[0][0].channel  # type: ignore[attr-defined]
        cal_seq_len = slow_replicas[0][0].get_stream_prompt_meta(0)[0]  # type: ignore[attr-defined]
        sample_hidden = (
            capture_slow_calibration_sample(
                slow_replicas[0], ch_cal, (cfg.num_cameras, 3, cfg.image_size, cfg.image_size)
            )[1]
            if fast_precision == "fp8"
            else None
        )
        for dev_id in fast_devices:
            f_dev = torch.device(f"cuda:{int(dev_id)}")
            head = GR00TFastHead(cfg, device=f_dev)
            head.eval()
            head.calibrate_fp8(ch_cal, f_dev, sample_hidden=sample_hidden, sample_seq_len=cal_seq_len)
            fast_shards.append(head)

    ch = slow_replicas[0][0].channel  # type: ignore[attr-defined]
    n_fut = cfg.num_future_tokens if cfg.use_future_tokens else 0
    return DualSystemDeployment(
        channel=ch,
        slow_replicas=slow_replicas,
        fast_shards=fast_shards,
        action_dim=cfg.action_dim,
        chunk_size=cfg.chunk_size,
        slow_obs_shape=(cfg.num_cameras, 3, cfg.image_size, cfg.image_size),
        fast_obs_shape=(cfg.state_dim,),
        fast_obs_is_noise=bool(fast_shards[0].fast_obs_is_noise),
        rtc_conditioning_supported=bool(fast_shards[0].rtc_conditioning_supported),
        step_dt_ms=fast_shards[0].resolve_step_dt_ms(),
        max_q_len=max(64, 1 + n_fut + cfg.chunk_size),
        max_q_heads=cfg.dit_heads,
    )
