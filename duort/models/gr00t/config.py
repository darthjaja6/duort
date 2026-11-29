from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..base import validate_fast_precision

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


def is_gr00t_n17_config(d: Dict[str, Any]) -> bool:
    mt = str(d.get("model_type", "")).lower()
    if "n1d7" in mt or "n1_7" in mt or "n1.7" in mt:
        return True
    archs = d.get("architectures")
    if isinstance(archs, list) and any("n1d7" in str(a).lower() or "n1_7" in str(a).lower() for a in archs):
        return True
    mname = str(d.get("model_name", ""))
    return "Cosmos-Reason2" in mname or "Qwen3-VL" in mname


def resolve_gr00t_processor_dir(ckpt_dir: Path) -> Path:
    if (ckpt_dir / "processor_config.json").is_file() or (ckpt_dir / "statistics.json").is_file():
        return ckpt_dir
    proc_sub = ckpt_dir / "processor"
    if proc_sub.is_dir():
        return proc_sub
    return ckpt_dir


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
    require_eid: bool = True,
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
    if canon_tag in mapping:
        eid: Optional[int] = int(mapping[canon_tag])
    elif canon_tag.lower() in map_by_low:
        eid = int(map_by_low[canon_tag.lower()])
    elif require_eid:
        valid = ", ".join(sorted(mapping))
        raise ValueError(f"Unknown GR00T embodiment_tag {embodiment_tag!r}. Available tags: {valid}")
    else:
        eid = None
    return eid, num_cams, canon_tag, proc_kwargs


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
    dit_action_horizon: Optional[int] = None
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
            cfg_horizon = int(_cfg_val(d, "action_horizon", 40))
            raw_chunk = overrides.get("chunk_size")
            chunk = int(raw_chunk if raw_chunk is not None else cfg_horizon)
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
                "dit_action_horizon": max(chunk, cfg_horizon),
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

        cfg_horizon = int(_cfg_val(d, "action_horizon", _cfg_val(ah, "action_horizon", 16)))
        raw_chunk = overrides.get("chunk_size")
        chunk = int(raw_chunk if raw_chunk is not None else cfg_horizon)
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
            "dit_action_horizon": max(chunk, cfg_horizon),
            "action_dim": int(_cfg_val(d, "action_dim", _cfg_val(ah, "action_dim", 32))),
            "state_dim": int(_cfg_val(ah, "max_state_dim", 64)),
            "num_inference_steps": int(_cfg_val(ah, "num_inference_timesteps", 4)),
            "num_timestep_buckets": int(_cfg_val(ah, "num_timestep_buckets", 1000)),
            "rtc_conditioning_supported": bool(_cfg_val(d, "rtc_conditioning_supported", False)),
        }
        kwargs.update(overrides)
        return cls(**kwargs)
