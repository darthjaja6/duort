from __future__ import annotations

import ast
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from ..base import validate_fast_precision

_QWEN3_VL_TOKENIZER_REPO = "Qwen/Qwen3-VL-4B-Instruct"
_QWEN_IM_START_ID = 151644
_QWEN_IM_END_ID = 151645
_QWEN_PAD_ID = 151643
_QWEN_VISION_START_ID = 151652
_QWEN_VISION_END_ID = 151653
_QWEN_NEWLINE_ID = 198

DEFAULT_LINGBOT_CAMERAS: Tuple[str, ...] = (
    "camera_top",
    "camera_wrist_left",
    "camera_wrist_right",
)


@dataclass(frozen=True)
class LingBotPostTrainMetadata:
    """Resolved post-training YAML and normalization metadata inside a LingBot-VLA 2.0 checkpoint."""

    data_cfg: Optional[Dict[str, Any]] = None
    robot_cfg: Optional[Dict[str, Any]] = None
    norm_stats_path: Optional[Path] = None
    cameras: Optional[Tuple[str, ...]] = None
    image_size: Optional[int] = None

    @property
    def has_any_post_train_files(self) -> bool:
        return any(x is not None for x in (self.data_cfg, self.robot_cfg, self.norm_stats_path))

    @property
    def has_complete_post_train_files(self) -> bool:
        return all(x is not None for x in (self.data_cfg, self.robot_cfg, self.norm_stats_path))

    def ensure_complete(self, ckpt_dir: Path) -> bool:
        """Validates all-or-nothing post-training metadata presence; returns True when present and complete."""
        if not self.has_any_post_train_files:
            return False
        if not self.has_complete_post_train_files:
            missing = [
                label
                for label, val in (
                    ("training data YAML", self.data_cfg),
                    ("robot config YAML", self.robot_cfg),
                    ("norm_stats.json", self.norm_stats_path),
                )
                if val is None
            ]
            raise FileNotFoundError(
                f"Checkpoint {ckpt_dir} has incomplete LingBot post-training metadata "
                f"(missing {', '.join(missing)})"
            )
        return True


def has_lingbot_visual_input_features(d: Dict[str, Any]) -> bool:
    """Returns True when ``config.json`` explicitly declares visual ``input_features``."""
    in_feats = d.get("input_features", {})
    if not isinstance(in_feats, dict):
        return False
    return any(
        isinstance(v, dict) and v.get("type") == "VISUAL" and "empty_camera" not in str(k)
        for k, v in in_feats.items()
    )


def parse_lingbot_yaml_kv_list(entries: Sequence[Any]) -> List[Tuple[str, Any]]:
    """Parses LingBot ``data.joints`` / ``data.norm_type`` lists of dicts or stringified dicts."""
    out: List[Tuple[str, Any]] = []
    for entry in entries:
        parsed = ast.literal_eval(entry) if isinstance(entry, str) else entry
        if not isinstance(parsed, dict) or len(parsed) != 1:
            raise ValueError(f"Expected single-key mapping in LingBot YAML config list, got {entry!r}")
        k, v = next(iter(parsed.items()))
        out.append((str(k), v))
    return out


def discover_lingbot_post_train_files(ckpt_dir: Path) -> LingBotPostTrainMetadata:
    """Discovers ``lingbotvla_cli.yaml`` / ``training/*.yaml`` and LingBot ``norm_stats.json`` if present."""
    cand_yamls: List[Path] = []
    for p in (ckpt_dir / "lingbotvla_cli.yaml", ckpt_dir / "robot_config.yaml"):
        if p.is_file():
            cand_yamls.append(p)
    train_dir = ckpt_dir / "training"
    if train_dir.is_dir():
        for p in sorted([*train_dir.glob("*.yaml"), *train_dir.glob("*.yml")]):
            if p.is_file() and p not in cand_yamls:
                cand_yamls.append(p)
    if ckpt_dir.name == "hf_ckpt":
        anc_cli = ckpt_dir.parent.parent.parent / "lingbotvla_cli.yaml"
        if anc_cli.is_file() and anc_cli not in cand_yamls:
            cand_yamls.append(anc_cli)

    data_cfg: Optional[Dict[str, Any]] = None
    robot_docs: List[Tuple[Path, Dict[str, Any]]] = []
    for yp in cand_yamls:
        doc = yaml.safe_load(yp.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            continue
        d_sub = doc.get("data")
        if data_cfg is None and isinstance(d_sub, dict) and any(
            k in d_sub for k in ("cameras", "joints", "norm_type")
        ):
            data_cfg = d_sub
        if isinstance(doc.get("states"), list) and isinstance(doc.get("actions"), list):
            robot_docs.append((yp, doc))

    robot_cfg: Optional[Dict[str, Any]] = None
    if robot_docs:
        data_name = str(data_cfg.get("data_name", "")) if data_cfg is not None else ""
        matched = [doc for yp, doc in robot_docs if data_name and yp.stem == data_name]
        robot_cfg = matched[0] if matched else robot_docs[0][1]

    norm_stats_path: Optional[Path] = None
    for np_cand in (train_dir / "norm_stats.json", ckpt_dir / "norm_stats.json"):
        if not np_cand.is_file():
            continue
        raw = json.loads(np_cand.read_text(encoding="utf-8"))
        ns = raw.get("norm_stats", raw) if isinstance(raw, dict) else {}
        if isinstance(ns, dict) and any(
            str(k).startswith(("action.", "observation.state.")) for k in ns
        ):
            norm_stats_path = np_cand
            break

    cameras: Optional[Tuple[str, ...]] = None
    image_size: Optional[int] = None
    if data_cfg is not None:
        cams_raw = data_cfg.get("cameras")
        if isinstance(cams_raw, (list, tuple)) and cams_raw:
            cameras = tuple(str(c) for c in cams_raw)
        img_sz_raw = data_cfg.get("img_size", data_cfg.get("image_size"))
        if img_sz_raw is not None:
            image_size = int(img_sz_raw)

    return LingBotPostTrainMetadata(
        data_cfg=data_cfg,
        robot_cfg=robot_cfg,
        norm_stats_path=norm_stats_path,
        cameras=cameras,
        image_size=image_size,
    )


def resolve_lingbot_tokenizer_repo(d: Dict[str, Any], **overrides: Any) -> str:
    """Resolves the Qwen3-VL tokenizer repo ID or local path consistently across config, processor, and builder."""
    explicit = overrides.get("tokenizer_repo") or d.get("tokenizer_repo")
    if explicit and str(explicit).strip():
        val = str(explicit).strip()
        cand = Path(val).expanduser()
        if cand.exists():
            return str(cand)
        return val.rstrip("/") or val
    raw_path = d.get("tokenizer_path")
    if raw_path and str(raw_path).strip():
        cand = Path(str(raw_path).strip()).expanduser()
        if cand.exists():
            return str(cand)
    return _QWEN3_VL_TOKENIZER_REPO


def encode_lingbot_prompt_ids(
    tok: Any,
    prompt: str,
    *,
    use_qwen3_chat_template: bool = True,
) -> List[int]:
    """Formats and tokenizes a task instruction per ``LingbotVlaV2Policy`` / ``prepare_language``."""
    if use_qwen3_chat_template:
        body_ids = [int(v) for v in tok.encode(f"user\n{prompt}", add_special_tokens=False).ids]
        return [_QWEN_IM_START_ID, *body_ids, _QWEN_IM_END_ID, _QWEN_NEWLINE_ID]
    text = prompt if prompt.startswith("<bos>") else f"<bos>{prompt}"
    if not text.endswith("\n"):
        text = f"{text}\n"
    return [int(v) for v in tok.encode(text, add_special_tokens=False).ids]


@dataclass
class LingBotConfig:
    """Configuration for Robbyant LingBot-VLA 2.0 (``robbyant/lingbot-vla-v2-6b``, 6B Sparse-MoE VLA)."""

    # Vision encoder (Qwen3-VL-4B ViT, 24 layers, 2x2 merge + 3 DeepStack taps)
    num_cameras: int = 3
    image_size: int = 256
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    vision_width: int = 1024
    vision_mlp_dim: int = 4096
    vision_layers: int = 24
    vision_heads: int = 16
    num_vision_pos_embeds: int = 2304
    deepstack_visual_indexes: Tuple[int, ...] = (5, 11, 17)
    use_vision_boundaries: bool = True

    # System-2 Slow VLM (Qwen3-VL-4B language model, 36 layers)
    vlm_width: int = 2560
    vlm_mlp_dim: int = 9728
    num_layers: int = 36
    num_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    vocab_size: int = 151936
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    mrope_section: Tuple[int, int, int] = (24, 20, 20)
    vlm_causal: bool = True
    use_qwen3_chat_template: bool = True
    prompt_len: int = 72

    # Static perceptual task query tokens (depth + DINOv3 current/future alignment queries)
    use_depth_align: bool = True
    num_task_tokens: int = 8
    use_future_depth: bool = True
    use_future_video: bool = True
    use_current_shared_task_proj: bool = True
    use_shared_future_task_proj: bool = True
    share_future_depth_query: bool = True

    # System-1 Fast Action Expert (Qwen2 36-layer 32-expert top-4 Sparse-MoE + shared expert)
    expert_width: int = 768
    expert_mlp_dim: int = 2752
    action_heads: int = 32
    action_kv_heads: int = 8
    action_head_dim: int = 128
    use_moe: bool = True
    num_experts: int = 32
    top_k: int = 4
    moe_intermediate_size: int = 512
    shared_intermediate_size: int = 704
    router_activation: str = "sigmoid"
    routed_scaling_factor: float = 4.0
    use_shared_expert_gate: bool = False
    adanorm_time: bool = True
    final_norm_adanorm: bool = False

    # Flow-matching & embodiment parameters
    chunk_size: int = 50
    action_dim: int = 55
    max_action_dim: int = 55
    state_dim: int = 55
    max_state_dim: int = 55
    num_inference_steps: int = 10
    min_period: float = 0.004
    max_period: float = 4.0
    fast_precision: str = "bf16"
    rtc_conditioning_supported: bool = False
    tokenizer_repo: str = _QWEN3_VL_TOKENIZER_REPO

    def __post_init__(self) -> None:
        validate_fast_precision(self.fast_precision)
        if self.prompt_len < 1:
            raise ValueError(f"LingBotConfig.prompt_len must be >= 1, got {self.prompt_len}")
        if self.num_heads // self.num_kv_heads < 1 or self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be a multiple of num_kv_heads ({self.num_kv_heads})"
            )
        if self.action_kv_heads != self.num_kv_heads or self.action_head_dim != self.head_dim:
            raise ValueError(
                f"LingBot joint KV attention requires matching KV head geometry: "
                f"got VLM ({self.num_kv_heads}, {self.head_dim}) vs Expert "
                f"({self.action_kv_heads}, {self.action_head_dim})"
            )
        if self.use_moe and (self.top_k < 1 or self.top_k > self.num_experts):
            raise ValueError(f"top_k ({self.top_k}) must be in [1, num_experts ({self.num_experts})]")

    @property
    def llm_grid_side(self) -> int:
        return (self.image_size // self.patch_size) // self.spatial_merge_size

    @property
    def tokens_per_camera(self) -> int:
        return self.llm_grid_side * self.llm_grid_side

    @property
    def camera_span_len(self) -> int:
        return self.tokens_per_camera + (2 if self.use_vision_boundaries else 0)

    @property
    def vision_prefix_len(self) -> int:
        return self.num_cameras * self.camera_span_len

    @property
    def total_task_query_tokens(self) -> int:
        if not self.use_depth_align:
            return 0
        count = self.num_task_tokens  # current_depth
        if self.use_future_video and not self.share_future_depth_query:
            count += self.num_task_tokens
        if self.use_future_depth:
            count += self.num_task_tokens
        return count

    @property
    def text_slot_capacity(self) -> int:
        return self.prompt_len + self.total_task_query_tokens

    @property
    def prefix_seq_len(self) -> int:
        return self.vision_prefix_len + self.text_slot_capacity

    @property
    def mrope_delta(self) -> int:
        """Difference ``(max_mrope_pos + 1) - valid_seq_len`` across all cameras' 2D spatial grids."""
        if not self.use_vision_boundaries:
            return 0
        return self.num_cameras * (self.llm_grid_side - self.tokens_per_camera)

    def image_token_indices(self) -> List[int]:
        """Flat sequence indices of visual patch tokens (excluding ``<|vision_start|>`` / ``<|vision_end|>``)."""
        indices: List[int] = []
        offset = 1 if self.use_vision_boundaries else 0
        for cam_i in range(self.num_cameras):
            base = cam_i * self.camera_span_len + offset
            indices.extend(range(base, base + self.tokens_per_camera))
        return indices

    @classmethod
    def from_dict(cls, d: Dict[str, Any], **overrides: Any) -> "LingBotConfig":
        in_feats = d.get("input_features", {})
        vis_keys = [
            k
            for k, v in in_feats.items()
            if isinstance(v, dict) and v.get("type") == "VISUAL" and "empty_camera" not in str(k)
        ]
        cams_cfg = d.get("cameras")
        if vis_keys:
            num_cams = len(vis_keys)
        elif isinstance(cams_cfg, (list, tuple)) and cams_cfg:
            num_cams = len(cams_cfg)
        else:
            num_cams = int(d.get("num_cameras", 3))

        img_size = int(d.get("image_size", d.get("img_size", 256)))
        max_act = int(d.get("max_action_dim", 55))
        out_feats = d.get("output_features", {})
        act_feat = out_feats.get("action", {}) if isinstance(out_feats, dict) else {}
        act_dim = (
            int(act_feat["shape"][0])
            if isinstance(act_feat, dict) and "shape" in act_feat
            else int(d.get("action_dim", max_act))
        )

        max_st = int(d.get("max_state_dim", 55))
        st_feat = in_feats.get("observation.state", {}) if isinstance(in_feats, dict) else {}
        st_dim = (
            int(st_feat["shape"][0])
            if isinstance(st_feat, dict) and "shape" in st_feat
            else int(d.get("state_dim", max_st))
        )

        has_align_key = "align_params" in d
        align = d.get("align_params")
        align_d = align if isinstance(align, dict) else {}
        depth_d = align_d.get("depth") if isinstance(align_d.get("depth"), dict) else {}
        video_d = align_d.get("video") if isinstance(align_d.get("video"), dict) else {}

        if "use_depth_align" in d:
            use_depth_align = bool(d["use_depth_align"])
        elif has_align_key:
            use_depth_align = bool(align)
        else:
            use_depth_align = True

        num_task = int(d.get("num_task_tokens", depth_d.get("num_task_tokens", align_d.get("num_task_tokens", 8))))
        use_future_depth = bool(
            d.get("use_future_depth", depth_d.get("use_future_depth", align_d.get("use_future_depth", True)))
        )
        use_future_video = bool(
            d.get("use_future_video", video_d.get("use_future_video", align_d.get("use_future_video", True)))
        )
        use_current_shared_task_proj = bool(
            d.get(
                "use_current_shared_task_proj",
                video_d.get("use_current_shared_task_proj", align_d.get("use_current_shared_task_proj", True)),
            )
        )
        use_shared_future_task_proj = bool(
            d.get(
                "use_shared_future_task_proj",
                video_d.get("use_shared_future_task_proj", align_d.get("use_shared_future_task_proj", True)),
            )
        )
        share_future_depth_query = bool(
            d.get(
                "share_future_depth_query",
                video_d.get("share_future_depth_query", align_d.get("share_future_depth_query", True)),
            )
        )

        kwargs: Dict[str, Any] = {
            "num_cameras": num_cams,
            "image_size": img_size,
            "vlm_width": int(d.get("hidden_size", d.get("vlm_width", 2560))),
            "vlm_mlp_dim": int(d.get("intermediate_size", d.get("vlm_mlp_dim", 9728))),
            "num_layers": int(d.get("num_hidden_layers", d.get("num_layers", 36))),
            "num_heads": int(d.get("num_attention_heads", d.get("num_heads", 32))),
            "num_kv_heads": int(d.get("num_key_value_heads", d.get("num_kv_heads", 8))),
            "head_dim": int(d.get("head_dim", 128)),
            "vocab_size": int(d.get("vocab_size", 151936)) or 151936,
            "rope_theta": float(d.get("rope_theta", 5_000_000.0)),
            "vlm_causal": bool(d.get("vlm_causal", True)),
            "use_qwen3_chat_template": bool(d.get("use_qwen3_chat_template", True)),
            "use_vision_boundaries": bool(d.get("qwen3vl_use_vision_boundaries", True)),
            "prompt_len": int(d.get("tokenizer_max_length", d.get("prompt_len", 72))),
            "use_depth_align": use_depth_align,
            "num_task_tokens": num_task,
            "use_future_depth": use_future_depth,
            "use_future_video": use_future_video,
            "use_current_shared_task_proj": use_current_shared_task_proj,
            "use_shared_future_task_proj": use_shared_future_task_proj,
            "share_future_depth_query": share_future_depth_query,
            "expert_width": int(d.get("expert_hidden_size", d.get("expert_width", 768))),
            "expert_mlp_dim": int(d.get("expert_intermediate_size", d.get("expert_mlp_dim", 2752))),
            "action_heads": int(d.get("action_num_attention_heads", d.get("action_heads", 32))),
            "action_kv_heads": int(d.get("action_num_key_value_heads", d.get("action_kv_heads", 8))),
            "action_head_dim": int(d.get("action_head_dim", 128)),
            "use_moe": bool(d.get("use_moe", True)),
            "num_experts": int(d.get("token_num_experts", d.get("num_experts", 32))),
            "top_k": int(d.get("token_top_k", d.get("top_k", 4))),
            "moe_intermediate_size": int(d.get("token_moe_intermediate_size", d.get("moe_intermediate_size", 512))),
            "shared_intermediate_size": int(
                d.get("token_shared_intermediate_size", d.get("shared_intermediate_size", 704))
            ),
            "router_activation": str(d.get("router_activation", "sigmoid")),
            "routed_scaling_factor": float(d.get("routed_scaling_factor", 4.0)),
            "use_shared_expert_gate": bool(d.get("use_shared_expert_gate", False)),
            "adanorm_time": bool(d.get("adanorm_time", True)),
            "final_norm_adanorm": bool(d.get("final_norm_adanorm", False)),
            "chunk_size": int(d.get("chunk_size", 50)),
            "action_dim": act_dim,
            "max_action_dim": max_act,
            "state_dim": st_dim,
            "max_state_dim": max_st,
            "num_inference_steps": int(d.get("num_steps", d.get("num_inference_steps", 10))),
            "rtc_conditioning_supported": bool(d.get("rtc_conditioning_supported", False)),
            "tokenizer_repo": resolve_lingbot_tokenizer_repo(d),
        }
        kwargs.update(overrides)
        if "tokenizer_repo" in overrides:
            kwargs["tokenizer_repo"] = resolve_lingbot_tokenizer_repo(d, tokenizer_repo=overrides["tokenizer_repo"])
        return cls(**kwargs)
