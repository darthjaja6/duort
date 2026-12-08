from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from ..base import validate_fast_precision

_XVLA_DEFAULT_TOKENIZER_REPO = "2toINF/X-VLA-Pt"
_IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)

_XVLA_DOMAIN_IDS: Dict[str, int] = {
    "bridge": 0,
    "widowx": 0,
    "simpler_env_widowx": 0,
    "simpler_widowx": 0,
    "agiworld": 0,
    "agiworld-challenge": 0,
    "lift2": 0,
    "x2robot": 0,
    "rt1": 1,
    "google-robot": 1,
    "google_robot": 1,
    "simpler_env_google": 1,
    "simpler_google": 1,
    "calvin": 2,
    "libero": 3,
    "libero_sim": 3,
    "libero_panda": 3,
    "widowx-air": 4,
    "widowx_air": 4,
    "air-agilex-hq": 5,
    "air_agilex_hq": 5,
    "softfold": 5,
    "folding": 5,
    "robotwin2": 6,
    "robotwin2_abs_ee": 6,
    "robotwin2_clean": 6,
    "robotwin": 6,
    "robocasa-human": 7,
    "robocasa_human": 7,
    "robocasa": 7,
    "vlabench": 8,
    "agibot-challenge": 9,
    "agibot_challenge": 9,
    "air-agilex": 10,
    "air_agilex": 10,
    "robomind-franka": 11,
    "robomind_franka": 11,
    "robomind-ur": 12,
    "robomind_ur": 12,
    "droid-left": 13,
    "droid_left": 13,
    "droid-right": 14,
    "droid_right": 14,
    "agibot": 15,
    "robomind-agilex": 16,
    "robomind_agilex": 16,
    "robomind-franka-dual": 17,
    "robomind_franka_dual": 17,
    "airbot": 18,
}

_VALID_ACTION_MODES = ("ee6d", "joint", "agibot_ee6d", "franka_joint7", "so101_bimanual", "auto")


def _cfg_val(d: Mapping[str, Any], key: str, default: Any = None) -> Any:
    val = d.get(key)
    return default if val is None else val


def _compute_tokens_per_view(
    image_size: int,
    patch_size: Sequence[int],
    patch_stride: Sequence[int],
    patch_padding: Sequence[int],
    image_feature_source: Sequence[str],
) -> int:
    size = int(image_size)
    for k, s, p in zip(patch_size, patch_stride, patch_padding):
        size = (size + 2 * int(p) - int(k)) // int(s) + 1
    if size < 1:
        raise ValueError(f"Invalid DaViT output spatial size {size} for image_size={image_size}")
    spatial_tokens = size * size
    total = 0
    for src in image_feature_source:
        if src == "spatial_avg_pool":
            total += 1
        elif src in ("temporal_avg_pool", "last_frame"):
            total += spatial_tokens
        else:
            raise ValueError(f"Unsupported Florence-2 image_feature_source {src!r}")
    return total


@dataclass(frozen=True)
class XVLAPreprocessorMeta:
    image_size: int
    image_mean: Tuple[float, float, float]
    image_std: Tuple[float, float, float]
    do_center_crop: bool
    crop_size: Tuple[int, int]
    resize_size: Tuple[int, int]
    resize_shortest: Optional[int]
    pad_resize: Optional[Tuple[int, int]] = None


def resolve_xvla_preprocessor_meta(
    checkpoint_dir: Optional[Path],
    *,
    config: Optional[Dict[str, Any]] = None,
    default_size: int = 224,
) -> XVLAPreprocessorMeta:
    mean = _IMAGENET_MEAN
    std = _IMAGENET_STD
    do_center_crop = False
    img_size = int(default_size)
    crop_h, crop_w = img_size, img_size
    resize_h, resize_w = img_size, img_size
    resize_shortest: Optional[int] = None
    pad_resize: Optional[Tuple[int, int]] = None

    if config is not None:
        rwp = config.get("resize_imgs_with_padding")
        if isinstance(rwp, (list, tuple)) and len(rwp) == 2:
            ph, pw = int(rwp[0]), int(rwp[1])
            if ph != pw or ph < 1:
                raise ValueError(f"X-VLA resize_imgs_with_padding requires square positive dimensions, got {rwp!r}")
            img_size = ph
            crop_h, crop_w = ph, pw
            resize_h, resize_w = ph, pw
            pad_resize = (ph, pw)

    if checkpoint_dir is not None:
        pre_file = checkpoint_dir / "preprocessor_config.json"
        if pre_file.is_file():
            pre = json.loads(pre_file.read_text(encoding="utf-8"))
            if isinstance(pre, dict):
                if isinstance(pre.get("image_mean"), (list, tuple)) and len(pre["image_mean"]) == 3:
                    mean = (float(pre["image_mean"][0]), float(pre["image_mean"][1]), float(pre["image_mean"][2]))
                if isinstance(pre.get("image_std"), (list, tuple)) and len(pre["image_std"]) == 3:
                    std = (float(pre["image_std"][0]), float(pre["image_std"][1]), float(pre["image_std"][2]))
                do_center_crop = bool(pre.get("do_center_crop", False))
                sz = pre.get("size")
                if isinstance(sz, dict):
                    if "height" in sz and "width" in sz:
                        resize_h, resize_w = int(sz["height"]), int(sz["width"])
                        img_size = resize_h
                    elif "height" in sz:
                        img_size = int(sz["height"])
                        resize_h, resize_w = img_size, img_size
                    elif "shortest_edge" in sz:
                        resize_shortest = int(sz["shortest_edge"])
                        img_size = resize_shortest
                elif isinstance(sz, int):
                    img_size = int(sz)
                    resize_h, resize_w = img_size, img_size

                if isinstance(pre.get("crop_size"), dict):
                    cs = pre["crop_size"]
                    crop_h = int(cs.get("height", img_size))
                    crop_w = int(cs.get("width", crop_h))
                    if do_center_crop:
                        img_size = crop_h

    return XVLAPreprocessorMeta(
        image_size=img_size,
        image_mean=mean,
        image_std=std,
        do_center_crop=do_center_crop,
        crop_size=(crop_h, crop_w),
        resize_size=(resize_h, resize_w),
        resize_shortest=resize_shortest,
        pad_resize=pad_resize,
    )


def inspect_xvla_preprocessor_domain_id(checkpoint_dir: Optional[Path]) -> Optional[int]:
    if checkpoint_dir is None:
        return None
    pre_p = checkpoint_dir / "policy_preprocessor.json"
    if not pre_p.is_file():
        return None
    data = json.loads(pre_p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return None
    for step in data.get("steps", []):
        if isinstance(step, dict) and step.get("registry_name") == "xvla_add_domain_id":
            step_cfg = step.get("config")
            if isinstance(step_cfg, dict) and step_cfg.get("domain_id") is not None:
                return int(step_cfg["domain_id"])
    return None


def _inspect_processor_prompt_len(checkpoint_dir: Optional[Path]) -> Optional[int]:
    if checkpoint_dir is None:
        return None
    proc_p = checkpoint_dir / "processor_config.json"
    if proc_p.is_file():
        data = json.loads(proc_p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("language_max_length") is not None:
            return int(data["language_max_length"])
    pre_p = checkpoint_dir / "policy_preprocessor.json"
    if pre_p.is_file():
        data = json.loads(pre_p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for step in data.get("steps", []):
                if isinstance(step, dict) and step.get("registry_name") == "tokenizer_processor":
                    step_cfg = step.get("config")
                    if isinstance(step_cfg, dict) and step_cfg.get("max_length") is not None:
                        return int(step_cfg["max_length"])
    return None


def resolve_xvla_domain_id(
    embodiment_tag: Optional[str] = None,
    *,
    checkpoint_dir: Optional[Path] = None,
    config: Optional[Dict[str, Any]] = None,
    num_domains: int = 30,
) -> int:
    """Resolves an X-VLA ``domain_id`` from an explicit tag/integer or checkpoint metadata."""
    if embodiment_tag is not None:
        raw = str(embodiment_tag).strip()
        low = raw.lower()
        if low.startswith("domain_"):
            low = low[len("domain_") :]
        if low.lstrip("+-").isdigit():
            did = int(low)
        elif low in _XVLA_DOMAIN_IDS:
            did = _XVLA_DOMAIN_IDS[low]
        else:
            valid = ", ".join(sorted(_XVLA_DOMAIN_IDS))
            raise ValueError(
                f"Unknown X-VLA embodiment_tag / domain {embodiment_tag!r}. "
                f"Pass an integer [0, {num_domains}) or one of: {valid}"
            )
        if not (0 <= did < num_domains):
            raise ValueError(f"X-VLA domain_id {did} out of range [0, {num_domains})")
        return did

    if config is not None and config.get("domain_id") is not None:
        did = int(config["domain_id"])
        if not (0 <= did < num_domains):
            raise ValueError(f"X-VLA domain_id {did} out of range [0, {num_domains})")
        return did

    pre_did = inspect_xvla_preprocessor_domain_id(checkpoint_dir)
    if pre_did is not None:
        if not (0 <= pre_did < num_domains):
            raise ValueError(f"X-VLA domain_id {pre_did} out of range [0, {num_domains})")
        return pre_did

    for hint in _extract_xvla_checkpoint_name_hints(checkpoint_dir):
        matched = _match_xvla_domain_hint(hint, num_domains)
        if matched is not None:
            return matched
    if config is not None and isinstance(config.get("_name_or_path"), str):
        matched = _match_xvla_domain_hint(config["_name_or_path"], num_domains)
        if matched is not None:
            return matched
    return 0
_DOMAIN_NAME_HINTS: Tuple[Tuple[str, int], ...] = (
    ("libero", 3),
    ("calvin", 2),
    ("vlabench", 8),
    ("robotwin", 6),
    ("softfold", 5),
    ("folding", 5),
    ("google-robot", 1),
    ("google_robot", 1),
    ("widowx-air", 4),
    ("widowx_air", 4),
    ("agiworld", 0),
    ("widowx", 0),
)
_REVISION_DIR_RE = re.compile(r"^(?:main|ema|latest|best|checkpoint[-_]\d+|[0-9a-f]{7,64})$", re.IGNORECASE)


def _extract_xvla_checkpoint_name_hints(checkpoint_dir: Optional[Path]) -> Tuple[str, ...]:
    if checkpoint_dir is None:
        return ()
    parts = checkpoint_dir.parts
    models_segments = [p[len("models--") :].lower() for p in parts if p.lower().startswith("models--")]
    if models_segments:
        return (models_segments[-1],)
    leaf = checkpoint_dir.name
    parent = checkpoint_dir.parent.name
    if parent.lower() == "snapshots" and checkpoint_dir.parent.parent.name:
        return (checkpoint_dir.parent.parent.name.lower(),)
    if _REVISION_DIR_RE.match(leaf) and parent:
        return (parent.lower(), leaf.lower())
    if "--" in parent:
        return (leaf.lower(), parent.lower())
    return (leaf.lower(),)


def _match_xvla_domain_hint(text: str, num_domains: int) -> Optional[int]:
    low = text.lower()
    for token, did in _DOMAIN_NAME_HINTS:
        if token in low and did < num_domains:
            return did
    return None


def has_explicit_xvla_domain(
    config: Optional[Mapping[str, Any]],
    checkpoint_dir: Optional[Path],
    *,
    embodiment_id: Optional[int] = None,
    embodiment_tag: Optional[str] = None,
    num_domains: int = 30,
) -> bool:
    if embodiment_id is not None or embodiment_tag is not None:
        return True
    if config is not None and config.get("domain_id") is not None:
        return True
    if inspect_xvla_preprocessor_domain_id(checkpoint_dir) is not None:
        return True
    for hint in _extract_xvla_checkpoint_name_hints(checkpoint_dir):
        if _match_xvla_domain_hint(hint, num_domains) is not None:
            return True
    if config is not None and isinstance(config.get("_name_or_path"), str):
        if _match_xvla_domain_hint(config["_name_or_path"], num_domains) is not None:
            return True
    return False


@dataclass
class XVLAConfig:
    """Configuration for 2toINF and LeRobot X-VLA (Florence-2 encoder + SoftPromptedTransformer)."""

    num_views: int = 3
    image_size: int = 224
    image_mean: Tuple[float, float, float] = _IMAGENET_MEAN
    image_std: Tuple[float, float, float] = _IMAGENET_STD
    davit_depths: Tuple[int, ...] = (1, 1, 9, 1)
    davit_embed_dims: Tuple[int, ...] = (256, 512, 1024, 2048)
    davit_num_heads: Tuple[int, ...] = (8, 16, 32, 64)
    davit_num_groups: Tuple[int, ...] = (8, 16, 32, 64)
    davit_patch_size: Tuple[int, ...] = (7, 3, 3, 3)
    davit_patch_stride: Tuple[int, ...] = (4, 2, 2, 2)
    davit_patch_padding: Tuple[int, ...] = (3, 1, 1, 1)
    davit_patch_prenorm: Tuple[bool, ...] = (False, True, True, True)
    davit_window_size: int = 12
    image_pos_embed_max: int = 50
    visual_temporal_embed_max: int = 100
    image_feature_source: Tuple[str, ...] = ("spatial_avg_pool", "temporal_avg_pool")
    projection_dim: int = 1024

    vocab_size: int = 51289
    d_model: int = 1024
    encoder_layers: int = 12
    encoder_attention_heads: int = 16
    encoder_ffn_dim: int = 4096
    max_position_embeddings: int = 4096
    scale_embedding: bool = False
    bos_token_id: int = 0
    pad_token_id: int = 1
    eos_token_id: int = 2
    prompt_len: int = 50

    hidden_size: int = 1024
    depth: int = 24
    num_heads: int = 16
    mlp_ratio: float = 4.0
    num_domains: int = 30
    len_soft_prompts: int = 32
    dim_time: int = 32
    max_len_seq: int = 512
    use_hetero_proj: bool = False

    action_mode: str = "ee6d"
    chunk_size: int = 30
    model_chunk_size: Optional[int] = None
    max_action_dim: int = 20
    real_action_dim: int = 20
    max_state_dim: Optional[int] = None
    use_proprio: bool = True
    domain_id: int = 0
    num_inference_steps: int = 10

    fast_precision: str = "bf16"
    rtc_conditioning_supported: bool = False
    tokenizer_repo: str = _XVLA_DEFAULT_TOKENIZER_REPO
    tokenizer_override: bool = False
    hf_florence_layout: bool = False

    def __post_init__(self) -> None:
        validate_fast_precision(self.fast_precision)
        self.action_mode = self.action_mode.lower()
        if self.action_mode not in _VALID_ACTION_MODES:
            raise ValueError(
                f"Unsupported X-VLA action_mode {self.action_mode!r}; expected one of {_VALID_ACTION_MODES}"
            )
        if self.num_views < 1:
            raise ValueError(f"num_views must be >= 1, got {self.num_views}")
        if self.prompt_len < 1:
            raise ValueError(f"prompt_len must be >= 1, got {self.prompt_len}")
        if self.len_soft_prompts < 0:
            raise ValueError(f"len_soft_prompts must be >= 0, got {self.len_soft_prompts}")
        if self.num_inference_steps < 1:
            raise ValueError(f"num_inference_steps must be >= 1, got {self.num_inference_steps}")
        if self.dim_time < 1:
            raise ValueError(f"dim_time must be >= 1, got {self.dim_time}")
        if not (0 <= self.domain_id < self.num_domains):
            raise ValueError(f"domain_id {self.domain_id} out of range [0, {self.num_domains})")
        if self.max_state_dim is not None and self.max_state_dim < 0:
            raise ValueError(f"max_state_dim must be >= 0, got {self.max_state_dim}")
        if self.model_action_dim < 1:
            raise ValueError(f"model_action_dim must be >= 1, got {self.model_action_dim}")
        if not (1 <= self.action_dim <= self.model_action_dim):
            raise ValueError(
                f"action_dim ({self.action_dim}) must be in [1, {self.model_action_dim}]"
            )
        n_stages = len(self.davit_embed_dims)
        for name, seq in (
            ("davit_depths", self.davit_depths),
            ("davit_num_heads", self.davit_num_heads),
            ("davit_num_groups", self.davit_num_groups),
            ("davit_patch_size", self.davit_patch_size),
            ("davit_patch_stride", self.davit_patch_stride),
            ("davit_patch_padding", self.davit_patch_padding),
            ("davit_patch_prenorm", self.davit_patch_prenorm),
        ):
            if len(seq) != n_stages:
                raise ValueError(f"{name} length {len(seq)} does not match {n_stages} DaViT stages")
        grid = self.davit_grid_size
        if grid > self.image_pos_embed_max:
            raise ValueError(
                f"DaViT spatial grid {grid}x{grid} exceeds image_pos_embed_max={self.image_pos_embed_max}"
            )
        if self.vlm_seq_len + 2 > self.max_position_embeddings:
            raise ValueError(
                f"VLM encoder sequence length + offset ({self.vlm_seq_len + 2}) "
                f"exceeds max_position_embeddings={self.max_position_embeddings}"
            )
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}")
        if self.model_chunk_size is not None and self.model_chunk_size < 1:
            raise ValueError(f"model_chunk_size must be >= 1, got {self.model_chunk_size}")
        if self.effective_model_chunk_size + self.channel_seq_len > self.max_len_seq:
            raise ValueError(
                f"Action + VLM sequence length {self.effective_model_chunk_size + self.channel_seq_len} "
                f"exceeds max_len_seq={self.max_len_seq}"
            )

    @property
    def effective_model_chunk_size(self) -> int:
        return max(self.chunk_size, int(self.model_chunk_size or self.chunk_size))

    @property
    def davit_grid_size(self) -> int:
        size = int(self.image_size)
        for k, s, p in zip(self.davit_patch_size, self.davit_patch_stride, self.davit_patch_padding):
            size = (size + 2 * int(p) - int(k)) // int(s) + 1
        if size < 1:
            raise ValueError(f"Invalid DaViT output spatial size {size} for image_size={self.image_size}")
        return size

    @property
    def tokens_per_view(self) -> int:
        return _compute_tokens_per_view(
            self.image_size,
            self.davit_patch_size,
            self.davit_patch_stride,
            self.davit_patch_padding,
            self.image_feature_source,
        )

    @property
    def vlm_seq_len(self) -> int:
        return self.tokens_per_view + self.prompt_len

    @property
    def aux_seq_len(self) -> int:
        return (self.num_views - 1) * self.tokens_per_view

    @property
    def channel_seq_len(self) -> int:
        return self.vlm_seq_len + self.aux_seq_len

    @property
    def model_action_dim(self) -> int:
        if self.action_mode in ("ee6d", "agibot_ee6d", "franka_joint7", "so101_bimanual"):
            return 20
        if self.action_mode == "joint":
            return 14
        return int(self.max_action_dim)

    @property
    def action_dim(self) -> int:
        if self.action_mode == "franka_joint7":
            return 7
        if self.action_mode == "so101_bimanual":
            return 12
        if self.action_mode == "auto":
            return int(self.real_action_dim)
        return self.model_action_dim

    @property
    def proprio_dim(self) -> int:
        if self.max_state_dim is not None:
            return int(self.max_state_dim) if self.use_proprio else 0
        return self.model_action_dim

    @property
    def gripper_indices(self) -> Tuple[int, ...]:
        if self.action_mode == "ee6d":
            return (9, 19)
        if self.action_mode == "joint":
            return (6, 13)
        if self.action_mode == "so101_bimanual":
            return (5, 11)
        return ()

    @classmethod
    def from_dict(
        cls,
        d: Dict[str, Any],
        *,
        checkpoint_dir: Optional[Path] = None,
        embodiment_tag: Optional[str] = None,
        **overrides: Any,
    ) -> "XVLAConfig":
        overrides = dict(overrides)
        if "embodiment_id" in overrides:
            eid = overrides.pop("embodiment_id")
            if "domain_id" not in overrides and eid is not None:
                overrides["domain_id"] = int(eid)
        has_tok_override = "tokenizer_repo" in overrides

        fl_cfg = d.get("florence_config") if isinstance(d.get("florence_config"), dict) else {}
        vis_cfg = fl_cfg.get("vision_config") if isinstance(fl_cfg.get("vision_config"), dict) else {}
        txt_cfg = fl_cfg.get("text_config") if isinstance(fl_cfg.get("text_config"), dict) else {}

        pos_cfg = vis_cfg.get("image_pos_embed") if isinstance(vis_cfg.get("image_pos_embed"), dict) else {}
        tmp_cfg = (
            vis_cfg.get("visual_temporal_embedding")
            if isinstance(vis_cfg.get("visual_temporal_embedding"), dict)
            else {}
        )
        num_domains = int(_cfg_val(overrides, "num_domains", _cfg_val(d, "num_domains", 30)))
        if overrides.get("domain_id") is not None:
            domain_id = int(overrides["domain_id"])
        else:
            domain_id = resolve_xvla_domain_id(
                embodiment_tag,
                checkpoint_dir=checkpoint_dir,
                config=d,
                num_domains=num_domains,
            )

        proj_dim = int(_cfg_val(fl_cfg, "projection_dim", _cfg_val(vis_cfg, "projection_dim", 1024)))
        d_model = int(_cfg_val(txt_cfg, "d_model", proj_dim))
        if d_model != proj_dim:
            raise ValueError(f"Florence-2 text d_model ({d_model}) must match projection_dim ({proj_dim})")

        pre_meta = resolve_xvla_preprocessor_meta(
            checkpoint_dir,
            config=d,
            default_size=int(_cfg_val(d, "image_size", 224)),
        )

        in_feats = d.get("input_features")
        real_vis = (
            sum(
                1
                for k, v in in_feats.items()
                if isinstance(v, dict) and v.get("type") == "VISUAL" and "empty_camera" not in str(k)
            )
            if isinstance(in_feats, dict)
            else 0
        )
        feat_views = real_vis + int(_cfg_val(d, "empty_cameras", 0)) if real_vis > 0 else 0
        if d.get("num_views") is not None:
            num_views = int(d["num_views"])
        elif d.get("num_image_views") is not None:
            num_views = max(int(d["num_image_views"]), feat_views)
        elif feat_views > 0:
            num_views = feat_views
        else:
            num_views = 3

        out_feats = d.get("output_features")
        out_act = out_feats.get("action") if isinstance(out_feats, dict) else None
        feat_act_dim = (
            int(out_act["shape"][0])
            if isinstance(out_act, dict) and isinstance(out_act.get("shape"), (list, tuple)) and out_act["shape"]
            else None
        )
        max_act_dim = int(_cfg_val(d, "max_action_dim", 20))
        davit_patch_size = tuple(int(x) for x in _cfg_val(vis_cfg, "patch_size", (7, 3, 3, 3)))
        davit_patch_stride = tuple(int(x) for x in _cfg_val(vis_cfg, "patch_stride", (4, 2, 2, 2)))
        davit_patch_padding = tuple(int(x) for x in _cfg_val(vis_cfg, "patch_padding", (3, 1, 1, 1)))
        image_feature_source = tuple(
            str(x) for x in _cfg_val(vis_cfg, "image_feature_source", ("spatial_avg_pool", "temporal_avg_pool"))
        )
        chunk_size = int(_cfg_val(d, "num_actions", _cfg_val(d, "chunk_size", 30)))
        max_len_seq = int(_cfg_val(d, "max_len_seq", 512))

        if "num_cameras" in overrides:
            num_cams = overrides.pop("num_cameras")
            if "num_views" not in overrides and num_cams is not None:
                overrides["num_views"] = int(num_cams)

        eff_views = int(_cfg_val(overrides, "num_views", num_views))
        eff_img_size = int(_cfg_val(overrides, "image_size", pre_meta.image_size))
        eff_chunk = int(_cfg_val(overrides, "chunk_size", chunk_size))
        eff_model_chunk = int(_cfg_val(overrides, "model_chunk_size", max(eff_chunk, chunk_size)))
        eff_max_seq = int(_cfg_val(overrides, "max_len_seq", max_len_seq))
        eff_tpv = _compute_tokens_per_view(
            eff_img_size,
            _cfg_val(overrides, "davit_patch_size", davit_patch_size),
            _cfg_val(overrides, "davit_patch_stride", davit_patch_stride),
            _cfg_val(overrides, "davit_patch_padding", davit_patch_padding),
            _cfg_val(overrides, "image_feature_source", image_feature_source),
        )

        proc_prompt_len = _inspect_processor_prompt_len(checkpoint_dir)
        if d.get("language_max_length") is not None:
            prompt_len = int(d["language_max_length"])
        elif proc_prompt_len is not None:
            prompt_len = proc_prompt_len
        elif d.get("tokenizer_max_length") is not None:
            tok_max = int(d["tokenizer_max_length"])
            prompt_len = tok_max if (eff_model_chunk + eff_views * eff_tpv + tok_max <= eff_max_seq) else 50
        else:
            prompt_len = 50

        kwargs: Dict[str, Any] = {
            "num_views": num_views,
            "image_size": pre_meta.image_size,
            "image_mean": pre_meta.image_mean,
            "image_std": pre_meta.image_std,
            "davit_depths": tuple(int(x) for x in _cfg_val(vis_cfg, "depths", (1, 1, 9, 1))),
            "davit_embed_dims": tuple(
                int(x) for x in _cfg_val(vis_cfg, "dim_embed", _cfg_val(vis_cfg, "embed_dim", (256, 512, 1024, 2048)))
            ),
            "davit_num_heads": tuple(int(x) for x in _cfg_val(vis_cfg, "num_heads", (8, 16, 32, 64))),
            "davit_num_groups": tuple(int(x) for x in _cfg_val(vis_cfg, "num_groups", (8, 16, 32, 64))),
            "davit_patch_size": davit_patch_size,
            "davit_patch_stride": davit_patch_stride,
            "davit_patch_padding": davit_patch_padding,
            "davit_patch_prenorm": tuple(
                bool(x) for x in _cfg_val(vis_cfg, "patch_prenorm", (False, True, True, True))
            ),
            "davit_window_size": int(_cfg_val(vis_cfg, "window_size", 12)),
            "image_pos_embed_max": int(
                _cfg_val(pos_cfg, "max_pos_embeddings", _cfg_val(vis_cfg, "max_position_embeddings", 50))
            ),
            "visual_temporal_embed_max": int(
                _cfg_val(tmp_cfg, "max_temporal_embeddings", _cfg_val(vis_cfg, "max_temporal_embeddings", 100))
            ),
            "image_feature_source": image_feature_source,
            "projection_dim": proj_dim,
            "vocab_size": int(_cfg_val(txt_cfg, "vocab_size", _cfg_val(fl_cfg, "vocab_size", 51289))),
            "d_model": d_model,
            "encoder_layers": int(_cfg_val(txt_cfg, "encoder_layers", 12)),
            "encoder_attention_heads": int(_cfg_val(txt_cfg, "encoder_attention_heads", 16)),
            "encoder_ffn_dim": int(_cfg_val(txt_cfg, "encoder_ffn_dim", 4096)),
            "max_position_embeddings": int(_cfg_val(txt_cfg, "max_position_embeddings", 4096)),
            "scale_embedding": bool(_cfg_val(txt_cfg, "scale_embedding", False)),
            "bos_token_id": int(_cfg_val(txt_cfg, "bos_token_id", _cfg_val(fl_cfg, "bos_token_id", 0))),
            "pad_token_id": int(_cfg_val(txt_cfg, "pad_token_id", _cfg_val(fl_cfg, "pad_token_id", 1))),
            "eos_token_id": int(_cfg_val(txt_cfg, "eos_token_id", _cfg_val(fl_cfg, "eos_token_id", 2))),
            "prompt_len": prompt_len,
            "hidden_size": int(_cfg_val(d, "hidden_size", 1024)),
            "depth": int(_cfg_val(d, "depth", 24)),
            "num_heads": int(_cfg_val(d, "num_heads", 16)),
            "mlp_ratio": float(_cfg_val(d, "mlp_ratio", 4.0)),
            "num_domains": num_domains,
            "len_soft_prompts": int(_cfg_val(d, "len_soft_prompts", 32)),
            "dim_time": int(_cfg_val(d, "dim_time", 32)),
            "max_len_seq": max_len_seq,
            "use_hetero_proj": bool(_cfg_val(d, "use_hetero_proj", False)),
            "action_mode": str(_cfg_val(d, "action_mode", "ee6d")),
            "chunk_size": chunk_size,
            "model_chunk_size": eff_model_chunk,
            "max_action_dim": max_act_dim,
            "real_action_dim": int(
                _cfg_val(d, "real_action_dim", feat_act_dim if feat_act_dim is not None else max_act_dim)
            ),
            "max_state_dim": int(d["max_state_dim"]) if d.get("max_state_dim") is not None else None,
            "use_proprio": bool(_cfg_val(d, "use_proprio", True)),
            "domain_id": domain_id,
            "num_inference_steps": int(
                _cfg_val(d, "num_inference_steps", _cfg_val(d, "num_denoising_steps", _cfg_val(d, "steps", 10)))
            ),
            "rtc_conditioning_supported": bool(_cfg_val(d, "rtc_conditioning_supported", False)),
            "tokenizer_repo": str(_cfg_val(d, "tokenizer_name", _XVLA_DEFAULT_TOKENIZER_REPO)),
            "tokenizer_override": has_tok_override,
            "hf_florence_layout": bool(_cfg_val(d, "hf_florence_layout", False)),
        }
        kwargs.update(overrides)
        return cls(**kwargs)
