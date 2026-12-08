"""Configuration, action-space contracts, and q01/q99 normalizer for OpenLambda Lambda0."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch

_QWEN3_5_PAD_ID = 248044
_QWEN3_5_IM_START_ID = 248045
_QWEN3_5_IM_END_ID = 248046
_QWEN3_5_VISION_START_ID = 248053
_QWEN3_5_VISION_END_ID = 248054
_QWEN3_5_IMAGE_PAD_ID = 248056


@dataclass(frozen=True)
class Lambda0ActionSpaceSpec:
    """Action and proprioception widths for one heterogeneous Lambda0 action space."""

    id: int
    name: str
    action_dim: int
    proprio_dim: int

    def __post_init__(self) -> None:
        if self.id < 0:
            raise ValueError(f"Action-space id must be >= 0, got {self.id}")
        if not self.name:
            raise ValueError("Action-space name must be non-empty")
        if self.action_dim < 1 or self.proprio_dim < 0:
            raise ValueError(f"Invalid action/proprio dimensions ({self.action_dim}, {self.proprio_dim})")


DEFAULT_LAMBDA0_ACTION_SPACES: Tuple[Lambda0ActionSpaceSpec, ...] = (
    Lambda0ActionSpaceSpec(id=0, name="human_hand_geometry", action_dim=138, proprio_dim=138),
    Lambda0ActionSpaceSpec(id=1, name="human_fullbody_sonic_geometry", action_dim=184, proprio_dim=120),
    Lambda0ActionSpaceSpec(id=2, name="robot_sonic_revo2", action_dim=76, proprio_dim=44),
    Lambda0ActionSpaceSpec(id=3, name="robot_g1_simple_sim", action_dim=36, proprio_dim=32),
    Lambda0ActionSpaceSpec(id=4, name="human_fullbody_sonic_hand_state", action_dim=184, proprio_dim=138),
    Lambda0ActionSpaceSpec(id=5, name="robot_sonic_dex3", action_dim=78, proprio_dim=46),
)


def parse_lambda0_action_spaces(raw_entries: Optional[Sequence[Mapping[str, Any]]]) -> Tuple[Lambda0ActionSpaceSpec, ...]:
    if raw_entries is None:
        return tuple(sorted(DEFAULT_LAMBDA0_ACTION_SPACES, key=lambda s: s.id))
    specs: Dict[int, Lambda0ActionSpaceSpec] = {}
    names: Dict[str, int] = {}
    for entry in raw_entries:
        spec = Lambda0ActionSpaceSpec(
            id=int(entry["id"]),
            name=str(entry["name"]).strip().lower(),
            action_dim=int(entry["action_dim"]),
            proprio_dim=int(entry["proprio_dim"]),
        )
        if spec.id in specs:
            raise ValueError(f"Duplicate Lambda0 action_space id {spec.id}")
        if spec.name in names:
            raise ValueError(f"Duplicate Lambda0 action_space name {spec.name!r}")
        specs[spec.id] = spec
        names[spec.name] = spec.id
    if not specs:
        raise ValueError("Lambda0 requires at least one action_space_specs entry")
    return tuple(specs[k] for k in sorted(specs))


def lambda0_smart_resize(
    height: int,
    width: int,
    *,
    factor: int = 32,
    min_pixels: int = 65536,
    max_pixels: int = 16777216,
) -> Tuple[int, int]:
    """Qwen2-VL / Qwen3.5 aspect-ratio-preserving factor-aligned resize target."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Camera height and width must be positive, got ({height}, {width})")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / float(max_pixels))
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / float(height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def discretize_lambda0_state_text(
    instruction: str,
    norm_proprio: torch.Tensor,
    *,
    num_bins: int = 256,
) -> str:
    """Formats ``Task: <task>, State: <bins>;\\nAction:`` matching ``openlambda.models.state_conditioning``."""
    if int(num_bins) != num_bins or int(num_bins) < 2:
        raise ValueError(f"state_discrete_bins must be an integer >= 2, got {num_bins}")
    task = str(instruction).strip().replace("\n", " ")
    if not task:
        raise ValueError("Lambda0 language instruction must not be empty")
    vals = norm_proprio.detach().to(dtype=torch.float64, device="cpu").flatten()
    if vals.numel() == 0:
        raise ValueError("Discrete VLM state conditioning requires at least one valid proprio value")
    if not torch.isfinite(vals).all():
        raise ValueError("Lambda0 proprio values must be finite")
    edges = torch.linspace(-1.0, 1.0, int(num_bins) + 1, dtype=torch.float64)[:-1]
    bins = (torch.bucketize(vals, edges, right=True) - 1).tolist()
    state_str = " ".join(str(int(b)) for b in bins)
    return f"Task: {task}, State: {state_str};\nAction:"


class Lambda0DatasetNormalizer:
    """Pure-PyTorch q01/q99 dataset normalizer matching ``openlambda.data.normalization.DatasetNormalizer``."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Lambda0 normalization file does not exist: {self.path}")
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or int(payload.get("schema_version", -1)) != 1:
            raise ValueError(f"Unsupported Lambda0 normalization schema: {self.path}")
        if payload.get("release_contract") != "lambda0_velocity_v1" or payload.get("method") != "q01_q99":
            raise ValueError(f"Lambda0 normalizer requires lambda0_velocity_v1 q01_q99 contract: {self.path}")
        self.dataset_name = str(payload.get("dataset_name", ""))
        self.action_space = str(payload.get("action_space", "")).strip().lower()
        self.coordinate_contract = str(payload.get("coordinate_contract", ""))
        self.normalization_contract = str(payload.get("normalization_contract", ""))
        if not self.dataset_name or not self.action_space:
            raise ValueError("Normalization dataset_name and action_space must be non-empty")

        self.action_q01, self.action_scale = self._extract_block(payload, "action")
        self.proprio_q01, self.proprio_scale = self._extract_block(payload, "proprio")
        self.action_dim = int(self.action_q01.numel())
        self.proprio_dim = int(self.proprio_q01.numel())

    @staticmethod
    def _extract_block(payload: Mapping[str, Any], key: str) -> Tuple[torch.Tensor, torch.Tensor]:
        blk = payload.get(key)
        if not isinstance(blk, Mapping):
            raise KeyError(f"Normalization payload is missing {key!r} block")
        loc = torch.tensor(blk.get("location"), dtype=torch.float32)
        q01 = torch.tensor(blk.get("q01"), dtype=torch.float32)
        scale = torch.tensor(blk.get("scale"), dtype=torch.float32)
        if loc.ndim != 1 or q01.shape != loc.shape or scale.shape != loc.shape or loc.numel() == 0:
            raise ValueError(f"{key} normalization q01/location/scale must be equal non-empty 1D vectors")
        declared = payload.get(f"{key}_dim")
        if declared is not None and int(declared) != loc.numel():
            raise ValueError(f"{key}_dim={declared} does not match {loc.numel()} parameters")
        if not (torch.isfinite(loc).all() and torch.isfinite(q01).all() and torch.isfinite(scale).all()):
            raise ValueError(f"{key} normalization contains non-finite values")
        if bool((scale <= 0.0).any()):
            raise ValueError(f"{key} normalization scale values must be strictly positive")
        return q01, scale

    def normalize_proprio(self, proprio: torch.Tensor) -> torch.Tensor:
        x = proprio.to(dtype=torch.float32)
        if x.ndim < 1 or x.size(-1) != self.proprio_dim:
            raise ValueError(f"Expected proprio width {self.proprio_dim}, got {tuple(x.shape)}")
        if not torch.isfinite(x).all():
            raise ValueError("Lambda0 proprio contains non-finite values")
        q01 = self.proprio_q01.to(device=x.device)
        sc = self.proprio_scale.to(device=x.device)
        return (x - q01) / (2.0 * sc) * 2.0 - 1.0

    def denormalize_action(self, action: torch.Tensor) -> torch.Tensor:
        x = action.to(dtype=torch.float32)
        if x.ndim < 1 or x.size(-1) != self.action_dim:
            raise ValueError(f"Expected action width {self.action_dim}, got {tuple(x.shape)}")
        if not torch.isfinite(x).all():
            raise ValueError("Lambda0 action contains non-finite values")
        q01 = self.action_q01.to(device=x.device)
        sc = self.action_scale.to(device=x.device)
        return (x + 1.0) * 0.5 * (2.0 * sc) + q01


def resolve_lambda0_action_space_id(
    specs: Sequence[Lambda0ActionSpaceSpec],
    *,
    action_space_id: Optional[int] = None,
    embodiment_tag: Optional[str] = None,
    normalizer: Optional[Lambda0DatasetNormalizer] = None,
) -> int:
    by_id = {s.id: s for s in specs}
    by_name = {s.name: s.id for s in specs}

    resolved: Optional[int] = None
    if action_space_id is not None:
        sid = int(action_space_id)
        if sid not in by_id:
            raise ValueError(f"Unknown Lambda0 action_space_id={sid}; available={sorted(by_id)}")
        resolved = sid

    if embodiment_tag is not None and str(embodiment_tag).strip():
        tag = str(embodiment_tag).strip().lower()
        if tag.isdigit():
            tag_sid = int(tag)
            if tag_sid not in by_id:
                raise ValueError(f"Unknown Lambda0 action_space_id={tag_sid} from embodiment_tag")
        elif tag in by_name:
            tag_sid = by_name[tag]
        else:
            raise ValueError(
                f"Unknown Lambda0 embodiment_tag={embodiment_tag!r}; expected action space name in {sorted(by_name)}"
            )
        if resolved is not None and resolved != tag_sid:
            raise ValueError(
                f"Conflicting action_space_id={resolved} and embodiment_tag={embodiment_tag!r} (id={tag_sid})"
            )
        resolved = tag_sid

    if normalizer is not None:
        if normalizer.action_space not in by_name:
            raise ValueError(
                f"Normalizer action_space {normalizer.action_space!r} is not in checkpoint specs {sorted(by_name)}"
            )
        norm_sid = by_name[normalizer.action_space]
        spec = by_id[norm_sid]
        if normalizer.action_dim != spec.action_dim or normalizer.proprio_dim != spec.proprio_dim:
            raise ValueError(
                f"Normalizer dims ({normalizer.action_dim}, {normalizer.proprio_dim}) do not match "
                f"spec {spec.name} ({spec.action_dim}, {spec.proprio_dim})"
            )
        if resolved is not None and resolved != norm_sid:
            raise ValueError(
                f"Configured action_space_id={resolved} conflicts with normalizer action_space={normalizer.action_space!r} (id={norm_sid})"
            )
        resolved = norm_sid

    if resolved is not None:
        return resolved
    return 3 if 3 in by_id else specs[0].id


@dataclass(frozen=True)
class Lambda0Config:
    """Architecture and static CUDA-Graph layout for OpenLambda Lambda0."""

    # Qwen3.5 Vision Tower
    vision_width: int = 1024
    vision_mlp_dim: int = 4096
    vision_layers: int = 24
    vision_heads: int = 16
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    num_vision_pos_embeds: int = 2304
    image_size: Tuple[int, int] = (448, 448)
    min_pixels: int = 65536
    max_pixels: int = 16777216

    # Qwen3.5 Hybrid Language Backbone
    vlm_hidden_size: int = 2048
    vlm_intermediate_size: int = 6144
    num_layers: int = 24
    vlm_num_heads: int = 8
    vlm_num_kv_heads: int = 2
    vlm_head_dim: int = 256
    linear_num_k_heads: int = 16
    linear_num_v_heads: int = 16
    linear_head_k_dim: int = 128
    linear_head_v_dim: int = 128
    linear_conv_kernel_dim: int = 4
    layer_types: Tuple[str, ...] = (
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ) * 6
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    mrope_section: Tuple[int, int, int] = (11, 11, 10)
    vocab_size: int = 248320
    pad_token_id: int = _QWEN3_5_PAD_ID
    im_start_token_id: int = _QWEN3_5_IM_START_ID
    im_end_token_id: int = _QWEN3_5_IM_END_ID
    vision_start_token_id: int = _QWEN3_5_VISION_START_ID
    vision_end_token_id: int = _QWEN3_5_VISION_END_ID
    image_token_id: int = _QWEN3_5_IMAGE_PAD_ID

    # Layerwise Action Expert + Heterogeneous Action Space
    expert_hidden_size: int = 768
    expert_num_heads: int = 12
    expert_mlp_ratio: float = 4.0
    num_domains: int = 30
    soft_prompt_length: int = 32
    dim_time: int = 32
    num_actions: int = 50
    chunk_size: int = 50
    num_inference_steps: int = 10
    use_proprio: bool = True
    state_conditioning_mode: str = "discrete_vlm"
    state_discrete_bins: int = 256
    prediction_type: str = "velocity"
    rtc_conditioning_supported: bool = False
    action_space_specs: Tuple[Lambda0ActionSpaceSpec, ...] = DEFAULT_LAMBDA0_ACTION_SPACES
    embodiment_id: int = 0
    action_space_id: int = 3
    num_cameras: int = 1
    text_slot_capacity: int = 187
    base_model_name_or_path: str = "Qwen/Qwen3.5-2B"

    def __post_init__(self) -> None:
        if self.prediction_type != "velocity":
            raise ValueError(
                f"Lambda0 DuoRT flow-matching requires prediction_type='velocity', got {self.prediction_type!r}"
            )
        if self.state_conditioning_mode not in ("discrete_vlm", "continuous_action_expert"):
            raise ValueError(f"Unsupported state_conditioning_mode {self.state_conditioning_mode!r}")
        if self.state_conditioning_mode == "discrete_vlm" and not self.use_proprio:
            raise ValueError("Discrete VLM state conditioning requires use_proprio=True")
        if self.state_discrete_bins < 2:
            raise ValueError(f"state_discrete_bins must be >= 2, got {self.state_discrete_bins}")
        if not (0 <= self.embodiment_id < self.num_domains):
            raise ValueError(f"embodiment_id={self.embodiment_id} out of range [0, {self.num_domains})")
        by_id = {s.id: s for s in self.action_space_specs}
        if self.action_space_id not in by_id:
            raise ValueError(f"action_space_id={self.action_space_id} not in {sorted(by_id)}")
        if not (1 <= self.chunk_size <= self.num_actions):
            raise ValueError(f"chunk_size ({self.chunk_size}) must lie in [1, {self.num_actions}]")
        if self.num_cameras < 1:
            raise ValueError(f"num_cameras must be >= 1, got {self.num_cameras}")
        if self.num_inference_steps < 1:
            raise ValueError(f"num_inference_steps must be >= 1, got {self.num_inference_steps}")
        if self.soft_prompt_length < 0:
            raise ValueError(f"soft_prompt_length must be >= 0, got {self.soft_prompt_length}")
        if self.text_slot_capacity < 8:
            raise ValueError(f"text_slot_capacity must be >= 8, got {self.text_slot_capacity}")
        h, w = self.image_size
        factor = self.patch_size * self.spatial_merge_size
        if h <= 0 or w <= 0 or h % factor != 0 or w % factor != 0:
            raise ValueError(f"image_size {self.image_size} must be positive multiples of {factor}")
        if len(self.layer_types) != self.num_layers:
            raise ValueError(f"layer_types length ({len(self.layer_types)}) != num_layers ({self.num_layers})")

    @property
    def active_spec(self) -> Lambda0ActionSpaceSpec:
        for s in self.action_space_specs:
            if s.id == self.action_space_id:
                return s
        raise KeyError(f"Unknown action_space_id={self.action_space_id}")

    @property
    def action_dim(self) -> int:
        return self.active_spec.action_dim

    @property
    def proprio_dim(self) -> int:
        return self.active_spec.proprio_dim

    @property
    def max_action_dim(self) -> int:
        return max(s.action_dim for s in self.action_space_specs)

    @property
    def max_proprio_dim(self) -> int:
        return max(s.proprio_dim for s in self.action_space_specs)

    @property
    def merged_grid_hw(self) -> Tuple[int, int]:
        factor = self.patch_size * self.spatial_merge_size
        return self.image_size[0] // factor, self.image_size[1] // factor

    @property
    def tokens_per_camera(self) -> int:
        mh, mw = self.merged_grid_hw
        return mh * mw

    @property
    def main_seq_len(self) -> int:
        # 3 header (<|im_start|>user\n) + 1 (<|vision_start|>) + vis + 1 (<|vision_end|>) + text_slot_capacity,
        # rounded up to Lambda0Processor.text_padding_multiple (64)
        raw = 5 + self.tokens_per_camera + self.text_slot_capacity
        return ((raw + 63) // 64) * 64

    @property
    def aux_seq_len(self) -> int:
        return max(0, self.num_cameras - 1) * self.tokens_per_camera

    @property
    def channel_seq_len(self) -> int:
        # 24 * main_seq_len + aux_seq_len + 1 metadata mask row
        if self.main_seq_len + self.aux_seq_len > self.vlm_hidden_size:
            raise ValueError(
                f"main_seq_len + aux_seq_len ({self.main_seq_len + self.aux_seq_len}) exceeds "
                f"vlm_hidden_size ({self.vlm_hidden_size}) mask row capacity"
            )
        return self.num_layers * self.main_seq_len + self.aux_seq_len + 1

    @classmethod
    def from_dict(
        cls,
        config: Mapping[str, Any],
        *,
        checkpoint_dir: Optional[Path] = None,
        embodiment_tag: Optional[str] = None,
        embodiment_id: Optional[int] = None,
        action_space_id: Optional[int] = None,
        normalizer: Optional[Lambda0DatasetNormalizer] = None,
        normalization_path: Optional[Union[str, Path]] = None,
        chunk_size: Optional[int] = None,
        num_cameras: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        image_size: Optional[Union[int, Sequence[int]]] = None,
        prompt_len: Optional[int] = None,
        rtc_conditioning_supported: Optional[bool] = None,
    ) -> "Lambda0Config":
        q_cfg = config.get("qwen_config")
        if not isinstance(q_cfg, Mapping):
            raise ValueError("Lambda0 config.json requires a 'qwen_config' object")
        v_cfg = q_cfg.get("vision_config", {})
        t_cfg = q_cfg.get("text_config", {})
        if not isinstance(v_cfg, Mapping) or not isinstance(t_cfg, Mapping):
            raise ValueError("Lambda0 qwen_config requires 'vision_config' and 'text_config'")

        min_px = 65536
        max_px = 16777216
        if checkpoint_dir is not None and (checkpoint_dir / "processor_config.json").is_file():
            proc_j = json.loads((checkpoint_dir / "processor_config.json").read_text(encoding="utf-8"))
            ip_j = proc_j.get("image_processor", {}) if isinstance(proc_j, Mapping) else {}
            sz_j = ip_j.get("size", {}) if isinstance(ip_j, Mapping) else {}
            if isinstance(sz_j, Mapping):
                min_px = int(sz_j.get("shortest_edge", min_px))
                max_px = int(sz_j.get("longest_edge", max_px))

        patch_sz = int(v_cfg.get("patch_size", 16))
        merge_sz = int(v_cfg.get("spatial_merge_size", 2))
        factor = patch_sz * merge_sz
        if image_size is None:
            raw_img = config.get("image_size", 448)
        else:
            raw_img = image_size
        if isinstance(raw_img, int):
            img_hw = lambda0_smart_resize(raw_img, raw_img, factor=factor, min_pixels=min_px, max_pixels=max_px)
        else:
            seq_img = list(raw_img)
            if len(seq_img) != 2:
                raise ValueError(f"Expected image_size int or (H, W), got {raw_img!r}")
            img_hw = lambda0_smart_resize(
                int(seq_img[0]), int(seq_img[1]), factor=factor, min_pixels=min_px, max_pixels=max_px
            )

        norm_obj = normalizer
        if norm_obj is None and normalization_path is not None:
            norm_obj = Lambda0DatasetNormalizer(normalization_path)
        elif norm_obj is None and checkpoint_dir is not None and (checkpoint_dir / "normalization.json").is_file():
            norm_obj = Lambda0DatasetNormalizer(checkpoint_dir / "normalization.json")

        specs = parse_lambda0_action_spaces(config.get("action_space_specs"))
        eff_space_id = resolve_lambda0_action_space_id(
            specs,
            action_space_id=action_space_id if action_space_id is not None else config.get("default_action_space_id"),
            embodiment_tag=embodiment_tag,
            normalizer=norm_obj,
        )
        eff_emb_id = int(
            embodiment_id if embodiment_id is not None else config.get("default_embodiment_id", 0)
        )

        num_layers = int(t_cfg.get("num_hidden_layers", config.get("expert_num_layers", 24)))
        raw_ltypes = t_cfg.get("layer_types")
        if isinstance(raw_ltypes, Sequence) and not isinstance(raw_ltypes, (str, bytes)):
            layer_types = tuple(str(x) for x in raw_ltypes)
        else:
            full_interval = int(t_cfg.get("full_attention_interval", 4))
            layer_types = tuple(
                "full_attention" if (i + 1) % full_interval == 0 else "linear_attention"
                for i in range(num_layers)
            )

        rope_params = t_cfg.get("rope_parameters") or t_cfg.get("rope_scaling") or {}
        if not isinstance(rope_params, Mapping):
            rope_params = {}
        rope_type = rope_params.get("rope_type", "default")
        if rope_type not in ("default", None):
            raise ValueError(f"Unsupported Qwen3.5 rope_type {rope_type!r}")
        mrope_raw = rope_params.get("mrope_section", (11, 11, 10))
        mrope_sec = (int(mrope_raw[0]), int(mrope_raw[1]), int(mrope_raw[2]))

        native_num_actions = int(config.get("num_actions", 50))
        eff_chunk = int(chunk_size) if chunk_size is not None else native_num_actions
        eff_cams = int(num_cameras) if num_cameras is not None else int(config.get("num_cameras", 1))
        eff_steps = int(num_inference_steps) if num_inference_steps is not None else int(config.get("num_inference_steps", 10))
        eff_bins = int(config.get("state_discrete_bins", 256))
        tokens_per_prop_dim = 1 + len(str(max(1, eff_bins - 1)))
        active_prop_dim = next((s.proprio_dim for s in specs if s.id == eff_space_id), 32)
        auto_text_cap = max(256, tokens_per_prop_dim * int(active_prop_dim) + 128)
        if prompt_len is not None:
            eff_text_cap = int(prompt_len)
        elif "text_slot_capacity" in config:
            eff_text_cap = int(config["text_slot_capacity"])
        else:
            eff_text_cap = auto_text_cap

        pred_type = str(config.get("prediction_type", "velocity"))
        contract = config.get("training_contract")
        if contract is not None and contract != f"lambda0_{pred_type}_v1":
            raise ValueError(f"Mismatched Lambda0 training_contract={contract!r} for prediction_type={pred_type!r}")

        raw_pad_id = q_cfg.get("pad_token_id")
        if raw_pad_id is None:
            raw_pad_id = t_cfg.get("pad_token_id")
        eff_pad_id = int(_QWEN3_5_PAD_ID if raw_pad_id is None else raw_pad_id)

        return cls(
            vision_width=int(v_cfg.get("hidden_size", 1024)),
            vision_mlp_dim=int(v_cfg.get("intermediate_size", 4096)),
            vision_layers=int(v_cfg.get("depth", 24)),
            vision_heads=int(v_cfg.get("num_heads", 16)),
            patch_size=patch_sz,
            spatial_merge_size=merge_sz,
            temporal_patch_size=int(v_cfg.get("temporal_patch_size", 2)),
            num_vision_pos_embeds=int(v_cfg.get("num_position_embeddings", 2304)),
            image_size=img_hw,
            min_pixels=min_px,
            max_pixels=max_px,
            vlm_hidden_size=int(t_cfg.get("hidden_size", config.get("vlm_hidden_size", 2048))),
            vlm_intermediate_size=int(t_cfg.get("intermediate_size", 6144)),
            num_layers=num_layers,
            vlm_num_heads=int(t_cfg.get("num_attention_heads", 8)),
            vlm_num_kv_heads=int(t_cfg.get("num_key_value_heads", 2)),
            vlm_head_dim=int(t_cfg.get("head_dim", 256)),
            linear_num_k_heads=int(t_cfg.get("linear_num_key_heads", 16)),
            linear_num_v_heads=int(t_cfg.get("linear_num_value_heads", 16)),
            linear_head_k_dim=int(t_cfg.get("linear_key_head_dim", 128)),
            linear_head_v_dim=int(t_cfg.get("linear_value_head_dim", 128)),
            linear_conv_kernel_dim=int(t_cfg.get("linear_conv_kernel_dim", 4)),
            layer_types=layer_types,
            rms_norm_eps=float(t_cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=float(rope_params.get("rope_theta", t_cfg.get("rope_theta", 10_000_000.0))),
            partial_rotary_factor=float(
                rope_params.get("partial_rotary_factor", t_cfg.get("partial_rotary_factor", 0.25))
            ),
            mrope_section=mrope_sec,
            vocab_size=int(t_cfg.get("vocab_size", 248320)),
            pad_token_id=eff_pad_id,
            im_start_token_id=int(q_cfg.get("im_start_token_id", _QWEN3_5_IM_START_ID)),
            im_end_token_id=int(q_cfg.get("im_end_token_id", _QWEN3_5_IM_END_ID)),
            vision_start_token_id=int(q_cfg.get("vision_start_token_id", _QWEN3_5_VISION_START_ID)),
            vision_end_token_id=int(q_cfg.get("vision_end_token_id", _QWEN3_5_VISION_END_ID)),
            image_token_id=int(q_cfg.get("image_token_id", _QWEN3_5_IMAGE_PAD_ID)),
            expert_hidden_size=int(config.get("expert_hidden_size", 768)),
            expert_num_heads=int(config.get("expert_num_heads", 12)),
            expert_mlp_ratio=float(config.get("expert_mlp_ratio", 4.0)),
            num_domains=int(config.get("num_domains", 30)),
            soft_prompt_length=int(config.get("soft_prompt_length", 32)),
            dim_time=int(config.get("dim_time", 32)),
            num_actions=native_num_actions,
            chunk_size=eff_chunk,
            num_inference_steps=eff_steps,
            use_proprio=bool(config.get("use_proprio", True)),
            state_conditioning_mode=str(config.get("state_conditioning_mode", "discrete_vlm")).strip().lower(),
            state_discrete_bins=eff_bins,
            prediction_type=pred_type,
            rtc_conditioning_supported=bool(
                rtc_conditioning_supported
                if rtc_conditioning_supported is not None
                else config.get("rtc_conditioning_supported", False)
            ),
            action_space_specs=specs,
            embodiment_id=eff_emb_id,
            action_space_id=eff_space_id,
            num_cameras=eff_cams,
            text_slot_capacity=eff_text_cap,
            base_model_name_or_path=str(config.get("base_model_name_or_path", "Qwen/Qwen3.5-2B")),
        )
