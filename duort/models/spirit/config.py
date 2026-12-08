"""Configuration and Qwen3-VL geometry helpers for Spirit-v1.8 MoT checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_SPIRIT_SYSTEM_PROMPT = "You are a helpful assistant."
_SPIRIT_EXPECTED_USER_TEMPLATE = (
    "{image_placeholders}\nThe current robot is {embodiment}.\nTask: {task}, State: {state_text};"
)

_QWEN3_VL_PAD_ID = 151643
_QWEN3_VL_IM_START_ID = 151644
_QWEN3_VL_IM_END_ID = 151645
_QWEN3_VL_VISION_START_ID = 151652
_QWEN3_VL_VISION_END_ID = 151653
_QWEN3_VL_IMAGE_PAD_ID = 151655


def spirit_smart_resize(
    height: int,
    width: int,
    *,
    factor: int = 32,
    min_pixels: int = 65536,
    max_pixels: int = 16777216,
) -> Tuple[int, int]:
    """Qwen2-VL / Qwen3-VL aspect-ratio-preserving factor-aligned resize target."""
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / float(max_pixels))
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / float(height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def discretize_spirit_state_text(
    norm_state: Sequence[float],
    *,
    state_mask_indices: Sequence[int],
    state_bins: int = 256,
) -> str:
    """Formats normalized ``[-1, 1]`` state values into Spirit's discrete space-separated bin string."""
    vals = [float(x) for x in norm_state]
    for dim in state_mask_indices:
        if 0 <= dim < len(vals):
            vals[dim] = 0.0
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("State contains non-finite values")
    return " ".join(
        str(max(0, min(state_bins - 1, math.floor((x + 1.0) * 0.5 * state_bins))))
        for x in vals
    )


def _load_spirit_assets_json(checkpoint_dir: Optional[Path], rel_name: str) -> Optional[Dict[str, Any]]:
    if checkpoint_dir is None:
        return None
    cand = checkpoint_dir / "assets" / rel_name
    if cand.is_file():
        return json.loads(cand.read_text(encoding="utf-8"))
    return None


@dataclass(frozen=True)
class SpiritConfig:
    """Architecture and preprocessing configuration for Spirit-v1.8 (Moz1 & Franka)."""

    # Robot state / action geometry
    state_dim: int = 20
    action_dim: int = 20
    max_state_dim: int = 32
    max_action_dim: int = 32
    chunk_size: int = 16
    model_chunk_size: int = 16
    num_inference_steps: int = 10
    use_state: bool = False
    state_bins: int = 256
    state_mask_indices: Tuple[int, ...] = ()
    action_clip: Optional[float] = 3.0
    default_embodiment: str = ""

    # Multi-camera specification: raw resize target [H, W] -> Qwen smart_resize [H_proc, W_proc]
    camera_keys: Tuple[str, ...] = (
        "observation.images.cam_high",
        "observation.images.cam_left_wrist",
        "observation.images.cam_right_wrist",
    )
    raw_camera_sizes: Tuple[Tuple[int, int], ...] = ((240, 320), (240, 320), (240, 320))
    proc_camera_sizes: Tuple[Tuple[int, int], ...] = ((256, 320), (256, 320), (256, 320))
    min_pixels: int = 65536
    max_pixels: int = 16777216

    # Qwen3-VL-4B Vision & Language Backbone
    vision_width: int = 1024
    vision_mlp_dim: int = 4096
    vision_layers: int = 24
    vision_heads: int = 16
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    num_vision_pos_embeds: int = 2304
    deepstack_visual_indexes: Tuple[int, ...] = (5, 11, 17)

    vlm_width: int = 2560
    vlm_mlp_dim: int = 9728
    vlm_layers: int = 36
    num_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 5_000_000.0
    mrope_section: Tuple[int, int, int] = (24, 20, 20)
    vocab_size: int = 151936
    tie_word_embeddings: bool = False
    pad_token_id: int = _QWEN3_VL_PAD_ID
    vision_start_token_id: int = _QWEN3_VL_VISION_START_ID
    vision_end_token_id: int = _QWEN3_VL_VISION_END_ID
    image_token_id: int = _QWEN3_VL_IMAGE_PAD_ID

    # MoT Action Expert (shares last `expert_layers` KV layers of Qwen3-VL)
    expert_width: int = 1024
    expert_layers: int = 18
    expert_mlp_dim: int = 4096
    text_slot_capacity: int = 160

    @property
    def num_cameras(self) -> int:
        return len(self.camera_keys)

    @property
    def layer_offset(self) -> int:
        return self.vlm_layers - self.expert_layers

    @property
    def max_camera_height(self) -> int:
        return max(h for h, _ in self.proc_camera_sizes)

    @property
    def max_camera_width(self) -> int:
        return max(w for _, w in self.proc_camera_sizes)

    def camera_grid_hw(self, cam_idx: int) -> Tuple[int, int]:
        h, w = self.proc_camera_sizes[cam_idx]
        return h // self.patch_size, w // self.patch_size

    def camera_merged_hw(self, cam_idx: int) -> Tuple[int, int]:
        gh, gw = self.camera_grid_hw(cam_idx)
        return gh // self.spatial_merge_size, gw // self.spatial_merge_size

    def camera_merged_tokens(self, cam_idx: int) -> int:
        mh, mw = self.camera_merged_hw(cam_idx)
        return mh * mw

    @property
    def total_visual_tokens(self) -> int:
        return sum(self.camera_merged_tokens(i) for i in range(self.num_cameras))

    @classmethod
    def from_config_dict(
        cls,
        cfg: Mapping[str, Any],
        *,
        checkpoint_dir: Optional[Path] = None,
        action_dim: Optional[int] = None,
        chunk_size: Optional[int] = None,
        num_cameras: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        default_embodiment: str = "",
        text_slot_capacity: int = 160,
    ) -> "SpiritConfig":
        if checkpoint_dir is None:
            raw_p = cfg.get("_duort_checkpoint_dir")
            if isinstance(raw_p, str) and raw_p:
                checkpoint_dir = Path(raw_p)

        preproc = _load_spirit_assets_json(checkpoint_dir, "preprocessor_config.json") or {}
        size_cfg = preproc.get("size", {}) if isinstance(preproc.get("size"), Mapping) else {}
        min_pixels = int(size_cfg.get("shortest_edge", preproc.get("min_pixels", 65536)))
        max_pixels = int(size_cfg.get("longest_edge", preproc.get("max_pixels", 16777216)))

        if cfg.get("type") == "spirit_qwen_dit_mot_cotrain":
            if (
                cfg.get("qwen3_expert_gating_mode") != "headwise"
                or cfg.get("qwen3_expert_fusion_mode") != "mot"
                or cfg.get("qwen3_expert_layer_mapping_mode", "last") != "last"
                or cfg.get("enable_action_token")
                or not cfg.get("enable_dit", True)
            ):
                raise ValueError("Unsupported Spirit MoT checkpoint configuration")
            tmpl = cfg.get("user_prompt_template")
            if tmpl is not None and tmpl != _SPIRIT_EXPECTED_USER_TEMPLATE:
                raise ValueError(f"Unsupported Spirit prompt template: {tmpl!r}")

            backbone_cfg = _load_spirit_assets_json(checkpoint_dir, "config.json")
            if backbone_cfg is None:
                backbone_cfg = cfg.get("backbone_config") if isinstance(cfg.get("backbone_config"), Mapping) else {}
            in_feats = cfg.get("input_features", {})
            out_feats = cfg.get("output_features", {})
            s_dim = int(in_feats["observation.state"]["shape"][0])
            native_act_dim = int(out_feats["action"]["shape"][0])
            max_s_dim = int(cfg.get("max_state_dim", 32))
            max_a_dim = int(cfg.get("max_action_dim", 32))
            native_horizon = int(cfg.get("n_action_steps", cfg.get("chunk_size", 16)))
            native_steps = int(cfg.get("num_steps", 10))
            use_state = bool(cfg.get("use_state", False))
            state_bins = int(cfg.get("state_bins", 256))
            masked = set([2, 9] if cfg.get("mask_z") else [])
            if cfg.get("mask_xyz_embedding"):
                masked.update([0, 1, 2, 7, 8, 9])
            mask_indices = tuple(sorted(i for i in masked if 0 <= i < s_dim))
            action_clip = float(cfg["action_clip_max"]) if cfg.get("use_action_clip") else None

            obs_cfg = cfg.get("observation_config", {})
            rb_keys = list(cfg.get("rb_image_keys", ()))
            if not rb_keys:
                rb_keys = [k for k, v in in_feats.items() if isinstance(v, Mapping) and v.get("type") == "VISUAL"]
            raw_sizes: List[Tuple[int, int]] = []
            for k in rb_keys:
                sz = obs_cfg.get("wrist_image_size") if "wrist" in k else obs_cfg.get("image_size")
                if sz is None and k in in_feats:
                    shp = in_feats[k]["shape"]
                    sz = [shp[1], shp[2]]
                raw_sizes.append((int(sz[0]), int(sz[1])))

            exp_width = int(cfg.get("qwen3_expert_hidden_size", 1024))
            exp_layers = int(cfg.get("qwen3_expert_num_layers", 18))
            exp_inter = int(cfg.get("qwen3_expert_intermediate_size", 4096))
        else:
            # Saved native SpiritConfig JSON format
            backbone_cfg = cfg.get("backbone_config") if isinstance(cfg.get("backbone_config"), Mapping) else {}
            if not backbone_cfg:
                backbone_cfg = _load_spirit_assets_json(checkpoint_dir, "config.json") or {}
            s_dim = int(cfg.get("state_dim", 20))
            native_act_dim = int(cfg.get("action_dim", 20))
            max_s_dim = int(cfg.get("max_state_dim", 32))
            max_a_dim = int(cfg.get("max_action_dim", 32))
            native_horizon = int(cfg.get("horizon", 16))
            native_steps = int(cfg.get("denoise_steps", 10))
            use_state = bool(cfg.get("use_state", False))
            state_bins = int(cfg.get("state_bins", 256))
            mask_indices = tuple(int(i) for i in cfg.get("state_mask_indices", ()))
            raw_clip = cfg.get("action_clip", 3.0)
            action_clip = float(raw_clip) if raw_clip is not None else None
            img_sizes_map = cfg.get("image_sizes", {})
            rb_keys = list(img_sizes_map.keys()) or [
                "observation.images.cam_high",
                "observation.images.cam_left_wrist",
                "observation.images.cam_right_wrist",
            ]
            raw_sizes = (
                [(int(img_sizes_map[k][0]), int(img_sizes_map[k][1])) for k in rb_keys]
                if img_sizes_map
                else [(240, 320)] * len(rb_keys)
            )
            exp_width = int(cfg.get("expert_width", 1024))
            exp_layers = int(cfg.get("expert_layers", 18))
            exp_inter = int(cfg.get("expert_intermediate", 4096))

        if num_cameras is not None and int(num_cameras) != len(rb_keys):
            n_c = int(num_cameras)
            if n_c < len(rb_keys):
                rb_keys = rb_keys[:n_c]
                raw_sizes = raw_sizes[:n_c]
            else:
                while len(rb_keys) < n_c:
                    rb_keys.append(f"observation.images.cam_{len(rb_keys)}")
                    raw_sizes.append(raw_sizes[-1])

        v_cfg = backbone_cfg.get("vision_config", {}) if isinstance(backbone_cfg, Mapping) else {}
        t_cfg = backbone_cfg.get("text_config", {}) if isinstance(backbone_cfg, Mapping) else {}
        patch_sz = int(preproc.get("patch_size", v_cfg.get("patch_size", 16)))
        merge_sz = int(preproc.get("merge_size", v_cfg.get("spatial_merge_size", 2)))
        t_patch_sz = int(preproc.get("temporal_patch_size", v_cfg.get("temporal_patch_size", 2)))
        factor = patch_sz * merge_sz
        proc_sizes = tuple(
            spirit_smart_resize(h, w, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)
            for h, w in raw_sizes
        )

        rope_scaling = t_cfg.get("rope_scaling") or t_cfg.get("rope_parameters") or {}
        mrope_sec_raw = rope_scaling.get("mrope_section", (24, 20, 20))
        mrope_sec = (int(mrope_sec_raw[0]), int(mrope_sec_raw[1]), int(mrope_sec_raw[2]))

        eff_act_dim = int(action_dim) if action_dim is not None else native_act_dim
        if not 0 < eff_act_dim <= max_a_dim:
            raise ValueError(f"action_dim ({eff_act_dim}) must be in (0, {max_a_dim}]")
        eff_chunk = int(chunk_size) if chunk_size is not None else native_horizon
        eff_model_chunk = max(eff_chunk, native_horizon)
        eff_steps = int(num_inference_steps) if num_inference_steps is not None else native_steps

        raw_pad = backbone_cfg.get("pad_token_id")
        if raw_pad is None:
            raw_pad = t_cfg.get("pad_token_id", t_cfg.get("bos_token_id"))
        eff_pad_id = int(_QWEN3_VL_PAD_ID if raw_pad is None else raw_pad)

        raw_tie = t_cfg.get("tie_word_embeddings")
        if raw_tie is None:
            raw_tie = backbone_cfg.get("tie_word_embeddings", False)

        return cls(
            state_dim=s_dim,
            action_dim=eff_act_dim,
            max_state_dim=max_s_dim,
            max_action_dim=max_a_dim,
            chunk_size=eff_chunk,
            model_chunk_size=eff_model_chunk,
            num_inference_steps=eff_steps,
            use_state=use_state,
            state_bins=state_bins,
            state_mask_indices=mask_indices,
            action_clip=action_clip,
            default_embodiment=str(default_embodiment),
            camera_keys=tuple(rb_keys),
            raw_camera_sizes=tuple(raw_sizes),
            proc_camera_sizes=proc_sizes,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            vision_width=int(v_cfg.get("hidden_size", 1024)),
            vision_mlp_dim=int(v_cfg.get("intermediate_size", 4096)),
            vision_layers=int(v_cfg.get("depth", 24)),
            vision_heads=int(v_cfg.get("num_heads", 16)),
            patch_size=patch_sz,
            spatial_merge_size=merge_sz,
            temporal_patch_size=t_patch_sz,
            num_vision_pos_embeds=int(v_cfg.get("num_position_embeddings", 2304)),
            deepstack_visual_indexes=tuple(int(i) for i in v_cfg.get("deepstack_visual_indexes", (5, 11, 17))),
            vlm_width=int(t_cfg.get("hidden_size", 2560)),
            vlm_mlp_dim=int(t_cfg.get("intermediate_size", 9728)),
            vlm_layers=int(t_cfg.get("num_hidden_layers", 36)),
            num_heads=int(t_cfg.get("num_attention_heads", 32)),
            num_kv_heads=int(t_cfg.get("num_key_value_heads", 8)),
            head_dim=int(t_cfg.get("head_dim", 128)),
            rms_norm_eps=float(t_cfg.get("rms_norm_eps", 1e-6)),
            rope_theta=float(t_cfg.get("rope_theta", rope_scaling.get("rope_theta", 5_000_000.0))),
            mrope_section=mrope_sec,
            vocab_size=int(t_cfg.get("vocab_size", 151936)),
            tie_word_embeddings=bool(raw_tie),
            pad_token_id=eff_pad_id,
            vision_start_token_id=int(backbone_cfg.get("vision_start_token_id", _QWEN3_VL_VISION_START_ID)),
            vision_end_token_id=int(backbone_cfg.get("vision_end_token_id", _QWEN3_VL_VISION_END_ID)),
            image_token_id=int(backbone_cfg.get("image_token_id", _QWEN3_VL_IMAGE_PAD_ID)),
            expert_width=exp_width,
            expert_layers=exp_layers,
            expert_mlp_dim=exp_inter,
            text_slot_capacity=int(text_slot_capacity),
        )
