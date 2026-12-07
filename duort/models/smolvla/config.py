from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from ..base import validate_fast_precision

_SMOLVLM_TOKENIZER_REPO = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


@dataclass
class SmolVLAConfig:
    """Configuration for Hugging Face SmolVLA (lerobot/smolvla_base, 450M, head_dim=64)."""

    num_cameras: int = 2
    image_size: int = 512
    patch_size: int = 16
    scale_factor: int = 4
    vision_width: int = 768
    vision_mlp_dim: int = 3072
    vision_layers: int = 12
    vision_heads: int = 12

    vlm_width: int = 960
    vlm_mlp_dim: int = 2560
    num_layers: int = 16
    num_heads: int = 15
    num_kv_heads: int = 5
    head_dim: int = 64
    vocab_size: int = 49280

    expert_width: int = 720
    expert_mlp_dim: int = 2048

    chunk_size: int = 50
    action_dim: int = 6
    max_action_dim: int = 32
    state_dim: int = 6
    max_state_dim: int = 32
    num_inference_steps: int = 10
    min_period: float = 0.004
    max_period: float = 4.0
    prompt_len: int = 32
    add_image_special_tokens: bool = False
    fast_precision: str = "bf16"
    rtc_conditioning_supported: bool = False
    tokenizer_repo: str = _SMOLVLM_TOKENIZER_REPO

    def __post_init__(self) -> None:
        validate_fast_precision(self.fast_precision)

    @property
    def tokens_per_camera(self) -> int:
        grid = self.image_size // self.patch_size
        return (grid // self.scale_factor) ** 2

    @property
    def camera_prefix_tokens(self) -> int:
        return self.tokens_per_camera + (3 if self.add_image_special_tokens else 0)

    @property
    def prefix_seq_len(self) -> int:
        return self.num_cameras * self.camera_prefix_tokens + self.prompt_len + 1

    @classmethod
    def from_dict(cls, d: Dict[str, Any], **overrides: Any) -> "SmolVLAConfig":
        in_feats = d.get("input_features", {})
        vis_keys = [
            k
            for k, v in in_feats.items()
            if isinstance(v, dict) and v.get("type") == "VISUAL" and "empty_camera" not in k
        ]
        num_cams = len(vis_keys) if vis_keys else 2
        resize_pad = d.get("resize_imgs_with_padding", [512, 512])
        img_size = int(resize_pad[0]) if isinstance(resize_pad, (list, tuple)) and resize_pad else 512

        out_feats = d.get("output_features", {})
        act_feat = out_feats.get("action", {})
        max_act = int(d.get("max_action_dim", 32))
        act_dim = int(act_feat["shape"][0]) if isinstance(act_feat, dict) and "shape" in act_feat else 6

        state_feat = in_feats.get("observation.state", {})
        max_st = int(d.get("max_state_dim", 32))
        state_dim = int(state_feat["shape"][0]) if isinstance(state_feat, dict) and "shape" in state_feat else 6

        kwargs: Dict[str, Any] = {
            "num_cameras": num_cams,
            "image_size": img_size,
            "chunk_size": int(d.get("chunk_size", 50)),
            "action_dim": act_dim,
            "max_action_dim": max_act,
            "state_dim": state_dim,
            "max_state_dim": max_st,
            "num_inference_steps": int(d.get("num_steps", 10)),
            "add_image_special_tokens": bool(d.get("add_image_special_tokens", False)),
            "rtc_conditioning_supported": bool(d.get("rtc_conditioning_supported", False)),
        }
        kwargs.update(overrides)
        return cls(**kwargs)
