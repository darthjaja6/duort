from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Union

import torch
import torch.nn.functional as F

from ..base import validate_fast_precision

# Public ungated HF mirror hosting the exact 257,152-vocab PaliGemma SentencePiece tokenizer.json
_PALIGEMMA_TOKENIZER_REPO = "mlx-community/paligemma-3b-mix-224-8bit"
_PALIGEMMA_BOS_ID = 2


def encode_pi05_prompt_ids(tok: Any, text: str) -> List[int]:
    """Tokenizes formatted PaliGemma prompt text while guaranteeing a leading ``<bos>`` (id=2)."""
    ids = [int(v) for v in tok.encode(text).ids]
    if not ids or ids[0] != _PALIGEMMA_BOS_ID:
        return [_PALIGEMMA_BOS_ID, *ids]
    return ids


def discretize_pi05_state(state: Union[Sequence[float], torch.Tensor], max_state_dim: int = 32) -> str:
    """Discretizes normalized [-1, 1] robot state into 256 bins per OpenPI / LeRobot pi0.5."""
    st = torch.as_tensor(state, dtype=torch.float32).flatten().cpu()
    if st.numel() > max_state_dim:
        st = st[:max_state_dim]
    elif st.numel() < max_state_dim:
        st = F.pad(st, (0, max_state_dim - st.numel()), value=0.0)
    edges = torch.linspace(-1.0, 1.0, 257, dtype=torch.float32)[:-1]
    bins = (torch.bucketize(st, edges, right=True) - 1).clamp(0, 255).tolist()
    return " ".join(str(int(b)) for b in bins)


@dataclass
class Pi05Config:
    """Configuration for Physical Intelligence pi0.5 (lerobot/pi05_base, 3.3B)."""

    num_cameras: int = 3
    image_size: int = 224
    patch_size: int = 14
    vision_width: int = 1152
    vision_mlp_dim: int = 4304
    vision_layers: int = 27
    vision_heads: int = 16

    vlm_width: int = 2048
    vlm_mlp_dim: int = 16384
    num_layers: int = 18
    num_heads: int = 8
    num_kv_heads: int = 1
    head_dim: int = 256
    vocab_size: int = 257152

    expert_width: int = 1024
    expert_mlp_dim: int = 4096

    chunk_size: int = 50
    action_dim: int = 32
    max_action_dim: int = 32
    max_state_dim: int = 32
    num_inference_steps: int = 10
    min_period: float = 0.004
    max_period: float = 4.0
    prompt_len: int = 96
    fast_precision: str = "bf16"
    rtc_conditioning_supported: bool = False
    tokenizer_repo: str = _PALIGEMMA_TOKENIZER_REPO

    def __post_init__(self) -> None:
        validate_fast_precision(self.fast_precision)
        if self.prompt_len < 1:
            raise ValueError(f"Pi05Config.prompt_len must be >= 1, got {self.prompt_len}")
        if self.prompt_len % 8 != 0:
            self.prompt_len = ((self.prompt_len + 7) // 8) * 8

    @property
    def patches_per_camera(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    @property
    def prefix_seq_len(self) -> int:
        return self.num_cameras * self.patches_per_camera + self.prompt_len

    @classmethod
    def from_dict(cls, d: Dict[str, Any], **overrides: Any) -> "Pi05Config":
        in_feats = d.get("input_features", {})
        vis_keys = [
            k
            for k, v in in_feats.items()
            if isinstance(v, dict) and v.get("type") == "VISUAL" and "empty_camera" not in k
        ]
        num_cams = len(vis_keys) if vis_keys else 3
        img_res = d.get("image_resolution", [224, 224])
        img_size = int(img_res[0]) if isinstance(img_res, (list, tuple)) and img_res else 224

        out_feats = d.get("output_features", {})
        act_feat = out_feats.get("action", {})
        max_act = int(d.get("max_action_dim", 32))
        act_dim = int(act_feat["shape"][0]) if isinstance(act_feat, dict) and "shape" in act_feat else max_act

        state_feat = in_feats.get("observation.state", {})
        max_st = (
            int(state_feat["shape"][0])
            if isinstance(state_feat, dict) and "shape" in state_feat and state_feat["shape"]
            else int(d.get("max_state_dim", 32))
        )

        kwargs: Dict[str, Any] = {
            "num_cameras": num_cams,
            "image_size": img_size,
            "chunk_size": int(d.get("chunk_size", 50)),
            "action_dim": act_dim,
            "max_action_dim": max_act,
            "max_state_dim": max_st,
            "num_inference_steps": int(d.get("num_inference_steps", 10)),
            "min_period": float(d.get("min_period", 0.004)),
            "max_period": float(d.get("max_period", 4.0)),
            "rtc_conditioning_supported": bool(d.get("rtc_conditioning_supported", False)),
        }
        if "tokenizer_max_length" in d:
            kwargs["prompt_len"] = int(d["tokenizer_max_length"])
        kwargs.update(overrides)
        return cls(**kwargs)
