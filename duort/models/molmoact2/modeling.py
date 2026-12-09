from __future__ import annotations

from contextlib import ExitStack
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...channel import SemanticStateView, SlowCaptureContext, TemporalChannel, mark_sliceable
from ..base import (
    PROMPT_SLOTS_PER_STREAM,
    DualSystemDeployment,
    FlowFastHead,
    SlowBackbone,
    _get_prompt_cuda_stream,
    build_dual_system,
    validate_fast_precision,
)
from ..hub import WeightBinder, load_hf_tokenizer
from ..layers import FP8Linear, RMSNorm, apply_rmsnorm, calibrate_fp8_submodules
from .config import MolmoAct2Config, resolve_molmoact2_checkpoint
from .processor import build_molmoact2_robot_prompt


def _act_fn(name: str, x: torch.Tensor) -> torch.Tensor:
    if name == "silu":
        return F.silu(x)
    if name in ("gelu_pytorch_tanh", "gelu_new"):
        return F.gelu(x, approximate="tanh")
    if name == "gelu":
        return F.gelu(x)
    raise ValueError(f"Unsupported activation {name!r}")


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.size(-1) // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def _build_pooling_table(grid_h: int, grid_w: int, pool_h: int, pool_w: int) -> Tuple[torch.Tensor, torch.Tensor]:
    idx = torch.arange(grid_h * grid_w, dtype=torch.long).view(grid_h, grid_w)
    h_pad = pool_h * ((grid_h + pool_h - 1) // pool_h) - grid_h
    w_pad = pool_w * ((grid_w + pool_w - 1) // pool_w) - grid_w
    padded = F.pad(idx, (w_pad // 2, (w_pad + 1) // 2, h_pad // 2, (h_pad + 1) // 2), value=-1)
    oh = padded.size(0) // pool_h
    ow = padded.size(1) // pool_w
    pooled = padded.view(oh, pool_h, ow, pool_w).permute(0, 2, 1, 3).reshape(oh * ow, pool_h * pool_w)
    return pooled.clamp_min(0), (pooled >= 0)


class _ParameterlessRMSNorm(nn.Module):
    """Parameterless fp32-variance RMSNorm matching ``ActionExpertRMSNorm(elementwise_affine=False)``."""

    def __init__(self, dim: int, eps: float = 1e-6, device: Optional[Union[str, torch.device]] = None) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer(
            "_zero_weight",
            torch.zeros((dim,), dtype=torch.bfloat16, device=device),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return apply_rmsnorm(x, self._zero_weight, eps=self.eps, unit_offset=True)


class _ViTMultiHeadAttention(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        input_dim: Optional[int] = None,
        float32_attention: bool = True,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_kv_groups = num_heads // num_kv_heads
        self.head_dim = head_dim
        self.float32_attention = float32_attention
        in_d = input_dim if input_dim is not None else hidden_size

        self.wq = mark_sliceable(
            nn.Linear(in_d, num_heads * head_dim, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.wk = mark_sliceable(
            nn.Linear(in_d, num_kv_heads * head_dim, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.wv = mark_sliceable(
            nn.Linear(in_d, num_kv_heads * head_dim, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.wo = mark_sliceable(
            nn.Linear(num_heads * head_dim, hidden_size, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("wq", self.wq)
        binder.sub("wk", self.wk)
        binder.sub("wv", self.wv)
        binder.sub("wo", self.wo)

    def forward(
        self,
        inputs_q: torch.Tensor,
        inputs_kv: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        src_kv = inputs_q if inputs_kv is None else inputs_kv
        b, q_len, _ = inputs_q.shape
        kv_len = src_kv.size(1)

        xq = self.wq(inputs_q).view(b, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        xk = self.wk(src_kv).view(b, kv_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        xv = self.wv(src_kv).view(b, kv_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if self.num_kv_groups > 1:
            xk = xk.repeat_interleave(self.num_kv_groups, dim=1)
            xv = xv.repeat_interleave(self.num_kv_groups, dim=1)

        og_dtype = xq.dtype
        if self.float32_attention:
            xq = xq.float()
            xk = xk.float()
            xv = xv.float()

        out = F.scaled_dot_product_attention(xq, xk, xv, attn_mask=attn_mask, is_causal=False)
        out = out.to(dtype=og_dtype).transpose(1, 2).reshape(b, q_len, self.num_heads * self.head_dim)
        return self.wo(out)


class _MolmoAct2VisionBlock(nn.Module):
    def __init__(self, cfg: MolmoAct2Config, *, device: torch.device) -> None:
        super().__init__()
        self.act_name = cfg.vit_hidden_act
        self.attention = _ViTMultiHeadAttention(
            hidden_size=cfg.vit_hidden_size,
            num_heads=cfg.vit_num_heads,
            num_kv_heads=cfg.vit_num_kv_heads,
            head_dim=cfg.vit_head_dim,
            float32_attention=cfg.vit_float32_attention,
            device=device,
        )
        self.w1 = mark_sliceable(
            nn.Linear(cfg.vit_hidden_size, cfg.vit_intermediate_size, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.w2 = mark_sliceable(
            nn.Linear(cfg.vit_intermediate_size, cfg.vit_hidden_size, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.attention_norm = nn.LayerNorm(
            cfg.vit_hidden_size, eps=cfg.vit_layer_norm_eps, device=device, dtype=torch.bfloat16
        )
        self.ffn_norm = nn.LayerNorm(
            cfg.vit_hidden_size, eps=cfg.vit_layer_norm_eps, device=device, dtype=torch.bfloat16
        )
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("attention", self.attention)
        binder.sub("feed_forward.w1", self.w1)
        binder.sub("feed_forward.w2", self.w2)
        binder.sub("attention_norm", self.attention_norm)
        binder.sub("ffn_norm", self.ffn_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.w2(_act_fn(self.act_name, self.w1(self.ffn_norm(x))))


class MolmoAct2VisionTower(nn.Module):
    """SigLIP2 ViT + multi-layer 2x2 attention pooling + SwiGLU projector for MolmoAct2."""

    def __init__(self, cfg: MolmoAct2Config, *, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.vit_tap_layers = cfg.resolved_vit_layers
        p = cfg.image_patch_size

        self.positional_embedding = nn.Parameter(
            torch.zeros((cfg.image_num_pos, cfg.vit_hidden_size), dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        self.patch_embedding = mark_sliceable(
            nn.Linear(p * p * 3, cfg.vit_hidden_size, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.resblocks = nn.ModuleList(
            [_MolmoAct2VisionBlock(cfg, device=device) for _ in range(cfg.vit_active_layers)]
        )

        pool_in_dim = cfg.vit_hidden_size * len(self.vit_tap_layers)
        self.image_pooling_2d = _ViTMultiHeadAttention(
            hidden_size=cfg.adapter_hidden_size,
            num_heads=cfg.adapter_num_heads,
            num_kv_heads=cfg.adapter_num_kv_heads,
            head_dim=cfg.adapter_head_dim,
            input_dim=pool_in_dim,
            float32_attention=cfg.adapter_float32_attention,
            device=device,
        )
        self.proj_w1 = mark_sliceable(
            nn.Linear(
                cfg.adapter_hidden_size, cfg.adapter_intermediate_size, bias=False, device=device, dtype=torch.bfloat16
            )
        )
        self.proj_w2 = mark_sliceable(
            nn.Linear(cfg.adapter_intermediate_size, cfg.hidden_size, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.proj_w3 = mark_sliceable(
            nn.Linear(
                cfg.adapter_hidden_size, cfg.adapter_intermediate_size, bias=False, device=device, dtype=torch.bfloat16
            )
        )

        pool_idx, pool_valid = _build_pooling_table(
            cfg.patch_grid_h, cfg.patch_grid_w, cfg.pooling_h, cfg.pooling_w
        )
        self.register_buffer("pool_idx", pool_idx.to(device=device))
        self.register_buffer("pool_valid", pool_valid.to(device=device))
        self.register_buffer(
            "pool_denom",
            pool_valid.float().sum(dim=-1).clamp_min(1.0).view(1, -1, 1, 1).to(device=device, dtype=torch.bfloat16),
        )
        self.register_buffer(
            "img_mean", torch.tensor(cfg.image_mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "img_std", torch.tensor(cfg.image_std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        )
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.param("image_vit.positional_embedding", self.positional_embedding)
        binder.sub("image_vit.patch_embedding", self.patch_embedding)
        for idx, blk in enumerate(self.resblocks):
            binder.sub(f"image_vit.transformer.resblocks.{idx}", blk)
        binder.sub("image_pooling_2d", self.image_pooling_2d)
        binder.sub("image_projector.w1", self.proj_w1)
        binder.sub("image_projector.w2", self.proj_w2)
        binder.sub("image_projector.w3", self.proj_w3)

    def _add_pos_emb(self, x: torch.Tensor) -> torch.Tensor:
        gh, gw = self.cfg.patch_grid_h, self.cfg.patch_grid_w
        pos = self.positional_embedding
        side = int(math.isqrt(pos.size(0)))
        if side * side == pos.size(0) and (side != gh or side != gw):
            pos_2d = pos.view(1, side, side, pos.size(1)).permute(0, 3, 1, 2).float()
            pos_2d = F.interpolate(pos_2d, size=(gh, gw), mode="bicubic", align_corners=False, antialias=True)
            pos = pos_2d.permute(0, 2, 3, 1).reshape(gh * gw, -1).to(dtype=x.dtype)
        return x + pos.unsqueeze(0)

    def forward(self, flat_chw: torch.Tensor) -> torch.Tensor:
        bv = flat_chw.size(0)
        p = self.cfg.image_patch_size
        gh, gw = self.cfg.patch_grid_h, self.cfg.patch_grid_w

        q01 = torch.round(flat_chw.clamp(0.0, 1.0).float() * 255.0).clamp(0.0, 255.0) * (1.0 / 255.0)
        norm = ((q01 - self.img_mean) / self.img_std).to(dtype=torch.bfloat16)
        patches = (
            norm.permute(0, 2, 3, 1)
            .reshape(bv, gh, p, gw, p, 3)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(bv, gh * gw, p * p * 3)
        )
        x = self._add_pos_emb(self.patch_embedding(patches))
        tap_set = set(self.vit_tap_layers)
        tapped: Dict[int, torch.Tensor] = {}
        for idx, blk in enumerate(self.resblocks):
            x = blk(x)
            if idx in tap_set:
                tapped[idx] = x
        cat = torch.cat([tapped[i] for i in self.vit_tap_layers], dim=-1)

        n_tok, k_pool = self.pool_idx.shape
        d_cat = cat.size(-1)
        flat_idx = self.pool_idx.reshape(-1)
        gathered = cat.index_select(1, flat_idx).view(bv, n_tok, k_pool, d_cat)
        valid_f = self.pool_valid.to(dtype=cat.dtype).view(1, n_tok, k_pool, 1)
        to_pool = (gathered * valid_f).reshape(bv * n_tok, k_pool, d_cat)

        if self.cfg.pooling_attention_mask:
            denom = self.pool_denom.expand(bv, -1, -1, -1).reshape(bv * n_tok, 1, 1)
            query = to_pool.sum(dim=1, keepdim=True) / denom
            attn_mask = self.pool_valid.unsqueeze(0).expand(bv, -1, -1).reshape(bv * n_tok, 1, 1, k_pool)
        else:
            query = to_pool.mean(dim=1, keepdim=True)
            attn_mask = None

        pooled = self.image_pooling_2d(query, to_pool, attn_mask=attn_mask).view(bv, n_tok, self.cfg.adapter_hidden_size)
        return self.proj_w2(_act_fn(self.cfg.adapter_hidden_act, self.proj_w1(pooled)) * self.proj_w3(pooled))


class MolmoAct2DecoderLayer(nn.Module):
    """MolmoAct2 Qwen3-derived LLM block returning both updated hidden states and per-layer (K, V)."""

    def __init__(self, cfg: MolmoAct2Config, *, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.num_kv_groups = cfg.num_heads // cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        q_dim = cfg.num_heads * cfg.head_dim
        kv_dim = cfg.num_kv_heads * cfg.head_dim
        self.fused_dims = (q_dim, kv_dim, kv_dim)

        self.attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.layer_norm_eps, device=device)
        self.att_proj = mark_sliceable(
            nn.Linear(
                cfg.hidden_size, q_dim + 2 * kv_dim, bias=cfg.qkv_bias, device=device, dtype=torch.bfloat16
            )
        )
        if cfg.use_qk_norm:
            q_ns = cfg.head_dim if cfg.qk_norm_type == "qwen3" else q_dim
            k_ns = cfg.head_dim if cfg.qk_norm_type == "qwen3" else kv_dim
            self.q_norm: Optional[RMSNorm] = RMSNorm(q_ns, eps=cfg.layer_norm_eps, device=device)
            self.k_norm: Optional[RMSNorm] = RMSNorm(k_ns, eps=cfg.layer_norm_eps, device=device)
        else:
            self.q_norm = None
            self.k_norm = None
        self.attn_out = mark_sliceable(
            nn.Linear(q_dim, cfg.hidden_size, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.ff_norm = RMSNorm(cfg.hidden_size, eps=cfg.layer_norm_eps, device=device)
        self.ff_proj = mark_sliceable(
            nn.Linear(cfg.hidden_size, cfg.intermediate_size * 2, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.ff_out = mark_sliceable(
            nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("attn_norm", self.attn_norm)
        binder.sub("self_attn.att_proj", self.att_proj)
        if self.q_norm is not None and self.k_norm is not None:
            binder.sub("self_attn.q_norm", self.q_norm)
            binder.sub("self_attn.k_norm", self.k_norm)
        binder.sub("self_attn.attn_out", self.attn_out)
        binder.sub("ff_norm", self.ff_norm)
        binder.sub("mlp.ff_proj", self.ff_proj)
        binder.sub("mlp.ff_out", self.ff_out)

    def _run_attn(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_bias: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, s, _ = h.shape
        q, k, v = self.att_proj(h).split(self.fused_dims, dim=-1)
        if self.q_norm is not None and self.k_norm is not None and self.cfg.qk_norm_type != "qwen3":
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = q.view(b, s, self.num_heads, self.head_dim)
        k = k.view(b, s, self.num_kv_heads, self.head_dim)
        v = v.view(b, s, self.num_kv_heads, self.head_dim)
        if self.q_norm is not None and self.k_norm is not None and self.cfg.qk_norm_type == "qwen3":
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)

        kv_flat = torch.cat(
            [
                k.transpose(1, 2).reshape(b, s, self.num_kv_heads * self.head_dim),
                v.transpose(1, 2).reshape(b, s, self.num_kv_heads * self.head_dim),
            ],
            dim=-1,
        )

        k_exp = k.repeat_interleave(self.num_kv_groups, dim=1) if self.num_kv_groups > 1 else k
        v_exp = v.repeat_interleave(self.num_kv_groups, dim=1) if self.num_kv_groups > 1 else v
        attn = F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=attn_bias, is_causal=False)
        attn_flat = attn.transpose(1, 2).reshape(b, s, self.num_heads * self.head_dim)
        return self.attn_out(attn_flat), kv_flat

    def _run_mlp(self, h: torch.Tensor) -> torch.Tensor:
        val, gate = self.ff_proj(h).chunk(2, dim=-1)
        return self.ff_out(_act_fn(self.cfg.hidden_act, gate) * val)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_bias: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.cfg.norm_after:
            attn_y, kv_flat = self._run_attn(x, cos, sin, attn_bias)
            x = x + self.attn_norm(attn_y)
            x = x + self.ff_norm(self._run_mlp(x))
            return x, kv_flat
        attn_y, kv_flat = self._run_attn(self.attn_norm(x), cos, sin, attn_bias)
        x = x + attn_y
        return x + self._run_mlp(self.ff_norm(x)), kv_flat


class MolmoAct2SlowStage(SlowBackbone):
    """Pipeline-capable System-2 Vision + Qwen3-derived VLM backbone for MolmoAct2."""

    def __init__(
        self,
        cfg: MolmoAct2Config,
        *,
        layer_start: int = 0,
        layer_end: Optional[int] = None,
        is_first_stage: bool = True,
        is_last_stage: bool = True,
        checkpoint_dir: Optional[Path] = None,
        device: Union[str, torch.device] = "cuda:0",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.cfg = cfg
        self.layer_start = layer_start
        self.layer_end = cfg.num_layers if layer_end is None else layer_end
        self.is_first_stage = is_first_stage
        self.is_last_stage = is_last_stage

        self.channel = TemporalChannel(
            hidden_dim=cfg.channel_hidden_dim,
            seq_len=cfg.max_seq_len,
            mode="hidden",
            spatial_rope=False,
            relative_time_rope=False,
        )
        self.obs_shape = (cfg.num_cameras, 3, cfg.image_h, cfg.image_w)

        inv_freq = 1.0 / (
            cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32, device=dev) / float(cfg.head_dim))
        )
        pos = torch.arange(cfg.max_seq_len, dtype=torch.float32, device=dev)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("rope_cos", emb.cos().to(dtype=torch.bfloat16).view(1, 1, cfg.max_seq_len, cfg.head_dim))
        self.register_buffer("rope_sin", emb.sin().to(dtype=torch.bfloat16).view(1, 1, cfg.max_seq_len, cfg.head_dim))

        if is_first_stage:
            self.vision_backbone: Optional[MolmoAct2VisionTower] = MolmoAct2VisionTower(cfg, device=dev)
            self._init_prompt_ring(cfg.max_seq_len, cfg.hidden_size, cfg.max_seq_len, dev)
            ring_slots = self.lang_embeds.size(0)
            v_vars = cfg.num_cameras + 1
            max_patches = cfg.num_cameras * cfg.pooled_tokens_per_camera
            self.register_buffer(
                "slot_var_embeds",
                torch.zeros((ring_slots, v_vars, cfg.max_seq_len, cfg.hidden_size), dtype=torch.bfloat16, device=dev),
            )
            self.register_buffer(
                "slot_var_seq_lens",
                torch.ones((ring_slots, v_vars), dtype=torch.int32, device=dev),
            )
            self.register_buffer(
                "slot_var_token_types",
                torch.zeros((ring_slots, v_vars, cfg.max_seq_len), dtype=torch.bool, device=dev),
            )
            init_enc_masks = torch.zeros((ring_slots, v_vars, cfg.max_seq_len), dtype=torch.bool, device=dev)
            init_enc_masks[:, :, 0] = True
            self.register_buffer("slot_var_enc_masks", init_enc_masks)
            self.register_buffer(
                "slot_var_depth_masks",
                torch.zeros((ring_slots, v_vars, cfg.max_seq_len), dtype=torch.bool, device=dev),
            )
            self.register_buffer(
                "slot_var_patch_positions",
                torch.zeros((ring_slots, v_vars, max_patches), dtype=torch.long, device=dev),
            )
            self.register_buffer(
                "slot_var_num_images",
                torch.arange(v_vars, dtype=torch.int32, device=dev).unsqueeze(0).repeat(ring_slots, 1),
            )
        else:
            self.vision_backbone = None

        self.register_buffer(
            "causal_tril",
            torch.tril(torch.ones((cfg.max_seq_len, cfg.max_seq_len), dtype=torch.bool, device=dev)),
        )
        self.blocks = nn.ModuleList(
            [mark_sliceable(MolmoAct2DecoderLayer(cfg, device=dev)) for _ in range(self.layer_start, self.layer_end)]
        )
        self.ln_f: Optional[RMSNorm] = (
            RMSNorm(cfg.hidden_size, eps=cfg.layer_norm_eps, device=dev) if self.is_last_stage else None
        )
        self._base_embed_cpu: Optional[torch.Tensor] = None
        self._new_embed_cpu: Optional[torch.Tensor] = None
        self._embed_weight_cpu: Optional[torch.Tensor] = None
        self._checkpoint_dir: Optional[Path] = checkpoint_dir
        self._tokenizer: Any = None
        self._image_token_str_cache: Optional[str] = None
        self.requires_grad_(False)

    _SLOT_VAR_BUFFER_NAMES: Tuple[str, ...] = (
        "slot_var_embeds",
        "slot_var_seq_lens",
        "slot_var_token_types",
        "slot_var_enc_masks",
        "slot_var_depth_masks",
        "slot_var_patch_positions",
        "slot_var_num_images",
    )

    def ensure_stream_capacity(self, num_streams: int) -> None:
        prev = self.lang_embeds.size(0) if self.is_first_stage else 0
        s0_row = self._stream_prompt_meta[0][1] if (self.is_first_stage and self._stream_prompt_meta) else 0
        super().ensure_stream_capacity(num_streams)
        if not self.is_first_stage:
            return
        new_cap = self.lang_embeds.size(0)
        if new_cap <= prev:
            return
        extra_rows = new_cap - prev
        for name in self._SLOT_VAR_BUFFER_NAMES:
            old_buf = getattr(self, name)
            rep_dims = (extra_rows,) + (1,) * (old_buf.ndim - 1)
            extra_buf = old_buf[s0_row : s0_row + 1].repeat(*rep_dims)
            self.register_buffer(name, torch.cat([old_buf, extra_buf], dim=0).contiguous())

    def _rebuild_full_embed_cpu(self) -> None:
        if self._base_embed_cpu is None:
            return
        if self.cfg.additional_vocab_size is not None:
            if self._new_embed_cpu is None:
                return
            if int(self.cfg.additional_vocab_size) > 0:
                self._embed_weight_cpu = torch.cat([self._base_embed_cpu, self._new_embed_cpu], dim=0).contiguous()
            else:
                self._embed_weight_cpu = self._base_embed_cpu
        else:
            self._embed_weight_cpu = self._base_embed_cpu

    def bind_weights(self, binder: WeightBinder) -> None:
        binder = binder.scoped("model")
        if self.is_first_stage:
            assert self.vision_backbone is not None
            binder.sub("vision_backbone", self.vision_backbone)
            if self.cfg.additional_vocab_size is not None:
                binder.cpu_tensor(
                    "transformer.wte.embedding",
                    lambda w: (setattr(self, "_base_embed_cpu", w), self._rebuild_full_embed_cpu()),
                    dtype=torch.bfloat16,
                    expected_shape=(self.cfg.vocab_size, self.cfg.hidden_size),
                )
                binder.cpu_tensor(
                    "transformer.wte.new_embedding",
                    lambda w: (setattr(self, "_new_embed_cpu", w), self._rebuild_full_embed_cpu()),
                    dtype=torch.bfloat16,
                    expected_shape=(int(self.cfg.additional_vocab_size), self.cfg.hidden_size),
                )
            else:
                binder.cpu_tensor(
                    "transformer.wte.weight",
                    lambda w: (setattr(self, "_base_embed_cpu", w), self._rebuild_full_embed_cpu()),
                    dtype=torch.bfloat16,
                    expected_shape=(self.cfg.vocab_size, self.cfg.hidden_size),
                )
        for local_i, blk in enumerate(self.blocks):
            g_idx = self.layer_start + local_i
            binder.sub(f"transformer.blocks.{g_idx}", blk)
        if self.is_last_stage:
            assert self.ln_f is not None
            binder.sub("transformer.ln_f", self.ln_f)

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            ckpt = None if self.cfg.tokenizer_override else self._checkpoint_dir
            self._tokenizer = load_hf_tokenizer(self.cfg.tokenizer_repo, checkpoint_dir=ckpt)
        return self._tokenizer

    def _single_image_token_string(self) -> str:
        if self._image_token_str_cache is None:
            row = "<im_patch>" * self.cfg.pooled_grid_w
            if self.cfg.use_single_crop_col_tokens:
                row = f"{row}<im_col>"
            body = row * self.cfg.pooled_grid_h
            self._image_token_str_cache = f"<im_start>{body}<im_end>"
        return self._image_token_str_cache

    def _compute_encoder_mask(self, ids: List[int], valid_len: int) -> torch.Tensor:
        mask = torch.zeros(self.cfg.max_seq_len, dtype=torch.bool)
        if valid_len <= 0:
            return mask
        mask[:valid_len] = True
        if self.cfg.action_mode == "both":
            eos_id = int(self.cfg.eos_token_id)
            for i in range(valid_len):
                if ids[i] == eos_id:
                    mask[i] = False
            st_id = self.cfg.action_start_token_id
            en_id = self.cfg.action_end_token_id
            if st_id is not None and en_id is not None:
                in_span = False
                for i in range(valid_len):
                    if ids[i] == st_id:
                        in_span = True
                    if in_span:
                        mask[i] = False
                    if in_span and ids[i] == en_id:
                        in_span = False
        return mask

    def _compute_depth_mask(self, ids: List[int], valid_len: int, enc_mask: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros(self.cfg.max_seq_len, dtype=torch.bool)
        depth_ids = self.cfg.depth_gate_token_ids
        if valid_len <= 0 or not depth_ids:
            return mask
        depth_set = set(depth_ids)
        for i in range(valid_len):
            if ids[i] in depth_set and bool(enc_mask[i].item()):
                mask[i] = True
        return mask

    def _encode_ids_variant(
        self,
        ids: List[int],
        *,
        expected_images: Optional[int],
    ) -> Tuple[torch.Tensor, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        valid_len = len(ids)
        if valid_len < 1:
            raise ValueError("MolmoAct2 prompt must contain at least 1 token")
        if valid_len > self.cfg.max_seq_len:
            raise ValueError(
                f"MolmoAct2 prompt token length ({valid_len}) exceeds max_seq_len={self.cfg.max_seq_len}; "
                f"pass a larger max_seq_len / --prompt-len"
            )
        assert self._embed_weight_cpu is not None
        max_patches = self.cfg.num_cameras * self.cfg.pooled_tokens_per_camera
        padded_ids = [*ids, *([self.cfg.pad_token_id] * (self.cfg.max_seq_len - valid_len))]

        img_special = set(self.cfg.image_special_token_ids)
        tt = torch.tensor(
            [(i < valid_len and padded_ids[i] in img_special) for i in range(self.cfg.max_seq_len)],
            dtype=torch.bool,
        )
        enc_mask = self._compute_encoder_mask(padded_ids, valid_len)
        depth_mask = self._compute_depth_mask(padded_ids, valid_len, enc_mask)

        patch_pos = [i for i in range(valid_len) if padded_ids[i] == self.cfg.image_patch_id]
        if expected_images is not None:
            exp_patches = expected_images * self.cfg.pooled_tokens_per_camera
            if len(patch_pos) != exp_patches:
                raise ValueError(f"Expected {exp_patches} <im_patch> tokens, got {len(patch_pos)}")
            eff_n_imgs = expected_images
        else:
            eff_n_imgs = len(patch_pos) // max(1, self.cfg.pooled_tokens_per_camera)
        padded_patch_pos = torch.tensor(
            [*patch_pos[:max_patches], *([0] * max(0, max_patches - len(patch_pos)))],
            dtype=torch.long,
        )
        emb_cpu = F.embedding(torch.tensor(padded_ids, dtype=torch.long), self._embed_weight_cpu)
        return emb_cpu, valid_len, tt, enc_mask, depth_mask, padded_patch_pos, eff_n_imgs

    def _copy_molmo_slot_tensors(
        self,
        row: Optional[int],
        primary_emb: torch.Tensor,
        primary_len: int,
        var_embeds: torch.Tensor,
        var_seq_lens: torch.Tensor,
        var_tt: torch.Tensor,
        var_enc_masks: torch.Tensor,
        var_depth_masks: torch.Tensor,
        var_patch_pos: torch.Tensor,
        var_n_imgs: torch.Tensor,
    ) -> None:
        dev = self.slot_var_embeds.device
        st_entry = _get_prompt_cuda_stream(dev)

        def _do_copy(non_blocking: bool) -> None:
            p_emb_dev = primary_emb.to(device=dev, dtype=torch.bfloat16, non_blocking=non_blocking)
            emb_dev = var_embeds.to(device=dev, dtype=torch.bfloat16, non_blocking=non_blocking)
            len_dev = var_seq_lens.to(device=dev, dtype=torch.int32, non_blocking=non_blocking)
            tt_dev = var_tt.to(device=dev, dtype=torch.bool, non_blocking=non_blocking)
            enc_dev = var_enc_masks.to(device=dev, dtype=torch.bool, non_blocking=non_blocking)
            dep_dev = var_depth_masks.to(device=dev, dtype=torch.bool, non_blocking=non_blocking)
            pos_dev = var_patch_pos.to(device=dev, dtype=torch.long, non_blocking=non_blocking)
            nimg_dev = var_n_imgs.to(device=dev, dtype=torch.int32, non_blocking=non_blocking)
            if row is None:
                self.lang_embeds.copy_(p_emb_dev.unsqueeze(0).expand_as(self.lang_embeds))
                self.stream_seq_lens_gpu.fill_(int(primary_len))
                self.slot_var_embeds.copy_(emb_dev.unsqueeze(0).expand_as(self.slot_var_embeds))
                self.slot_var_seq_lens.copy_(len_dev.unsqueeze(0).expand_as(self.slot_var_seq_lens))
                self.slot_var_token_types.copy_(tt_dev.unsqueeze(0).expand_as(self.slot_var_token_types))
                self.slot_var_enc_masks.copy_(enc_dev.unsqueeze(0).expand_as(self.slot_var_enc_masks))
                self.slot_var_depth_masks.copy_(dep_dev.unsqueeze(0).expand_as(self.slot_var_depth_masks))
                self.slot_var_patch_positions.copy_(pos_dev.unsqueeze(0).expand_as(self.slot_var_patch_positions))
                self.slot_var_num_images.copy_(nimg_dev.unsqueeze(0).expand_as(self.slot_var_num_images))
            else:
                self.lang_embeds[row].copy_(p_emb_dev, non_blocking=non_blocking)
                self.stream_seq_lens_gpu[row] = int(primary_len)
                self.slot_var_embeds[row].copy_(emb_dev, non_blocking=non_blocking)
                self.slot_var_seq_lens[row].copy_(len_dev, non_blocking=non_blocking)
                self.slot_var_token_types[row].copy_(tt_dev, non_blocking=non_blocking)
                self.slot_var_enc_masks[row].copy_(enc_dev, non_blocking=non_blocking)
                self.slot_var_depth_masks[row].copy_(dep_dev, non_blocking=non_blocking)
                self.slot_var_patch_positions[row].copy_(pos_dev, non_blocking=non_blocking)
                self.slot_var_num_images[row].copy_(nimg_dev, non_blocking=non_blocking)

        if st_entry is not None:
            upd_st, dev_lk = st_entry
            caller_st = torch.cuda.current_stream(var_embeds.device) if var_embeds.is_cuda else None
            with dev_lk:
                if caller_st is not None:
                    upd_st.wait_stream(caller_st)
                with torch.cuda.device(dev), torch.cuda.stream(upd_st):
                    _do_copy(non_blocking=True)
                upd_st.synchronize()
        else:
            _do_copy(non_blocking=False)

    def _write_molmo_prompt_variants(
        self,
        var_embeds: torch.Tensor,
        var_seq_lens: torch.Tensor,
        var_tt: torch.Tensor,
        var_enc_masks: torch.Tensor,
        var_depth_masks: torch.Tensor,
        var_patch_pos: torch.Tensor,
        var_n_imgs: torch.Tensor,
        stream_id: Optional[int],
        busy_rows: Tuple[int, int],
    ) -> None:
        primary_emb = var_embeds[-1]
        primary_len = self.cfg.max_seq_len
        cap = len(self._stream_prompt_meta)

        if stream_id is not None:
            if stream_id < 0 or stream_id >= cap:
                raise IndexError(
                    f"stream_id {stream_id} out of range [0, {cap}); call ensure_stream_capacity() before compilation"
                )
            with self.stream_prompt_lock(stream_id):
                _, active_row = self._stream_prompt_meta[stream_id]
                base = PROMPT_SLOTS_PER_STREAM * stream_id
                forbidden = {active_row, int(busy_rows[0]), int(busy_rows[1])}
                target_row = -1
                for k in range(PROMPT_SLOTS_PER_STREAM):
                    cand = base + k
                    if cand not in forbidden:
                        target_row = cand
                        break
                if target_row < 0:
                    raise RuntimeError(
                        f"No free prompt slot available for stream {stream_id} (forbidden={sorted(forbidden)})"
                    )
                self._copy_molmo_slot_tensors(
                    target_row,
                    primary_emb,
                    primary_len,
                    var_embeds,
                    var_seq_lens,
                    var_tt,
                    var_enc_masks,
                    var_depth_masks,
                    var_patch_pos,
                    var_n_imgs,
                )
                self._stream_prompt_meta[stream_id] = (primary_len, target_row)
            return

        with ExitStack() as stack:
            for s in range(cap):
                stack.enter_context(self.stream_prompt_lock(s))
            self._copy_molmo_slot_tensors(
                None,
                primary_emb,
                primary_len,
                var_embeds,
                var_seq_lens,
                var_tt,
                var_enc_masks,
                var_depth_masks,
                var_patch_pos,
                var_n_imgs,
            )
            self._stream_prompt_meta = [
                (primary_len, PROMPT_SLOTS_PER_STREAM * s) for s in range(cap)
            ]

    @torch.no_grad()
    def set_prompt(
        self,
        prompt: Union[str, Sequence[int], torch.Tensor],
        *,
        state: Optional[Union[Sequence[float], torch.Tensor]] = None,
        num_images: Optional[int] = None,
        normalize_language: Optional[bool] = None,
        stream_id: Optional[int] = None,
        busy_rows: Tuple[int, int] = (-1, -1),
    ) -> None:
        if not self.is_first_stage:
            return
        eff_norm_lang = self.cfg.normalize_language if normalize_language is None else bool(normalize_language)
        if num_images is not None:
            n_imgs_opt: Optional[int] = int(num_images)
            if not (0 <= n_imgs_opt <= self.cfg.num_cameras):
                raise ValueError(f"num_images ({n_imgs_opt}) out of range [0, {self.cfg.num_cameras}]")
        else:
            n_imgs_opt = None
        v_vars = self.cfg.num_cameras + 1
        max_patches = self.cfg.num_cameras * self.cfg.pooled_tokens_per_camera

        if isinstance(prompt, torch.Tensor) and prompt.is_floating_point():
            emb_in = prompt.squeeze(0) if prompt.ndim == 3 and prompt.size(0) == 1 else prompt
            if emb_in.ndim != 2 or emb_in.size(1) != self.cfg.hidden_size:
                raise ValueError(
                    f"Floating-point prompt embedding must have shape [L, {self.cfg.hidden_size}], "
                    f"got {tuple(prompt.shape)}"
                )
            valid_len = min(int(emb_in.size(0)), self.cfg.max_seq_len)
            if valid_len < 1:
                raise ValueError("MolmoAct2 prompt embedding must have length >= 1")
            emb = emb_in[:valid_len].to(dtype=torch.bfloat16)
            if valid_len < self.cfg.max_seq_len:
                emb = F.pad(emb, (0, 0, 0, self.cfg.max_seq_len - valid_len), value=0.0)
            tt_zero = torch.zeros(self.cfg.max_seq_len, dtype=torch.bool)
            enc_m = torch.zeros(self.cfg.max_seq_len, dtype=torch.bool)
            enc_m[:valid_len] = True
            dep_zero = torch.zeros(self.cfg.max_seq_len, dtype=torch.bool)
            pos_zero = torch.zeros(max_patches, dtype=torch.long)
            self._write_molmo_prompt_variants(
                emb.unsqueeze(0).repeat(v_vars, 1, 1),
                torch.full((v_vars,), valid_len, dtype=torch.int32),
                tt_zero.unsqueeze(0).repeat(v_vars, 1),
                enc_m.unsqueeze(0).repeat(v_vars, 1),
                dep_zero.unsqueeze(0).repeat(v_vars, 1),
                pos_zero.unsqueeze(0).repeat(v_vars, 1),
                torch.zeros((v_vars,), dtype=torch.int32),
                stream_id,
                busy_rows,
            )
            return

        if self._embed_weight_cpu is None:
            raise RuntimeError("Cannot encode token/string prompts before loading MolmoAct2 word embeddings")

        if isinstance(prompt, str):
            tok = self._get_tokenizer()
            img_tok_str = self._single_image_token_string()
            counts = range(v_vars) if n_imgs_opt is None else (n_imgs_opt,)
            embs: List[torch.Tensor] = []
            lens: List[int] = []
            tts: List[torch.Tensor] = []
            encs: List[torch.Tensor] = []
            deps: List[torch.Tensor] = []
            poss: List[torch.Tensor] = []
            nimgs: List[int] = []
            for k in counts:
                full_text = build_molmoact2_robot_prompt(
                    task=prompt,
                    norm_state=state,
                    num_images=k,
                    image_token_str=img_tok_str,
                    setup_type=self.cfg.setup_type,
                    control_mode=self.cfg.control_mode,
                    num_state_tokens=self.cfg.num_state_tokens,
                    add_setup_tokens=self.cfg.add_setup_tokens,
                    add_control_tokens=self.cfg.add_control_tokens,
                    normalize_language=eff_norm_lang,
                )
                ids = list(tok.encode(full_text, add_special_tokens=False).ids)
                if not ids or ids[0] != self.cfg.bos_token_id:
                    ids = [self.cfg.bos_token_id, *ids]
                emb_k, len_k, tt_k, enc_k, dep_k, pos_k, nimg_k = self._encode_ids_variant(ids, expected_images=k)
                embs.append(emb_k)
                lens.append(len_k)
                tts.append(tt_k)
                encs.append(enc_k)
                deps.append(dep_k)
                poss.append(pos_k)
                nimgs.append(nimg_k)
            if len(embs) == 1:
                embs = embs * v_vars
                lens = lens * v_vars
                tts = tts * v_vars
                encs = encs * v_vars
                deps = deps * v_vars
                poss = poss * v_vars
                nimgs = nimgs * v_vars
            self._write_molmo_prompt_variants(
                torch.stack(embs, dim=0),
                torch.tensor(lens, dtype=torch.int32),
                torch.stack(tts, dim=0),
                torch.stack(encs, dim=0),
                torch.stack(deps, dim=0),
                torch.stack(poss, dim=0),
                torch.tensor(nimgs, dtype=torch.int32),
                stream_id,
                busy_rows,
            )
            return

        if isinstance(prompt, torch.Tensor):
            raw_ids = [int(x) for x in prompt.flatten().tolist()]
        else:
            raw_ids = [int(x) for x in prompt]
        emb_1, len_1, tt_1, enc_1, dep_1, pos_1, nimg_1 = self._encode_ids_variant(raw_ids, expected_images=None)
        self._write_molmo_prompt_variants(
            emb_1.unsqueeze(0).repeat(v_vars, 1, 1),
            torch.full((v_vars,), len_1, dtype=torch.int32),
            tt_1.unsqueeze(0).repeat(v_vars, 1),
            enc_1.unsqueeze(0).repeat(v_vars, 1),
            dep_1.unsqueeze(0).repeat(v_vars, 1),
            pos_1.unsqueeze(0).repeat(v_vars, 1),
            torch.full((v_vars,), nimg_1, dtype=torch.int32),
            stream_id,
            busy_rows,
        )

    def _build_attention_bias(
        self,
        tt: torch.Tensor,
        seq_lens: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        s_max = self.cfg.max_seq_len
        pos = torch.arange(s_max, device=tt.device, dtype=seq_lens.dtype)
        valid = pos.unsqueeze(0) < seq_lens.unsqueeze(1)
        bidir_img = tt.unsqueeze(2) & tt.unsqueeze(1)
        allowed = valid.unsqueeze(1) & (self.causal_tril.unsqueeze(0) | bidir_img)
        fmin = torch.finfo(dtype).min
        return torch.where(
            allowed.unsqueeze(1),
            torch.zeros((), device=tt.device, dtype=dtype),
            torch.full((), fmin, device=tt.device, dtype=dtype),
        )

    def _forward_stages(
        self,
        obs_or_stage: torch.Tensor,
        prompt_slot_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        if self.is_first_stage:
            assert self.vision_backbone is not None
            b = obs_or_stage.size(0)
            dev = obs_or_stage.device
            if prompt_slot_ids is None:
                prompt_slot_ids = self._resolve_prompt_slot_ids(b, dev)
            slot_i64 = prompt_slot_ids.to(dtype=torch.int64)

            if obs_or_stage.dtype == torch.uint8:
                obs = obs_or_stage.to(dtype=torch.float32) * (1.0 / 255.0)
            else:
                obs = obs_or_stage.to(dtype=torch.float32)

            v = self.cfg.num_cameras
            tok_per_cam = self.cfg.pooled_tokens_per_camera
            cam_valid = obs.amin(dim=(2, 3, 4)) >= 0.0
            n_valid_b = cam_valid.sum(dim=1).clamp(0, v).to(dtype=torch.long)

            flat_imgs = obs.flatten(0, 1)
            if flat_imgs.size(0) <= 4:
                vis_flat = self.vision_backbone(flat_imgs)
            else:
                vis_flat = torch.cat([self.vision_backbone(ch_imgs) for ch_imgs in flat_imgs.split(4, dim=0)], dim=0)
            vis_per_cam = vis_flat.view(b, v, tok_per_cam, self.cfg.hidden_size)
            cam_order = torch.argsort((~cam_valid).to(dtype=torch.int32), dim=1, stable=True)
            vis_packed = vis_per_cam.gather(
                1, cam_order[:, :, None, None].expand(-1, -1, tok_per_cam, self.cfg.hidden_size)
            ).flatten(1, 2)

            x = self.slot_var_embeds[slot_i64, n_valid_b].clone()
            seq_lens = self.slot_var_seq_lens[slot_i64, n_valid_b]
            tt = self.slot_var_token_types[slot_i64, n_valid_b]
            patch_pos = self.slot_var_patch_positions[slot_i64, n_valid_b]
            slot_n_imgs = self.slot_var_num_images[slot_i64, n_valid_b]
            active_imgs = torch.minimum(slot_n_imgs, n_valid_b.to(dtype=torch.int32))

            patch_cam_idx = (
                torch.arange(v * tok_per_cam, device=dev, dtype=torch.int32) // tok_per_cam
            ).unsqueeze(0)
            active_patch = patch_cam_idx < active_imgs.unsqueeze(1)
            masked_vis = vis_packed * active_patch.to(dtype=vis_packed.dtype).unsqueeze(-1)
            scatter_idx = patch_pos.unsqueeze(-1).expand(-1, -1, self.cfg.hidden_size)
            x.scatter_add_(1, scatter_idx, masked_vis)

            attn_bias = self._build_attention_bias(tt, seq_lens, x.dtype)
            enc_mask = self.slot_var_enc_masks[slot_i64, n_valid_b].to(dtype=x.dtype)
            depth_mask = self.slot_var_depth_masks[slot_i64, n_valid_b].to(dtype=x.dtype)
            prev_kvs: List[torch.Tensor] = []
        else:
            h_dim = self.cfg.hidden_size
            x = obs_or_stage[:, :, :h_dim]
            flags = obs_or_stage[:, :, h_dim : h_dim + 4]
            prev_cat = obs_or_stage[:, :, h_dim + 4 :]
            valid_b = flags[:, :, 0] > 0.5
            tt = flags[:, :, 1] > 0.5
            enc_mask = flags[:, :, 2]
            depth_mask = flags[:, :, 3]
            seq_lens = valid_b.to(dtype=torch.int32).sum(dim=1)
            attn_bias = self._build_attention_bias(tt, seq_lens, x.dtype)
            prev_kvs = [prev_cat] if prev_cat.size(-1) > 0 else []

        layer_kvs: List[torch.Tensor] = prev_kvs
        for blk in self.blocks:
            assert isinstance(blk, MolmoAct2DecoderLayer)
            x, kv_flat = blk(x, self.rope_cos, self.rope_sin, attn_bias)
            layer_kvs.append(kv_flat)

        if not self.is_last_stage:
            cat_kv = torch.cat(layer_kvs, dim=-1)
            pos = torch.arange(self.cfg.max_seq_len, device=x.device, dtype=seq_lens.dtype)
            valid_f = (pos.unsqueeze(0) < seq_lens.unsqueeze(1)).to(dtype=x.dtype)
            flags = torch.stack([valid_f, tt.to(dtype=x.dtype), enc_mask, depth_mask], dim=-1)
            return torch.cat([x, flags, cat_kv], dim=-1), None, seq_lens

        tail = torch.zeros((x.size(0), self.cfg.max_seq_len, 4), dtype=x.dtype, device=x.device)
        tail[:, :, 0] = enc_mask
        tail[:, :, 1] = depth_mask
        channel_buf = torch.cat([*layer_kvs, tail], dim=-1)
        assert self.ln_f is not None
        return channel_buf, self.ln_f(x), seq_lens

    def encode_kv_channel(
        self,
        obs_or_stage: torch.Tensor,
        prompt_slot_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out_buf, _x_norm, _seq_lens = self._forward_stages(obs_or_stage, prompt_slot_ids=prompt_slot_ids)
        return out_buf

    def forward(
        self,
        obs_or_stage: torch.Tensor,
        ctx: SlowCaptureContext,
    ) -> torch.Tensor:
        probe_mode = bool(ctx._probe_mode)
        if self.is_first_stage:
            b = obs_or_stage.size(0)
            slot_ids = self._resolve_prompt_slot_ids(b, obs_or_stage.device, ctx)
            if ctx.seq_lens is None and not probe_mode:
                ctx.seq_lens = self.stream_seq_lens_gpu.index_select(0, slot_ids).clone()
        else:
            slot_ids = None

        out_buf, x_norm, active_seq_lens = self._forward_stages(obs_or_stage, prompt_slot_ids=slot_ids)
        if not self.is_last_stage:
            return out_buf
        if ctx.seq_lens is not None and not probe_mode:
            ctx.seq_lens.copy_(active_seq_lens)
        ctx.write_hidden_state(out_buf)
        assert x_norm is not None
        return x_norm

    def split_pipeline(self, stage_devices: Sequence[int]) -> List[nn.Module]:
        p_count = len(stage_devices)
        if p_count == 1:
            dev0 = torch.device(f"cuda:{int(stage_devices[0])}")
            for param in self.parameters():
                if param.is_floating_point() and param.dtype != torch.bfloat16:
                    param.data = param.data.to(dtype=torch.bfloat16)
            return [self.to(device=dev0)]
        if not (self.is_first_stage and self.is_last_stage):
            raise RuntimeError("split_pipeline requires a full unsplit MolmoAct2SlowBackbone")
        total_layers = len(self.blocks)
        if p_count > total_layers:
            raise ValueError(f"Cannot split {total_layers} MolmoAct2 LLM blocks across {p_count} stages")

        stages: List[nn.Module] = []
        for p in range(p_count):
            lo = (p * total_layers) // p_count
            hi = ((p + 1) * total_layers) // p_count
            dev = torch.device(f"cuda:{int(stage_devices[p])}")
            stg = MolmoAct2SlowStage(
                self.cfg,
                layer_start=lo,
                layer_end=hi,
                is_first_stage=(p == 0),
                is_last_stage=(p == p_count - 1),
                checkpoint_dir=self._checkpoint_dir,
                device=dev,
            )
            with torch.no_grad():
                if p == 0:
                    assert stg.vision_backbone is not None and self.vision_backbone is not None
                    stg._copy_prompt_ring_from(self, dev)
                    for bname in self._SLOT_VAR_BUFFER_NAMES:
                        getattr(stg, bname).copy_(getattr(self, bname).to(device=dev))
                    stg.vision_backbone.load_state_dict(self.vision_backbone.state_dict())
                    stg._base_embed_cpu = self._base_embed_cpu
                    stg._new_embed_cpu = self._new_embed_cpu
                    stg._embed_weight_cpu = self._embed_weight_cpu
                    stg._checkpoint_dir = self._checkpoint_dir
                    stg._tokenizer = self._tokenizer
                for idx_local in range(hi - lo):
                    stg.blocks[idx_local].load_state_dict(self.blocks[lo + idx_local].state_dict())
                if p == p_count - 1 and self.ln_f is not None and stg.ln_f is not None:
                    stg.ln_f.load_state_dict(self.ln_f.state_dict())
            stages.append(stg)
        return stages


MolmoAct2SlowBackbone = MolmoAct2SlowStage


class _ActionExpertBlock(nn.Module):
    """Per-layer AdaLN-Zero DiT block with parameterless QK-RMSNorm, RoPE self-attn, and VLM KV cross-attn."""

    def __init__(self, cfg: MolmoAct2Config, *, use_fp8: bool, device: torch.device) -> None:
        super().__init__()
        hid = cfg.action_hidden_size
        self.num_heads = cfg.action_num_heads
        self.head_dim = cfg.action_head_dim
        self.is_causal = cfg.action_causal_attn
        self.use_rope = cfg.action_rope
        mlp_dim = cfg.action_mlp_dim

        self.self_norm = _ParameterlessRMSNorm(hid, eps=1e-6, device=device)
        self.cross_norm = _ParameterlessRMSNorm(hid, eps=1e-6, device=device)
        self.ff_norm = _ParameterlessRMSNorm(hid, eps=1e-6, device=device)
        self.qk_norm: Optional[_ParameterlessRMSNorm] = (
            _ParameterlessRMSNorm(self.head_dim, eps=cfg.action_qk_norm_eps, device=device)
            if cfg.action_qk_norm
            else None
        )

        self.sa_qkv = FP8Linear(hid, hid * 3, bias=True, use_fp8=use_fp8, device=device)
        self.sa_out = FP8Linear(hid, hid, bias=True, use_fp8=use_fp8, device=device)
        self.ca_q = FP8Linear(hid, hid, bias=True, use_fp8=use_fp8, device=device)
        self.ca_out = FP8Linear(hid, hid, bias=True, use_fp8=use_fp8, device=device)

        self.up_proj = FP8Linear(hid, mlp_dim, bias=True, use_fp8=use_fp8, device=device)
        self.gate_proj = FP8Linear(hid, mlp_dim, bias=True, use_fp8=use_fp8, device=device)
        self.down_proj = FP8Linear(mlp_dim, hid, bias=True, use_fp8=use_fp8, device=device)

        self.mod_linear = nn.Linear(hid, 9 * hid, bias=True, device=device, dtype=torch.bfloat16)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("self_attn.qkv", self.sa_qkv)
        binder.sub("self_attn.out_proj", self.sa_out)
        binder.sub("cross_attn.q_proj", self.ca_q)
        binder.sub("cross_attn.out_proj", self.ca_out)
        binder.sub("mlp.up_proj", self.up_proj)
        binder.sub("mlp.gate_proj", self.gate_proj)
        binder.sub("mlp.down_proj", self.down_proj)
        binder.sub("modulation.linear", self.mod_linear)

    @staticmethod
    def _apply_action_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.size(-1) // 2
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        mod_chunks: Tuple[torch.Tensor, ...],
        kv_k: torch.Tensor,
        kv_v: torch.Tensor,
        cross_mask: torch.Tensor,
        rope_cos: Optional[torch.Tensor],
        rope_sin: Optional[torch.Tensor],
    ) -> torch.Tensor:
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mca,
            scale_mca,
            gate_mca,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = mod_chunks
        b, t, hid = x.shape

        # 1. Self-attention
        h_sa = _modulate(self.self_norm(x), shift_msa, scale_msa)
        qkv = self.sa_qkv(h_sa).view(b, t, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        if self.qk_norm is not None:
            q = self.qk_norm(q)
            k = self.qk_norm(k)
        if self.use_rope and rope_cos is not None and rope_sin is not None:
            q = self._apply_action_rope(q, rope_cos, rope_sin)
            k = self._apply_action_rope(k, rope_cos, rope_sin)
        sa_y = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal).transpose(1, 2).reshape(b, t, hid)
        x = x + gate_msa.unsqueeze(1) * self.sa_out(sa_y)

        # 2. Cross-attention to pre-projected & pre-normalized per-layer LLM KV
        h_ca = _modulate(self.cross_norm(x), shift_mca, scale_mca)
        cq = self.ca_q(h_ca).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm is not None:
            cq = self.qk_norm(cq)
        ca_y = F.scaled_dot_product_attention(cq, kv_k, kv_v, attn_mask=cross_mask, is_causal=False)
        ca_y = ca_y.transpose(1, 2).reshape(b, t, hid)
        x = x + gate_mca.unsqueeze(1) * self.ca_out(ca_y)

        # 3. SwiGLU FFN
        h_ff = _modulate(self.ff_norm(x), shift_mlp, scale_mlp)
        ff_y = self.down_proj(F.silu(self.gate_proj(h_ff)) * self.up_proj(h_ff))
        return x + gate_mlp.unsqueeze(1) * ff_y


class MolmoAct2FastHead(FlowFastHead):
    """System-1 per-layer KV cross-attending DiT flow-matching head for MolmoAct2."""

    flow_noise_at_one: bool = False
    flow_step_dtype: torch.dtype = torch.bfloat16

    def __init__(self, cfg: MolmoAct2Config, *, device: Union[str, torch.device] = "cuda:0") -> None:
        super().__init__()
        dev = torch.device(device)
        validate_fast_precision(cfg.fast_precision)
        self.cfg = cfg
        self.action_dim = cfg.action_dim
        self.max_action_dim = cfg.max_action_dim
        self.chunk_size = cfg.chunk_size
        self.obs_shape = (cfg.chunk_size, cfg.max_action_dim)
        self.fast_obs_is_noise = True
        self.rtc_conditioning_supported = bool(cfg.rtc_conditioning_supported)
        self.num_flow_steps = int(cfg.num_inference_steps)
        self.num_steps = self.num_flow_steps
        self.max_q_len = max(64, cfg.chunk_size)
        self.max_q_heads = cfg.action_num_heads

        use_fp8 = cfg.fast_precision == "fp8"
        hid = cfg.action_hidden_size
        kv_in = cfg.llm_kv_dim
        fp8_ctx = use_fp8 and (kv_in % 16 == 0) and (hid % 16 == 0)
        fp8_blk = use_fp8 and (hid % 16 == 0) and (cfg.action_mlp_dim % 16 == 0)

        self.time_fc1 = nn.Linear(cfg.timestep_embed_dim, hid, bias=True, device=dev, dtype=torch.bfloat16)
        self.time_fc2 = nn.Linear(hid, hid, bias=True, device=dev, dtype=torch.bfloat16)
        self.action_embed = nn.Linear(cfg.max_action_dim, hid, bias=True, device=dev, dtype=torch.bfloat16)
        self.context_k_proj = FP8Linear(kv_in, hid, bias=False, use_fp8=fp8_ctx, device=dev)
        self.context_v_proj = FP8Linear(kv_in, hid, bias=False, use_fp8=fp8_ctx, device=dev)
        self.context_norm: nn.Module = (
            _ParameterlessRMSNorm(hid, eps=1e-6, device=dev) if cfg.context_layer_norm else nn.Identity()
        )
        self.cross_k_norm: Optional[_ParameterlessRMSNorm] = (
            _ParameterlessRMSNorm(cfg.action_head_dim, eps=cfg.action_qk_norm_eps, device=dev)
            if cfg.action_qk_norm
            else None
        )

        self.blocks = nn.ModuleList(
            [_ActionExpertBlock(cfg, use_fp8=fp8_blk, device=dev) for _ in range(cfg.action_num_layers)]
        )
        self.final_norm = _ParameterlessRMSNorm(hid, eps=1e-6, device=dev)
        self.final_mod = nn.Linear(hid, 2 * hid, bias=True, device=dev, dtype=torch.bfloat16)
        self.final_linear = nn.Linear(hid, cfg.max_action_dim, bias=True, device=dev, dtype=torch.bfloat16)

        if cfg.action_expert_depth_gate:
            if cfg.action_expert_depth_gate_per_layer:
                self.depth_gate: Optional[nn.Module] = nn.ModuleList(
                    [nn.Linear(kv_in, 1, bias=True, device=dev, dtype=torch.bfloat16) for _ in range(cfg.action_num_layers)]
                )
            else:
                self.depth_gate = nn.Linear(kv_in, 1, bias=True, device=dev, dtype=torch.bfloat16)
        else:
            self.depth_gate = None

        if cfg.action_rope:
            half = cfg.action_head_dim // 2
            inv_freq = 1.0 / (
                10000.0 ** (torch.arange(0, half, dtype=torch.float32, device=dev) / float(max(half, 1)))
            )
            pos = torch.arange(cfg.chunk_size, dtype=torch.float32, device=dev)
            freqs = torch.outer(pos, inv_freq)
            self.register_buffer("action_rope_cos", freqs.cos().to(dtype=torch.bfloat16).view(1, 1, cfg.chunk_size, half))
            self.register_buffer("action_rope_sin", freqs.sin().to(dtype=torch.bfloat16).view(1, 1, cfg.chunk_size, half))
        else:
            self.action_rope_cos = None
            self.action_rope_sin = None

        half_t = cfg.timestep_embed_dim // 2
        t_freq = torch.exp(
            torch.arange(half_t, dtype=torch.float32, device=dev) * (-math.log(10000.0) / float(max(half_t - 1, 1)))
        )
        step_ts = torch.arange(self.num_steps, dtype=torch.float32, device=dev) / float(self.num_steps)
        t_args = step_ts[:, None] * t_freq[None, :]
        t_sin_cos = torch.cat([torch.sin(t_args), torch.cos(t_args)], dim=-1)
        if cfg.timestep_embed_dim % 2 == 1:
            t_sin_cos = F.pad(t_sin_cos, (0, 1))
        self.register_buffer("step_time_sin_cos", t_sin_cos.to(dtype=torch.bfloat16))

        pad_mask = torch.ones((1, 1, cfg.max_action_dim), dtype=torch.bfloat16, device=dev)
        if cfg.mask_action_dim_padding and cfg.action_dim < cfg.max_action_dim:
            pad_mask[:, :, cfg.action_dim :] = 0.0
        self.register_buffer("action_valid_mask", pad_mask)
        self.requires_grad_(False)

    def resolve_step_dt_ms(self) -> float:
        if self.default_step_dt_ms is not None:
            return float(self.default_step_dt_ms)
        return float(self.default_horizon_ms) / float(max(1, self.chunk_size - 1))

    def bind_weights(self, binder: WeightBinder) -> None:
        binder = binder.scoped("model")
        binder.sub("action_expert.time_embed.1", self.time_fc1)
        binder.sub("action_expert.time_embed.3", self.time_fc2)
        binder.sub("action_expert.action_embed", self.action_embed)
        binder.sub("action_expert.context_k_proj", self.context_k_proj)
        binder.sub("action_expert.context_v_proj", self.context_v_proj)
        for idx, blk in enumerate(self.blocks):
            binder.sub(f"action_expert.blocks.{idx}", blk)
        binder.sub("action_expert.final_layer.modulation.linear", self.final_mod)
        binder.sub("action_expert.final_layer.linear", self.final_linear)
        if self.depth_gate is not None:
            if isinstance(self.depth_gate, nn.ModuleList):
                for idx, g in enumerate(self.depth_gate):
                    binder.sub(f"action_expert_depth_gate.{idx}", g)
            else:
                binder.sub("action_expert_depth_gate", self.depth_gate)

    def validate_channel(self, channel: TemporalChannel) -> None:
        if channel.mode != "hidden":
            raise ValueError(f"MolmoAct2FastHead requires TemporalChannel(mode='hidden'), got {channel.mode!r}")
        if channel.feature_dim != self.cfg.channel_hidden_dim:
            raise ValueError(
                f"MolmoAct2FastHead expects channel hidden_dim={self.cfg.channel_hidden_dim}, got {channel.feature_dim}"
            )
        if channel.max_seq_len != self.cfg.max_seq_len:
            raise ValueError(
                f"MolmoAct2FastHead expects channel seq_len={self.cfg.max_seq_len}, got {channel.max_seq_len}"
            )

    def calibrate_fp8(
        self,
        channel: TemporalChannel,
        device: torch.device,
        sample_hidden: Optional[torch.Tensor] = None,
        sample_seq_len: Optional[int] = None,
    ) -> None:
        del sample_seq_len
        if self.cfg.fast_precision != "fp8":
            return
        b = 2
        p_len = min(4, max(0, self.chunk_size - 1)) if self.rtc_conditioning_supported else 0

        def _cal_pass() -> None:
            dummy_noise = torch.randn((b, self.chunk_size, self.max_action_dim), dtype=torch.bfloat16, device=device)
            if sample_hidden is not None:
                reps = (b + sample_hidden.size(0) - 1) // sample_hidden.size(0)
                dummy_ch = sample_hidden.repeat(reps, 1, 1)[:b].to(device=device, dtype=torch.bfloat16).contiguous()
            else:
                dummy_ch = (
                    torch.randn((b, channel.max_seq_len, channel.feature_dim), dtype=torch.bfloat16, device=device)
                    * 0.5
                )
                dummy_ch[:, :, -4:] = 0.0
                dummy_ch[:, : min(64, channel.max_seq_len), -4] = 1.0
            step_fn = self.prepare_flow_velocity_from_channel(dummy_ch)
            self.integrate_flow(step_fn, dummy_noise)
            if p_len > 0:
                rtc_pref = torch.randn((b, p_len, self.action_dim), dtype=torch.bfloat16, device=device) * 0.3
                self.integrate_flow(step_fn, dummy_noise, frozen_prefix=rtc_pref)

        calibrate_fp8_submodules(self, _cal_pass)

    def _apply_depth_gate(
        self,
        kv_body: torch.Tensor,
        enc_valid_2d: torch.Tensor,
        depth_valid_2d: torch.Tensor,
    ) -> torch.Tensor:
        if self.depth_gate is None or not self.cfg.depth_gate_token_ids:
            return kv_body
        b, s, n_layers, _two, _kv_d = kv_body.shape
        depth_mask = depth_valid_2d & enc_valid_2d
        pool_mask = enc_valid_2d & ~depth_mask
        has_pool = pool_mask.any(dim=-1, keepdim=True)
        pool_mask = torch.where(has_pool, pool_mask, enc_valid_2d)
        weights = pool_mask.to(dtype=kv_body.dtype).unsqueeze(-1)
        denom = weights.sum(dim=1).clamp_min(1.0)

        if isinstance(self.depth_gate, nn.ModuleList):
            layer_gates: List[torch.Tensor] = []
            for l_idx, gate_head in enumerate(self.depth_gate):
                v_l = kv_body[:, :, l_idx, 1, :]
                pooled_l = (v_l * weights).sum(dim=1) / denom
                g_l = torch.sigmoid(gate_head(pooled_l.to(dtype=gate_head.weight.dtype))).to(dtype=kv_body.dtype)
                layer_gates.append(g_l)
            gate_view = torch.stack(layer_gates, dim=1).view(b, 1, n_layers, 1, 1)
        else:
            v_last = kv_body[:, :, -1, 1, :]
            pooled = (v_last * weights).sum(dim=1) / denom
            g_shared = torch.sigmoid(self.depth_gate(pooled.to(dtype=self.depth_gate.weight.dtype))).to(
                dtype=kv_body.dtype
            )
            gate_view = g_shared.view(b, 1, 1, 1, 1)

        scale = torch.where(
            depth_mask.view(b, s, 1, 1, 1),
            gate_view,
            torch.ones((), device=kv_body.device, dtype=kv_body.dtype),
        )
        return kv_body * scale

    def _prepare_kv_and_mask(
        self,
        channel_buf: torch.Tensor,
    ) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        b, s, _ = channel_buf.shape
        n_layers = self.cfg.action_num_layers
        kv_d = self.cfg.llm_kv_dim
        n_h = self.cfg.action_num_heads
        h_d = self.cfg.action_head_dim

        enc_valid_2d = channel_buf[:, :, -4] > 0.5
        depth_valid_2d = channel_buf[:, :, -3] > 0.5
        kv_body = channel_buf[:, :, : n_layers * 2 * kv_d].view(b, s, n_layers, 2, kv_d)
        kv_body = self._apply_depth_gate(kv_body, enc_valid_2d, depth_valid_2d)

        k_all = self.context_norm(self.context_k_proj(kv_body[:, :, :, 0, :].reshape(b * s * n_layers, kv_d)))
        v_all = self.context_norm(self.context_v_proj(kv_body[:, :, :, 1, :].reshape(b * s * n_layers, kv_d)))

        # [B, S, L, H, D] -> [L, B, H, S, D]
        k_heads = k_all.view(b, s, n_layers, n_h, h_d).permute(2, 0, 3, 1, 4).contiguous()
        v_heads = v_all.view(b, s, n_layers, n_h, h_d).permute(2, 0, 3, 1, 4).contiguous()
        if self.cross_k_norm is not None:
            k_heads = self.cross_k_norm(k_heads)

        kv_list = [(k_heads[i], v_heads[i]) for i in range(n_layers)]
        enc_valid = enc_valid_2d[:, None, None, :]
        fmin = torch.finfo(channel_buf.dtype).min
        cross_mask = torch.where(
            enc_valid,
            torch.zeros((), device=channel_buf.device, dtype=channel_buf.dtype),
            torch.full((), fmin, device=channel_buf.device, dtype=channel_buf.dtype),
        )
        return kv_list, cross_mask

    def _step_modulations(self) -> Tuple[torch.Tensor, List[List[Tuple[torch.Tensor, ...]]], List[Tuple[torch.Tensor, ...]]]:
        # Compute all Euler steps' time conditionings & AdaLN projections in a single batched GEMM per block!
        cond_all = self.time_fc2(F.silu(self.time_fc1(self.step_time_sin_cos)))  # [steps, hid]
        act_cond_all = F.silu(cond_all)
        blk_mods_by_step: List[List[Tuple[torch.Tensor, ...]]] = [[] for _ in range(self.num_flow_steps)]
        for blk in self.blocks:
            assert isinstance(blk, _ActionExpertBlock)
            proj = blk.mod_linear(act_cond_all)  # [steps, 9 * hid]
            for s_idx in range(self.num_flow_steps):
                blk_mods_by_step[s_idx].append(proj[s_idx : s_idx + 1].chunk(9, dim=-1))
        fin_proj = self.final_mod(act_cond_all)  # [steps, 2 * hid]
        fin_mods = [fin_proj[s_idx : s_idx + 1].chunk(2, dim=-1) for s_idx in range(self.num_flow_steps)]
        return cond_all, blk_mods_by_step, fin_mods

    def prepare_flow_velocity_from_channel(
        self,
        channel_buf: torch.Tensor,
    ) -> Callable[[torch.Tensor, int], torch.Tensor]:
        kv_list, cross_mask = self._prepare_kv_and_mask(channel_buf)
        _cond_all, blk_mods_by_step, fin_mods = self._step_modulations()

        def _step_fn(x_t: torch.Tensor, step_idx: int) -> torch.Tensor:
            x = self.action_embed(x_t * self.action_valid_mask)
            step_blk_mods = blk_mods_by_step[step_idx]
            for l_idx, blk in enumerate(self.blocks):
                assert isinstance(blk, _ActionExpertBlock)
                kv_k, kv_v = kv_list[l_idx]
                x = blk(
                    x,
                    step_blk_mods[l_idx],
                    kv_k,
                    kv_v,
                    cross_mask,
                    self.action_rope_cos,
                    self.action_rope_sin,
                )
            f_shift, f_scale = fin_mods[step_idx]
            return self.final_linear(_modulate(self.final_norm(x), f_shift, f_scale)) * self.action_valid_mask

        return _step_fn

    def prepare_flow_velocity(
        self,
        fast_obs: torch.Tensor,
        state: SemanticStateView,
    ) -> Callable[[torch.Tensor, int], torch.Tensor]:
        del fast_obs
        channel_buf, _delta_sec = state.read_hidden()
        return self.prepare_flow_velocity_from_channel(channel_buf)


def build_molmoact2(
    config: Dict[str, Any],
    checkpoint_dir: Optional[Path],
    *,
    slow_devices: Sequence[Sequence[int]],
    fast_devices: Sequence[int],
    fast_precision: str = "bf16",
    prompt: Optional[Union[str, Sequence[int], torch.Tensor]] = None,
    calibration_obs: Optional[torch.Tensor] = None,
    weights: Optional[Mapping[str, torch.Tensor]] = None,
    strict_weights: bool = True,
    **model_kwargs: Any,
) -> DualSystemDeployment:
    validate_fast_precision(fast_precision)
    hf_cfg, resolved_dir, wrapper_meta = resolve_molmoact2_checkpoint(config, checkpoint_dir)
    emb_tag = model_kwargs.pop("embodiment_tag", None) or wrapper_meta.get("norm_tag")

    if isinstance(prompt, str) and "prompt_len" not in model_kwargs and "max_seq_len" not in model_kwargs:
        probe_cfg = MolmoAct2Config.from_dict(
            hf_cfg,
            checkpoint_dir=resolved_dir,
            embodiment_tag=str(emb_tag) if emb_tag is not None else None,
            wrapper_meta=wrapper_meta,
            fast_precision=fast_precision,
            **model_kwargs,
        )
        tok_ckpt = None if probe_cfg.tokenizer_override else resolved_dir
        tok = load_hf_tokenizer(probe_cfg.tokenizer_repo, checkpoint_dir=tok_ckpt)
        zero_state = torch.zeros(probe_cfg.state_dim * probe_cfg.n_obs_steps, dtype=torch.float32)
        text_only = build_molmoact2_robot_prompt(
            task=prompt,
            norm_state=zero_state,
            num_images=0,
            image_token_str="",
            setup_type=probe_cfg.setup_type,
            control_mode=probe_cfg.control_mode,
            num_state_tokens=probe_cfg.num_state_tokens,
            add_setup_tokens=probe_cfg.add_setup_tokens,
            add_control_tokens=probe_cfg.add_control_tokens,
            normalize_language=probe_cfg.normalize_language,
        )
        needed = len(tok.encode(text_only, add_special_tokens=False).ids) + 16
        if needed > probe_cfg.prompt_len:
            model_kwargs["prompt_len"] = needed

    cfg = MolmoAct2Config.from_dict(
        hf_cfg,
        checkpoint_dir=resolved_dir,
        embodiment_tag=str(emb_tag) if emb_tag is not None else None,
        wrapper_meta=wrapper_meta,
        fast_precision=fast_precision,
        **model_kwargs,
    )
    ign_keys: Tuple[str, ...] = (
        "lm_head.weight",
        "transformer.rotary_emb.inv_freq",
        "model.model.transformer.rotary_emb.inv_freq",
    )
    return build_dual_system(
        num_slow_layers=cfg.num_layers,
        make_slow_stage=lambda lo, hi, is_first, is_last, dev: MolmoAct2SlowStage(
            cfg,
            layer_start=lo,
            layer_end=hi,
            is_first_stage=is_first,
            is_last_stage=is_last,
            checkpoint_dir=resolved_dir,
            device=dev,
        ),
        make_fast_head=lambda dev, _init_w: MolmoAct2FastHead(cfg, device=dev),
        checkpoint_dir=resolved_dir,
        weights=weights,
        strict_weights=strict_weights,
        slow_devices=slow_devices,
        fast_devices=fast_devices,
        fast_precision=fast_precision,
        prompt=prompt,
        calibration_obs=calibration_obs,
        model_name="MolmoAct2",
        ignore_weight_keys=ign_keys,
    )
