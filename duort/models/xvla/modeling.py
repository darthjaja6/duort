from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...channel import SemanticStateView, SlowCaptureContext, TemporalChannel, mark_sliceable
from ..base import DualSystemDeployment, FastHead, SlowBackbone, build_dual_system, validate_fast_precision
from ..hub import WeightBinder, load_hf_tokenizer, peek_checkpoint_keys
from ..layers import FP8Linear, calibrate_fp8_submodules
from .config import XVLAConfig


def _depthwise_step(conv_dw: nn.Conv2d, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    b, _n, c = x.shape
    y = conv_dw(x.transpose(1, 2).reshape(b, c, h, w))
    return y.flatten(2).transpose(1, 2)


def _bind_pair(
    binder: WeightBinder,
    vendored_key: str,
    hf_key: str,
    target: nn.Parameter,
    *,
    primary_hf: bool,
) -> None:
    primary, alias = (hf_key, vendored_key) if primary_hf else (vendored_key, hf_key)
    binder.param(primary, target, aliases=(alias,))


class _DaViTConvEmbed(nn.Module):
    def __init__(
        self,
        *,
        in_chans: int,
        embed_dim: int,
        patch_size: int,
        stride: int,
        padding: int,
        pre_norm: bool,
        primary_hf: bool = False,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.pre_norm = pre_norm
        self.primary_hf = primary_hf
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=padding,
            bias=True,
            device=device,
            dtype=torch.bfloat16,
        )
        dim_norm = in_chans if pre_norm else embed_dim
        self.norm = nn.LayerNorm(dim_norm, eps=1e-5, device=device, dtype=torch.bfloat16)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        _bind_pair(binder, "proj.weight", "conv.weight", self.proj.weight, primary_hf=self.primary_hf)
        assert self.proj.bias is not None
        _bind_pair(binder, "proj.bias", "conv.bias", self.proj.bias, primary_hf=self.primary_hf)
        binder.sub("norm", self.norm)

    def forward(self, x: torch.Tensor, size: Tuple[int, int]) -> Tuple[torch.Tensor, Tuple[int, int]]:
        h, w = size
        if x.ndim == 3:
            if self.pre_norm:
                x = self.norm(x)
            b, _n, c = x.shape
            x = x.transpose(1, 2).reshape(b, c, h, w)
        x = self.proj(x)
        h_out, w_out = x.size(-2), x.size(-1)
        x = x.flatten(2).transpose(1, 2)
        if not self.pre_norm:
            x = self.norm(x)
        return x, (h_out, w_out)


class _DaViTSpatialBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        *,
        primary_hf: bool = False,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.primary_hf = primary_hf

        self.conv1_dw = nn.Conv2d(
            dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=True, device=device, dtype=torch.bfloat16
        )
        self.attn_norm = nn.LayerNorm(dim, eps=1e-5, device=device, dtype=torch.bfloat16)
        self.attn_qkv = nn.Linear(dim, dim * 3, bias=True, device=device, dtype=torch.bfloat16)
        self.attn_proj = mark_sliceable(nn.Linear(dim, dim, bias=True, device=device, dtype=torch.bfloat16))

        self.conv2_dw = nn.Conv2d(
            dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=True, device=device, dtype=torch.bfloat16
        )
        self.ffn_norm = nn.LayerNorm(dim, eps=1e-5, device=device, dtype=torch.bfloat16)
        self.ffn_fc1 = mark_sliceable(nn.Linear(dim, dim * 4, bias=True, device=device, dtype=torch.bfloat16))
        self.ffn_fc2 = mark_sliceable(nn.Linear(dim * 4, dim, bias=True, device=device, dtype=torch.bfloat16))
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        hf = self.primary_hf
        _bind_pair(binder, "conv1.fn.dw.weight", "conv1.weight", self.conv1_dw.weight, primary_hf=hf)
        assert self.conv1_dw.bias is not None
        _bind_pair(binder, "conv1.fn.dw.bias", "conv1.bias", self.conv1_dw.bias, primary_hf=hf)
        _bind_pair(binder, "window_attn.norm.weight", "norm1.weight", self.attn_norm.weight, primary_hf=hf)
        _bind_pair(binder, "window_attn.norm.bias", "norm1.bias", self.attn_norm.bias, primary_hf=hf)
        _bind_pair(binder, "window_attn.fn.qkv.weight", "window_attn.qkv.weight", self.attn_qkv.weight, primary_hf=hf)
        assert self.attn_qkv.bias is not None
        _bind_pair(binder, "window_attn.fn.qkv.bias", "window_attn.qkv.bias", self.attn_qkv.bias, primary_hf=hf)
        _bind_pair(binder, "window_attn.fn.proj.weight", "window_attn.proj.weight", self.attn_proj.weight, primary_hf=hf)
        assert self.attn_proj.bias is not None
        _bind_pair(binder, "window_attn.fn.proj.bias", "window_attn.proj.bias", self.attn_proj.bias, primary_hf=hf)
        _bind_pair(binder, "conv2.fn.dw.weight", "conv2.weight", self.conv2_dw.weight, primary_hf=hf)
        assert self.conv2_dw.bias is not None
        _bind_pair(binder, "conv2.fn.dw.bias", "conv2.bias", self.conv2_dw.bias, primary_hf=hf)
        _bind_pair(binder, "ffn.norm.weight", "norm2.weight", self.ffn_norm.weight, primary_hf=hf)
        _bind_pair(binder, "ffn.norm.bias", "norm2.bias", self.ffn_norm.bias, primary_hf=hf)
        _bind_pair(binder, "ffn.fn.net.fc1.weight", "ffn.fc1.weight", self.ffn_fc1.weight, primary_hf=hf)
        assert self.ffn_fc1.bias is not None
        _bind_pair(binder, "ffn.fn.net.fc1.bias", "ffn.fc1.bias", self.ffn_fc1.bias, primary_hf=hf)
        _bind_pair(binder, "ffn.fn.net.fc2.weight", "ffn.fc2.weight", self.ffn_fc2.weight, primary_hf=hf)
        assert self.ffn_fc2.bias is not None
        _bind_pair(binder, "ffn.fn.net.fc2.bias", "ffn.fc2.bias", self.ffn_fc2.bias, primary_hf=hf)

    def _window_attn(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, _l, c = x.shape
        ws = self.window_size
        x_grid = x.view(b, h, w, c)
        pad_r = (ws - w % ws) % ws
        pad_b = (ws - h % ws) % ws
        if pad_r > 0 or pad_b > 0:
            x_grid = F.pad(x_grid, (0, 0, 0, pad_r, 0, pad_b))
        hp, wp = h + pad_b, w + pad_r

        nh, nw = hp // ws, wp // ws
        wins = x_grid.view(b, nh, ws, nw, ws, c).permute(0, 1, 3, 2, 4, 5).reshape(b * nh * nw, ws * ws, c)
        bw, n_tok, _ = wins.shape
        q, k, v = (
            self.attn_qkv(wins)
            .reshape(bw, n_tok, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(bw, n_tok, c)
        out = self.attn_proj(out)

        merged = out.view(b, nh, nw, ws, ws, c).permute(0, 1, 3, 2, 4, 5).reshape(b, hp, wp, c)
        if pad_r > 0 or pad_b > 0:
            merged = merged[:, :h, :w, :]
        return merged.reshape(b, h * w, c)

    def forward(self, x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        h, w = size
        x = x + _depthwise_step(self.conv1_dw, x, h, w)
        x = x + self._window_attn(self.attn_norm(x), h, w)
        x = x + _depthwise_step(self.conv2_dw, x, h, w)
        x = x + self.ffn_fc2(F.gelu(self.ffn_fc1(self.ffn_norm(x))))
        return x


class _DaViTChannelBlock(nn.Module):
    def __init__(self, dim: int, groups: int, *, primary_hf: bool = False, device: torch.device) -> None:
        super().__init__()
        self.dim = dim
        self.groups = groups
        self.group_dim = dim // groups
        self.primary_hf = primary_hf

        self.conv1_dw = nn.Conv2d(
            dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=True, device=device, dtype=torch.bfloat16
        )
        self.attn_norm = nn.LayerNorm(dim, eps=1e-5, device=device, dtype=torch.bfloat16)
        self.attn_qkv = nn.Linear(dim, dim * 3, bias=True, device=device, dtype=torch.bfloat16)
        self.attn_proj = mark_sliceable(nn.Linear(dim, dim, bias=True, device=device, dtype=torch.bfloat16))

        self.conv2_dw = nn.Conv2d(
            dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=True, device=device, dtype=torch.bfloat16
        )
        self.ffn_norm = nn.LayerNorm(dim, eps=1e-5, device=device, dtype=torch.bfloat16)
        self.ffn_fc1 = mark_sliceable(nn.Linear(dim, dim * 4, bias=True, device=device, dtype=torch.bfloat16))
        self.ffn_fc2 = mark_sliceable(nn.Linear(dim * 4, dim, bias=True, device=device, dtype=torch.bfloat16))
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        hf = self.primary_hf
        _bind_pair(binder, "conv1.fn.dw.weight", "conv1.weight", self.conv1_dw.weight, primary_hf=hf)
        assert self.conv1_dw.bias is not None
        _bind_pair(binder, "conv1.fn.dw.bias", "conv1.bias", self.conv1_dw.bias, primary_hf=hf)
        _bind_pair(binder, "channel_attn.norm.weight", "norm1.weight", self.attn_norm.weight, primary_hf=hf)
        _bind_pair(binder, "channel_attn.norm.bias", "norm1.bias", self.attn_norm.bias, primary_hf=hf)
        _bind_pair(
            binder, "channel_attn.fn.qkv.weight", "channel_attn.qkv.weight", self.attn_qkv.weight, primary_hf=hf
        )
        assert self.attn_qkv.bias is not None
        _bind_pair(binder, "channel_attn.fn.qkv.bias", "channel_attn.qkv.bias", self.attn_qkv.bias, primary_hf=hf)
        _bind_pair(
            binder, "channel_attn.fn.proj.weight", "channel_attn.proj.weight", self.attn_proj.weight, primary_hf=hf
        )
        assert self.attn_proj.bias is not None
        _bind_pair(binder, "channel_attn.fn.proj.bias", "channel_attn.proj.bias", self.attn_proj.bias, primary_hf=hf)
        _bind_pair(binder, "conv2.fn.dw.weight", "conv2.weight", self.conv2_dw.weight, primary_hf=hf)
        assert self.conv2_dw.bias is not None
        _bind_pair(binder, "conv2.fn.dw.bias", "conv2.bias", self.conv2_dw.bias, primary_hf=hf)
        _bind_pair(binder, "ffn.norm.weight", "norm2.weight", self.ffn_norm.weight, primary_hf=hf)
        _bind_pair(binder, "ffn.norm.bias", "norm2.bias", self.ffn_norm.bias, primary_hf=hf)
        _bind_pair(binder, "ffn.fn.net.fc1.weight", "ffn.fc1.weight", self.ffn_fc1.weight, primary_hf=hf)
        assert self.ffn_fc1.bias is not None
        _bind_pair(binder, "ffn.fn.net.fc1.bias", "ffn.fc1.bias", self.ffn_fc1.bias, primary_hf=hf)
        _bind_pair(binder, "ffn.fn.net.fc2.weight", "ffn.fc2.weight", self.ffn_fc2.weight, primary_hf=hf)
        assert self.ffn_fc2.bias is not None
        _bind_pair(binder, "ffn.fn.net.fc2.bias", "ffn.fc2.bias", self.ffn_fc2.bias, primary_hf=hf)

    def _channel_attn(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = (
            self.attn_qkv(x)
            .reshape(b, n, 3, self.groups, self.group_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        scale = float(n) ** -0.5
        attn = torch.matmul((q * scale).transpose(-1, -2), k).float().softmax(dim=-1).to(x.dtype)
        out = torch.matmul(attn, v.transpose(-1, -2)).transpose(-1, -2).transpose(1, 2).reshape(b, n, c)
        return self.attn_proj(out)

    def forward(self, x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        h, w = size
        x = x + _depthwise_step(self.conv1_dw, x, h, w)
        x = x + self._channel_attn(self.attn_norm(x))
        x = x + _depthwise_step(self.conv2_dw, x, h, w)
        x = x + self.ffn_fc2(F.gelu(self.ffn_fc1(self.ffn_norm(x))))
        return x


class _DaViTDualBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_groups: int,
        window_size: int,
        *,
        primary_hf: bool = False,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.spatial_block = _DaViTSpatialBlock(dim, num_heads, window_size, primary_hf=primary_hf, device=device)
        self.channel_block = _DaViTChannelBlock(dim, num_groups, primary_hf=primary_hf, device=device)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("spatial_block", self.spatial_block)
        binder.sub("channel_block", self.channel_block)

    def forward(self, x: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
        x = self.spatial_block(x, size)
        return self.channel_block(x, size)


class Florence2DaViT(nn.Module):
    """4-stage DaViT vision backbone used by Florence-2 in X-VLA."""

    def __init__(self, cfg: XVLAConfig, *, device: torch.device) -> None:
        super().__init__()
        convs: List[_DaViTConvEmbed] = []
        stages: List[nn.ModuleList] = []
        for idx, dim in enumerate(cfg.davit_embed_dims):
            in_c = 3 if idx == 0 else cfg.davit_embed_dims[idx - 1]
            convs.append(
                _DaViTConvEmbed(
                    in_chans=in_c,
                    embed_dim=dim,
                    patch_size=cfg.davit_patch_size[idx],
                    stride=cfg.davit_patch_stride[idx],
                    padding=cfg.davit_patch_padding[idx],
                    pre_norm=cfg.davit_patch_prenorm[idx],
                    primary_hf=cfg.hf_florence_layout,
                    device=device,
                )
            )
            stages.append(
                nn.ModuleList(
                    [
                        _DaViTDualBlock(
                            dim,
                            cfg.davit_num_heads[idx],
                            cfg.davit_num_groups[idx],
                            cfg.davit_window_size,
                            primary_hf=cfg.hf_florence_layout,
                            device=device,
                        )
                        for _ in range(cfg.davit_depths[idx])
                    ]
                )
            )
        self.convs = nn.ModuleList(convs)
        self.blocks = nn.ModuleList(stages)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        for idx, conv in enumerate(self.convs):
            binder.sub(f"convs.{idx}", conv)
        for s_idx, stage in enumerate(self.blocks):
            assert isinstance(stage, nn.ModuleList)
            for b_idx, blk in enumerate(stage):
                binder.sub(f"blocks.{s_idx}.{b_idx}", blk)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        size = (pixel_values.size(2), pixel_values.size(3))
        x = pixel_values
        for conv, stage in zip(self.convs, self.blocks):
            x, size = conv(x, size)
            assert isinstance(stage, nn.ModuleList)
            for blk in stage:
                x = blk(x, size)
        return x


class Florence2EncoderLayer(nn.Module):
    """Post-LN BART encoder layer used in Florence-2."""

    def __init__(self, cfg: XVLAConfig, *, device: torch.device) -> None:
        super().__init__()
        self.embed_dim = cfg.d_model
        self.num_heads = cfg.encoder_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(f"d_model ({self.embed_dim}) must be divisible by heads ({self.num_heads})")

        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True, device=device, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True, device=device, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True, device=device, dtype=torch.bfloat16)
        self.out_proj = mark_sliceable(
            nn.Linear(self.embed_dim, self.embed_dim, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim, eps=1e-5, device=device, dtype=torch.bfloat16)
        self.fc1 = mark_sliceable(
            nn.Linear(self.embed_dim, cfg.encoder_ffn_dim, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.fc2 = mark_sliceable(
            nn.Linear(cfg.encoder_ffn_dim, self.embed_dim, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.final_layer_norm = nn.LayerNorm(self.embed_dim, eps=1e-5, device=device, dtype=torch.bfloat16)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("self_attn.q_proj", self.q_proj)
        binder.sub("self_attn.k_proj", self.k_proj)
        binder.sub("self_attn.v_proj", self.v_proj)
        binder.sub("self_attn.out_proj", self.out_proj)
        binder.sub("self_attn_layer_norm", self.self_attn_layer_norm)
        binder.sub("fc1", self.fc1)
        binder.sub("fc2", self.fc2)
        binder.sub("final_layer_norm", self.final_layer_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, t, d)
        x = self.self_attn_layer_norm(x + self.out_proj(attn))
        return self.final_layer_norm(x + self.fc2(F.gelu(self.fc1(x))))


def _init_cosine_1d_pos(max_seq_len: int, embed_dim: int, device: torch.device) -> torch.Tensor:
    denom = torch.exp(-math.log(10000.0) * torch.arange(0, embed_dim, 2, dtype=torch.float32) / float(embed_dim))
    freqs = torch.arange(0, max_seq_len, dtype=torch.float32).unsqueeze(1) * denom.unsqueeze(0)
    pos = torch.zeros((max_seq_len, embed_dim), dtype=torch.float32)
    pos[:, 0::2] = torch.sin(freqs)
    pos[:, 1::2] = torch.cos(freqs)
    return pos.to(device=device, dtype=torch.bfloat16)


class XVLASlowStage(SlowBackbone):
    """Pipeline-capable System-2 Florence-2 Slow encoder for X-VLA."""

    def __init__(
        self,
        cfg: XVLAConfig,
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
        self.layer_end = cfg.encoder_layers if layer_end is None else layer_end
        self.is_first_stage = is_first_stage
        self.is_last_stage = is_last_stage

        self.channel = TemporalChannel(
            hidden_dim=cfg.projection_dim,
            seq_len=cfg.channel_seq_len,
            mode="hidden",
        )
        self.obs_shape = (cfg.num_views, 3, cfg.image_size, cfg.image_size)

        if is_first_stage:
            vis_dim = cfg.davit_embed_dims[-1]
            self.vision_tower: Optional[Florence2DaViT] = Florence2DaViT(cfg, device=dev)
            self.row_embeddings: Optional[nn.Embedding] = nn.Embedding(
                cfg.image_pos_embed_max, vis_dim // 2, device=dev, dtype=torch.bfloat16
            )
            self.column_embeddings: Optional[nn.Embedding] = nn.Embedding(
                cfg.image_pos_embed_max, vis_dim - (vis_dim // 2), device=dev, dtype=torch.bfloat16
            )
            self.visual_temporal_pos: Optional[nn.Parameter] = nn.Parameter(
                _init_cosine_1d_pos(cfg.visual_temporal_embed_max, vis_dim, dev),
                requires_grad=False,
            )
            self.image_projection: Optional[nn.Parameter] = nn.Parameter(
                torch.randn((vis_dim, cfg.projection_dim), dtype=torch.bfloat16, device=dev) * 0.02,
                requires_grad=False,
            )
            self.image_proj_norm: Optional[nn.LayerNorm] = nn.LayerNorm(
                cfg.projection_dim, eps=1e-5, device=dev, dtype=torch.bfloat16
            )
            self.embed_positions: Optional[nn.Embedding] = nn.Embedding(
                cfg.max_position_embeddings + 2, cfg.d_model, device=dev, dtype=torch.bfloat16
            )
            self.layernorm_embedding: Optional[nn.LayerNorm] = nn.LayerNorm(
                cfg.d_model, eps=1e-5, device=dev, dtype=torch.bfloat16
            )
            grid = cfg.davit_grid_size
            self.register_buffer(
                "img_mean", torch.tensor(cfg.image_mean, dtype=torch.bfloat16, device=dev).view(1, 3, 1, 1)
            )
            self.register_buffer(
                "img_std", torch.tensor(cfg.image_std, dtype=torch.bfloat16, device=dev).view(1, 3, 1, 1)
            )
            self.register_buffer("grid_idx", torch.arange(grid, dtype=torch.long, device=dev))
            self.register_buffer("enc_pos_ids", torch.arange(2, 2 + cfg.vlm_seq_len, dtype=torch.long, device=dev))
            self._init_prompt_ring(cfg.prompt_len, cfg.d_model, cfg.channel_seq_len, dev)
        else:
            self.vision_tower = None
            self.row_embeddings = None
            self.column_embeddings = None
            self.visual_temporal_pos = None
            self.image_projection = None
            self.image_proj_norm = None
            self.embed_positions = None
            self.layernorm_embedding = None

        self.encoder_layers = nn.ModuleList(
            [mark_sliceable(Florence2EncoderLayer(cfg, device=dev)) for _ in range(self.layer_start, self.layer_end)]
        )
        self._embed_weight_cpu: Optional[torch.Tensor] = None
        self._checkpoint_dir: Optional[Path] = None
        self._tokenizer: Any = None
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        if self.is_first_stage:
            assert (
                self.vision_tower is not None
                and self.row_embeddings is not None
                and self.column_embeddings is not None
                and self.visual_temporal_pos is not None
                and self.image_projection is not None
                and self.image_proj_norm is not None
                and self.embed_positions is not None
                and self.layernorm_embedding is not None
            )
            hf = self.cfg.hf_florence_layout
            binder.sub("vlm.vision_tower", self.vision_tower)
            _bind_pair(
                binder,
                "vlm.image_pos_embed.row_embeddings.weight",
                "vlm.multi_modal_projector.image_position_embed.row_embeddings.weight",
                self.row_embeddings.weight,
                primary_hf=hf,
            )
            _bind_pair(
                binder,
                "vlm.image_pos_embed.column_embeddings.weight",
                "vlm.multi_modal_projector.image_position_embed.column_embeddings.weight",
                self.column_embeddings.weight,
                primary_hf=hf,
            )
            _bind_pair(
                binder,
                "vlm.visual_temporal_embed.pos_idx_to_embed",
                "vlm.multi_modal_projector.visual_temporal_embed.pos_idx_to_embed",
                self.visual_temporal_pos,
                primary_hf=hf,
            )
            if hf:
                binder.param(
                    "vlm.multi_modal_projector.image_projection.weight",
                    self.image_projection,
                    aliases=("vlm.image_projection",),
                    transform=lambda w: w.transpose(0, 1).contiguous(),
                    alias_transforms={"vlm.image_projection": None},
                )
            else:
                binder.param(
                    "vlm.image_projection",
                    self.image_projection,
                    aliases=("vlm.multi_modal_projector.image_projection.weight",),
                    alias_transforms={
                        "vlm.multi_modal_projector.image_projection.weight": (
                            lambda w: w.transpose(0, 1).contiguous()
                        ),
                    },
                )
            _bind_pair(
                binder,
                "vlm.image_proj_norm.weight",
                "vlm.multi_modal_projector.image_proj_norm.weight",
                self.image_proj_norm.weight,
                primary_hf=hf,
            )
            _bind_pair(
                binder,
                "vlm.image_proj_norm.bias",
                "vlm.multi_modal_projector.image_proj_norm.bias",
                self.image_proj_norm.bias,
                primary_hf=hf,
            )
            emb_keys = (
                (
                    "vlm.language_model.shared.weight",
                    "vlm.language_model.encoder.embed_tokens.weight",
                    "vlm.language_model.model.shared.weight",
                    "vlm.language_model.model.encoder.embed_tokens.weight",
                )
                if hf
                else (
                    "vlm.language_model.model.shared.weight",
                    "vlm.language_model.model.encoder.embed_tokens.weight",
                    "vlm.language_model.shared.weight",
                    "vlm.language_model.encoder.embed_tokens.weight",
                )
            )
            binder.cpu_tensor(
                emb_keys[0],
                lambda w: setattr(self, "_embed_weight_cpu", w),
                dtype=torch.bfloat16,
                expected_dim1=self.cfg.d_model,
                aliases=emb_keys[1:],
            )
            _bind_pair(
                binder,
                "vlm.language_model.model.encoder.embed_positions.weight",
                "vlm.language_model.encoder.embed_positions.weight",
                self.embed_positions.weight,
                primary_hf=hf,
            )
            _bind_pair(
                binder,
                "vlm.language_model.model.encoder.layernorm_embedding.weight",
                "vlm.language_model.encoder.layernorm_embedding.weight",
                self.layernorm_embedding.weight,
                primary_hf=hf,
            )
            _bind_pair(
                binder,
                "vlm.language_model.model.encoder.layernorm_embedding.bias",
                "vlm.language_model.encoder.layernorm_embedding.bias",
                self.layernorm_embedding.bias,
                primary_hf=hf,
            )

        for local_i, layer in enumerate(self.encoder_layers):
            g_idx = self.layer_start + local_i
            assert isinstance(layer, Florence2EncoderLayer)
            self._bind_encoder_layer(binder, g_idx, layer, primary_hf=self.cfg.hf_florence_layout)

    @staticmethod
    def _bind_encoder_layer(
        binder: WeightBinder,
        g_idx: int,
        layer: Florence2EncoderLayer,
        *,
        primary_hf: bool,
    ) -> None:
        p_a = f"vlm.language_model.encoder.layers.{g_idx}" if primary_hf else f"vlm.language_model.model.encoder.layers.{g_idx}"
        p_b = f"vlm.language_model.model.encoder.layers.{g_idx}" if primary_hf else f"vlm.language_model.encoder.layers.{g_idx}"
        for rel, mod in (
            ("self_attn.q_proj", layer.q_proj),
            ("self_attn.k_proj", layer.k_proj),
            ("self_attn.v_proj", layer.v_proj),
            ("self_attn.out_proj", layer.out_proj),
            ("self_attn_layer_norm", layer.self_attn_layer_norm),
            ("fc1", layer.fc1),
            ("fc2", layer.fc2),
            ("final_layer_norm", layer.final_layer_norm),
        ):
            binder.param(f"{p_a}.{rel}.weight", mod.weight, aliases=(f"{p_b}.{rel}.weight",))
            assert mod.bias is not None
            binder.param(f"{p_a}.{rel}.bias", mod.bias, aliases=(f"{p_b}.{rel}.bias",))

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            ckpt = None if self.cfg.tokenizer_override else self._checkpoint_dir
            self._tokenizer = load_hf_tokenizer(self.cfg.tokenizer_repo, checkpoint_dir=ckpt)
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
        if isinstance(prompt, torch.Tensor) and prompt.is_floating_point():
            emb_in = prompt.squeeze(0) if prompt.ndim == 3 and prompt.size(0) == 1 else prompt
            if emb_in.ndim != 2 or emb_in.size(1) != self.cfg.d_model:
                raise ValueError(
                    f"Floating-point prompt embedding must have shape [L, {self.cfg.d_model}], "
                    f"got {tuple(prompt.shape)}"
                )
            emb = emb_in.to(dtype=torch.bfloat16)
            if emb.size(0) >= self.cfg.prompt_len:
                emb = emb[: self.cfg.prompt_len]
            else:
                emb = F.pad(emb, (0, 0, 0, self.cfg.prompt_len - emb.size(0)), value=0.0)
            self._write_prompt_slot(emb, self.cfg.channel_seq_len, stream_id, busy_rows)
            return

        if self._embed_weight_cpu is None:
            raise RuntimeError(
                "Cannot encode token/string prompts before loading 'vlm.language_model.model.shared.weight'"
            )

        if isinstance(prompt, str):
            ids = list(self._get_tokenizer().encode(prompt, add_special_tokens=True).ids)
            if not ids or ids[0] != self.cfg.bos_token_id:
                ids = [self.cfg.bos_token_id, *ids]
            if ids[-1] != self.cfg.eos_token_id:
                ids = [*ids, self.cfg.eos_token_id]
            if len(ids) > self.cfg.prompt_len:
                ids = [*ids[: self.cfg.prompt_len - 1], self.cfg.eos_token_id]
        elif isinstance(prompt, torch.Tensor):
            ids = [int(x) for x in prompt.flatten().tolist()][: self.cfg.prompt_len]
        else:
            ids = [int(x) for x in prompt][: self.cfg.prompt_len]

        if len(ids) < self.cfg.prompt_len:
            ids = [*ids, *([self.cfg.pad_token_id] * (self.cfg.prompt_len - len(ids)))]

        idx_t = torch.tensor(ids, dtype=torch.long)
        scale = math.sqrt(self.cfg.d_model) if self.cfg.scale_embedding else 1.0
        emb_cpu = F.embedding(idx_t, self._embed_weight_cpu) * scale
        self._write_prompt_slot(emb_cpu, self.cfg.channel_seq_len, stream_id, busy_rows)

    def _encode_images(self, flat_images: torch.Tensor) -> torch.Tensor:
        assert (
            self.vision_tower is not None
            and self.row_embeddings is not None
            and self.column_embeddings is not None
            and self.visual_temporal_pos is not None
            and self.image_projection is not None
            and self.image_proj_norm is not None
        )
        norm_images = (flat_images.clamp(0.0, 1.0) - self.img_mean) / self.img_std
        x = self.vision_tower(norm_images)
        bv, n_spatial, vis_dim = x.shape
        g = self.cfg.davit_grid_size
        if g * g != n_spatial:
            raise ValueError(f"Expected {g * g} DaViT spatial tokens, got {n_spatial}")

        col_emb = self.column_embeddings(self.grid_idx).unsqueeze(0).expand(g, g, -1)
        row_emb = self.row_embeddings(self.grid_idx).unsqueeze(1).expand(g, g, -1)
        pos_2d = torch.cat([col_emb, row_emb], dim=-1).reshape(1, n_spatial, vis_dim)
        x = x + pos_2d + self.visual_temporal_pos[0].view(1, 1, vis_dim)

        feats: List[torch.Tensor] = []
        for src in self.cfg.image_feature_source:
            if src == "spatial_avg_pool":
                feats.append(x.mean(dim=1, keepdim=True))
            elif src in ("temporal_avg_pool", "last_frame"):
                feats.append(x)
            else:
                raise ValueError(f"Unsupported image_feature_source {src!r}")
        cat = torch.cat(feats, dim=1)
        return self.image_proj_norm(torch.matmul(cat, self.image_projection))

    def encode_vl_hidden(
        self,
        obs_or_hidden: torch.Tensor,
        prompt_slot_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b = obs_or_hidden.size(0)
        if self.is_first_stage:
            assert self.embed_positions is not None and self.layernorm_embedding is not None
            if prompt_slot_ids is None:
                prompt_slot_ids = self._resolve_prompt_slot_ids(b, obs_or_hidden.device)
            if obs_or_hidden.dtype == torch.uint8:
                obs = obs_or_hidden.to(dtype=torch.bfloat16) * (1.0 / 255.0)
            else:
                obs = obs_or_hidden.to(dtype=torch.bfloat16)
            v = self.cfg.num_views
            aux_valid = (obs[:, 1:].amin(dim=(2, 3, 4)) >= 0.0).to(dtype=obs.dtype) if v > 1 else None
            vis = self._encode_images(obs.flatten(0, 1)).view(b, v, self.cfg.tokens_per_view, self.cfg.projection_dim)
            if aux_valid is not None:
                vis = torch.cat([vis[:, :1], vis[:, 1:] * aux_valid.unsqueeze(-1).unsqueeze(-1)], dim=1)

            lang = self.lang_embeds.index_select(0, prompt_slot_ids.to(torch.int64))
            merged = torch.cat([vis[:, 0], lang], dim=1)
            enc = self.layernorm_embedding(merged + self.embed_positions(self.enc_pos_ids).unsqueeze(0))
            if self.cfg.aux_seq_len > 0:
                aux = vis[:, 1:].reshape(b, self.cfg.aux_seq_len, self.cfg.projection_dim)
            else:
                aux = enc.new_empty((b, 0, self.cfg.projection_dim))
        else:
            enc = obs_or_hidden[:, : self.cfg.vlm_seq_len, :]
            aux = obs_or_hidden[:, self.cfg.vlm_seq_len :, :]

        for layer in self.encoder_layers:
            enc = layer(enc)

        return torch.cat([enc, aux], dim=1) if aux.size(1) > 0 else enc

    def forward(self, obs_or_hidden: torch.Tensor, ctx: SlowCaptureContext) -> torch.Tensor:
        b = obs_or_hidden.size(0)
        probe_mode = bool(ctx._probe_mode)
        slot_ids = (
            self._resolve_prompt_slot_ids(b, obs_or_hidden.device, ctx)
            if self.is_first_stage
            else None
        )
        if ctx.seq_lens is None and not probe_mode and self.is_first_stage:
            assert slot_ids is not None
            ctx.seq_lens = self.stream_seq_lens_gpu.index_select(0, slot_ids)
        x = self.encode_vl_hidden(obs_or_hidden, prompt_slot_ids=slot_ids)
        if self.is_last_stage:
            ctx.write_hidden_state(x)
        return x

    def split_pipeline(self, stage_devices: Sequence[int]) -> List[nn.Module]:
        p_count = len(stage_devices)
        if p_count == 1:
            dev0 = torch.device(f"cuda:{int(stage_devices[0])}")
            for param in self.parameters():
                if param.is_floating_point() and param.dtype != torch.bfloat16:
                    param.data = param.data.to(dtype=torch.bfloat16)
            return [self.to(device=dev0)]
        if not (self.is_first_stage and self.is_last_stage):
            raise RuntimeError("split_pipeline requires a full unsplit XVLASlowBackbone")
        total_layers = len(self.encoder_layers)
        if p_count > total_layers:
            raise ValueError(f"Cannot split {total_layers} Florence-2 encoder layers across {p_count} stages")

        stages: List[nn.Module] = []
        for p in range(p_count):
            lo = (p * total_layers) // p_count
            hi = ((p + 1) * total_layers) // p_count
            dev = torch.device(f"cuda:{int(stage_devices[p])}")
            stg = XVLASlowStage(
                self.cfg,
                layer_start=lo,
                layer_end=hi,
                is_first_stage=(p == 0),
                is_last_stage=(p == p_count - 1),
                device=dev,
            )
            with torch.no_grad():
                if p == 0:
                    assert (
                        stg.vision_tower is not None
                        and self.vision_tower is not None
                        and stg.row_embeddings is not None
                        and self.row_embeddings is not None
                        and stg.column_embeddings is not None
                        and self.column_embeddings is not None
                        and stg.visual_temporal_pos is not None
                        and self.visual_temporal_pos is not None
                        and stg.image_projection is not None
                        and self.image_projection is not None
                        and stg.image_proj_norm is not None
                        and self.image_proj_norm is not None
                        and stg.embed_positions is not None
                        and self.embed_positions is not None
                        and stg.layernorm_embedding is not None
                        and self.layernorm_embedding is not None
                    )
                    stg._copy_prompt_ring_from(self, dev)
                    stg.vision_tower.load_state_dict(self.vision_tower.state_dict())
                    stg.row_embeddings.load_state_dict(self.row_embeddings.state_dict())
                    stg.column_embeddings.load_state_dict(self.column_embeddings.state_dict())
                    stg.visual_temporal_pos.copy_(self.visual_temporal_pos.to(device=dev))
                    stg.image_projection.copy_(self.image_projection.to(device=dev))
                    stg.image_proj_norm.load_state_dict(self.image_proj_norm.state_dict())
                    stg.embed_positions.load_state_dict(self.embed_positions.state_dict())
                    stg.layernorm_embedding.load_state_dict(self.layernorm_embedding.state_dict())
                    stg.img_mean.copy_(self.img_mean.to(device=dev))
                    stg.img_std.copy_(self.img_std.to(device=dev))
                    stg._embed_weight_cpu = self._embed_weight_cpu
                    stg._checkpoint_dir = self._checkpoint_dir
                    stg._tokenizer = self._tokenizer
                for idx_local in range(hi - lo):
                    stg.encoder_layers[idx_local].load_state_dict(self.encoder_layers[lo + idx_local].state_dict())
            stages.append(stg)
        return stages


XVLASlowBackbone = XVLASlowStage


class DomainAwareLinear(nn.Module):
    """Per-domain embedding-backed linear projection used in X-VLA's SoftPromptedTransformer."""

    def __init__(self, input_size: int, output_size: int, num_domains: int, *, device: torch.device) -> None:
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.fc = nn.Embedding(num_domains, output_size * input_size, device=device, dtype=torch.bfloat16)
        self.bias = nn.Embedding(num_domains, output_size, device=device, dtype=torch.bfloat16)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("fc", self.fc)
        binder.sub("bias", self.bias)

    def forward(self, x: torch.Tensor, domain_ids: torch.Tensor) -> torch.Tensor:
        b = domain_ids.size(0)
        w = self.fc(domain_ids).view(b, self.input_size, self.output_size)
        bias = self.bias(domain_ids).view(b, 1, self.output_size)
        return torch.bmm(x, w) + bias


class XVLATransformerBlock(nn.Module):
    """Pre-LN Transformer block with GELU(tanh) MLP for X-VLA's SoftPromptedTransformer."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float,
        *,
        use_fp8: bool,
        device: torch.device,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})")
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        mlp_dim = int(hidden_size * mlp_ratio)

        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-5, device=device, dtype=torch.bfloat16)
        self.qkv = FP8Linear(hidden_size, hidden_size * 3, bias=True, use_fp8=use_fp8, device=device)
        self.proj = FP8Linear(hidden_size, hidden_size, bias=True, use_fp8=use_fp8, device=device)

        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-5, device=device, dtype=torch.bfloat16)
        self.fc1 = FP8Linear(hidden_size, mlp_dim, bias=True, use_fp8=use_fp8, device=device)
        self.fc2 = FP8Linear(mlp_dim, hidden_size, bias=True, use_fp8=use_fp8, device=device)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("norm1", self.norm1)
        binder.sub("attn.qkv", self.qkv)
        binder.sub("attn.proj", self.proj)
        binder.sub("norm2", self.norm2)
        binder.sub("mlp.fc1", self.fc1)
        binder.sub("mlp.fc2", self.fc2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, h = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(b, s, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, s, h)
        x = x + self.proj(attn)
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))


class XVLAFastHead(FastHead):
    """System-1 SoftPromptedTransformer iterative x0-denoising head for X-VLA."""

    def __init__(self, cfg: XVLAConfig, *, device: Union[str, torch.device] = "cuda:0") -> None:
        super().__init__()
        dev = torch.device(device)
        validate_fast_precision(cfg.fast_precision)
        self.cfg = cfg
        self.action_dim = cfg.action_dim
        self.model_action_dim = cfg.model_action_dim
        self.chunk_size = cfg.chunk_size
        self.model_chunk_size = cfg.effective_model_chunk_size
        self.obs_shape = (max(1, cfg.proprio_dim),)
        self.fast_obs_is_noise = False
        self.rtc_conditioning_supported = bool(cfg.rtc_conditioning_supported)
        self.num_steps = int(cfg.num_inference_steps)
        self.max_q_len = max(64, self.model_chunk_size + cfg.channel_seq_len + cfg.len_soft_prompts)
        self.max_q_heads = cfg.num_heads

        use_fp8 = cfg.fast_precision == "fp8"
        mm_dim = cfg.projection_dim
        hid = cfg.hidden_size

        self.blocks = nn.ModuleList(
            [
                XVLATransformerBlock(hid, cfg.num_heads, cfg.mlp_ratio, use_fp8=use_fp8, device=dev)
                for _ in range(cfg.depth)
            ]
        )
        if cfg.use_hetero_proj:
            self.vlm_proj: nn.Module = DomainAwareLinear(mm_dim, hid, cfg.num_domains, device=dev)
            self.aux_visual_proj: Optional[nn.Module] = (
                DomainAwareLinear(mm_dim, hid, cfg.num_domains, device=dev) if cfg.aux_seq_len > 0 else None
            )
        else:
            self.vlm_proj = nn.Linear(mm_dim, hid, bias=True, device=dev, dtype=torch.bfloat16)
            self.aux_visual_proj = (
                nn.Linear(mm_dim, hid, bias=True, device=dev, dtype=torch.bfloat16) if cfg.aux_seq_len > 0 else None
            )

        self.pos_emb = nn.Parameter(
            torch.zeros((1, cfg.max_len_seq, hid), dtype=torch.bfloat16, device=dev),
            requires_grad=False,
        )
        self.norm = nn.LayerNorm(hid, eps=1e-5, device=dev, dtype=torch.bfloat16)
        self.action_encoder = DomainAwareLinear(
            self.model_action_dim + cfg.proprio_dim + cfg.dim_time,
            hid,
            cfg.num_domains,
            device=dev,
        )
        self.action_decoder = DomainAwareLinear(hid, self.model_action_dim, cfg.num_domains, device=dev)
        self.soft_prompt_hub: Optional[nn.Embedding] = (
            nn.Embedding(cfg.num_domains, cfg.len_soft_prompts * hid, device=dev, dtype=torch.bfloat16)
            if cfg.len_soft_prompts > 0
            else None
        )

        half = cfg.dim_time // 2
        t_vals = torch.arange(self.num_steps, 0, -1, dtype=torch.float32, device=dev) / float(self.num_steps)
        if half > 0:
            freqs = torch.exp(-math.log(100.0) * torch.arange(0, half, dtype=torch.float32, device=dev) / float(half))
            angles = t_vals[:, None] * freqs[None, :]
            t_emb = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        else:
            t_emb = torch.empty((self.num_steps, 0), dtype=torch.float32, device=dev)
        if cfg.dim_time % 2 == 1:
            t_emb = torch.cat([t_emb, torch.zeros((self.num_steps, 1), dtype=torch.float32, device=dev)], dim=-1)
        self.register_buffer("step_t_vals", t_vals)
        self.register_buffer(
            "step_time_tokens",
            t_emb.to(dtype=torch.bfloat16)
            .unsqueeze(1)
            .unsqueeze(2)
            .expand(-1, 1, self.model_chunk_size, -1)
            .contiguous(),
        )

        g_idx = cfg.gripper_indices
        if g_idx:
            act_mask = torch.ones(self.model_action_dim, dtype=torch.float32, device=dev)
            g_mask = torch.zeros(self.model_action_dim, dtype=torch.bool, device=dev)
            for gi in g_idx:
                act_mask[gi] = 0.0
                g_mask[gi] = True
            self.register_buffer("action_zero_mask", act_mask)
            self.register_buffer("gripper_sigmoid_mask", g_mask.view(1, 1, self.model_action_dim))
            if cfg.proprio_dim > 0:
                prop_mask = torch.ones(cfg.proprio_dim, dtype=torch.float32, device=dev)
                for gi in g_idx:
                    if gi < cfg.proprio_dim:
                        prop_mask[gi] = 0.0
                self.register_buffer("proprio_zero_mask", prop_mask)
            else:
                self.proprio_zero_mask: Optional[torch.Tensor] = None
        else:
            self.action_zero_mask: Optional[torch.Tensor] = None
            self.proprio_zero_mask = None
            self.gripper_sigmoid_mask: Optional[torch.Tensor] = None

        self.register_buffer("domain_id_buf", torch.tensor([int(cfg.domain_id)], dtype=torch.long, device=dev))

        gen = torch.Generator().manual_seed(202615)
        init_noise = torch.randn((1, self.model_chunk_size, self.model_action_dim), generator=gen, dtype=torch.float32)
        self.register_buffer("base_noise", init_noise.to(device=dev))
        self.requires_grad_(False)

    @torch.no_grad()
    def set_domain_id(self, domain_id: int) -> None:
        did = int(domain_id)
        if not (0 <= did < self.cfg.num_domains):
            raise ValueError(f"domain_id {did} out of range [0, {self.cfg.num_domains})")
        self.domain_id_buf.fill_(did)
        if self.domain_id_buf.is_cuda:
            torch.cuda.current_stream(self.domain_id_buf.device).synchronize()

    @torch.no_grad()
    def set_noise(self, noise: torch.Tensor) -> None:
        if noise.ndim == 2:
            noise = noise.unsqueeze(0)
        exp = (1, self.model_chunk_size, self.model_action_dim)
        if tuple(noise.shape) != exp:
            raise ValueError(f"Expected noise shape {exp} or {exp[1:]}, got {tuple(noise.shape)}")
        self.base_noise.copy_(noise.to(device=self.base_noise.device, dtype=torch.float32))
        if self.base_noise.is_cuda:
            torch.cuda.current_stream(self.base_noise.device).synchronize()

    def bind_weights(self, binder: WeightBinder) -> None:
        for idx, blk in enumerate(self.blocks):
            binder.sub(f"transformer.blocks.{idx}", blk)
        binder.sub("transformer.vlm_proj", self.vlm_proj)
        if self.aux_visual_proj is not None:
            binder.sub("transformer.aux_visual_proj", self.aux_visual_proj)
        binder.param("transformer.pos_emb", self.pos_emb)
        binder.sub("transformer.norm", self.norm)
        binder.sub("transformer.action_encoder", self.action_encoder)
        binder.sub("transformer.action_decoder", self.action_decoder)
        if self.soft_prompt_hub is not None:
            binder.sub("transformer.soft_prompt_hub", self.soft_prompt_hub)

    def validate_channel(self, channel: TemporalChannel) -> None:
        if channel.mode != "hidden":
            raise ValueError(f"XVLAFastHead requires TemporalChannel(mode='hidden'), got {channel.mode!r}")
        if channel.feature_dim != self.cfg.projection_dim:
            raise ValueError(
                f"XVLAFastHead expects hidden_dim={self.cfg.projection_dim}, got {channel.feature_dim}"
            )
        if channel.max_seq_len != self.cfg.channel_seq_len:
            raise ValueError(
                f"XVLAFastHead expects channel seq_len={self.cfg.channel_seq_len}, got {channel.max_seq_len}"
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
        b = 4
        p_len = min(8, max(0, self.chunk_size - 1)) if self.rtc_conditioning_supported else 0

        def _cal_pass() -> None:
            dummy_obs = torch.randn((b, self.obs_shape[0]), dtype=torch.bfloat16, device=device) * 0.2
            if sample_hidden is not None:
                reps = (b + sample_hidden.size(0) - 1) // sample_hidden.size(0)
                dummy_vl = sample_hidden.repeat(reps, 1, 1)[:b].to(device=device, dtype=torch.bfloat16).contiguous()
            else:
                dummy_vl = (
                    torch.randn((b, channel.max_seq_len, channel.feature_dim), dtype=torch.bfloat16, device=device)
                    * 0.5
                )
            empty_pref = torch.zeros((b, 0, self.action_dim), dtype=torch.bfloat16, device=device)
            self._denoise_actions(dummy_obs, dummy_vl, empty_pref, state=None)
            if p_len > 0:
                rtc_pref = torch.randn((b, p_len, self.action_dim), dtype=torch.bfloat16, device=device) * 0.3
                self._denoise_actions(dummy_obs, dummy_vl, rtc_pref, state=None)

        calibrate_fp8_submodules(self, _cal_pass)

    def _prepare_static_context(self, vl_embs: torch.Tensor, domain_ids: torch.Tensor) -> torch.Tensor:
        b = vl_embs.size(0)
        vlm_f = vl_embs[:, : self.cfg.vlm_seq_len, :]
        aux_f = vl_embs[:, self.cfg.vlm_seq_len :, :]
        if self.cfg.use_hetero_proj:
            assert isinstance(self.vlm_proj, DomainAwareLinear)
            parts = [self.vlm_proj(vlm_f, domain_ids)]
            if self.aux_visual_proj is not None:
                assert isinstance(self.aux_visual_proj, DomainAwareLinear)
                parts.append(self.aux_visual_proj(aux_f, domain_ids))
        else:
            parts = [self.vlm_proj(vlm_f)]
            if self.aux_visual_proj is not None:
                parts.append(self.aux_visual_proj(aux_f))
        ctx_tok = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        seq_end = self.model_chunk_size + ctx_tok.size(1)
        ctx_tok = ctx_tok + self.pos_emb[:, self.model_chunk_size : seq_end, :]
        if self.soft_prompt_hub is not None:
            soft = self.soft_prompt_hub(domain_ids).view(b, self.cfg.len_soft_prompts, self.cfg.hidden_size)
            ctx_tok = torch.cat([ctx_tok, soft], dim=1)
        return ctx_tok

    def _denoise_actions(
        self,
        fast_obs: torch.Tensor,
        vl_embs: torch.Tensor,
        frozen_prefix: Optional[torch.Tensor],
        *,
        state: Optional[SemanticStateView],
    ) -> torch.Tensor:
        b = fast_obs.size(0)
        dom = self.domain_id_buf.expand(b)

        ctx_tok = self._prepare_static_context(vl_embs, dom)
        act_pos = self.pos_emb[:, : self.model_chunk_size, :]

        proprio_tok: Optional[torch.Tensor] = None
        if self.cfg.proprio_dim > 0:
            proprio_f32 = (
                fast_obs[:, : self.cfg.proprio_dim].float()
                if self.cfg.use_proprio
                else torch.zeros((b, self.cfg.proprio_dim), dtype=torch.float32, device=fast_obs.device)
            )
            if self.proprio_zero_mask is not None:
                proprio_f32 = proprio_f32 * self.proprio_zero_mask.unsqueeze(0)
            proprio_tok = proprio_f32.to(dtype=torch.bfloat16).unsqueeze(1).expand(b, self.model_chunk_size, -1)

        x1 = self.base_noise.expand(b, -1, -1)
        action = torch.zeros_like(x1)

        p_len = frozen_prefix.size(1) if frozen_prefix is not None else 0
        pref_f32 = frozen_prefix.float() if (frozen_prefix is not None and p_len > 0) else None
        act_d = self.action_dim

        for step_idx in range(self.num_steps):
            if pref_f32 is not None and step_idx > 0:
                spliced = pref_f32
                if state is not None:
                    spliced = state.splice_prefix(action[:, :p_len, :act_d], spliced)
                head_chunk = (
                    torch.cat([spliced, action[:, :p_len, act_d:]], dim=-1)
                    if action.size(-1) > act_d
                    else spliced
                )
                action = torch.cat([head_chunk, action[:, p_len:, :]], dim=1) if action.size(1) > p_len else head_chunk

            t_val = self.step_t_vals[step_idx]
            x_t = x1 * t_val + action * (1.0 - t_val)
            if self.action_zero_mask is not None:
                x_t = x_t * self.action_zero_mask.view(1, 1, -1)

            t_tok = self.step_time_tokens[step_idx].expand(b, -1, -1)
            act_in = (
                torch.cat([x_t.to(dtype=torch.bfloat16), proprio_tok, t_tok], dim=-1)
                if proprio_tok is not None
                else torch.cat([x_t.to(dtype=torch.bfloat16), t_tok], dim=-1)
            )
            x_act = self.action_encoder(act_in, dom) + act_pos
            x = torch.cat([x_act, ctx_tok], dim=1)
            for blk in self.blocks:
                x = blk(x)
            action = self.action_decoder(self.norm(x[:, : self.model_chunk_size, :]), dom).float()

        if self.gripper_sigmoid_mask is not None:
            action = torch.where(self.gripper_sigmoid_mask, torch.sigmoid(action), action)
        if pref_f32 is not None:
            spliced = state.splice_prefix(action[:, :p_len, :act_d], pref_f32) if state is not None else pref_f32
            head_chunk = (
                torch.cat([spliced, action[:, :p_len, act_d:]], dim=-1)
                if action.size(-1) > act_d
                else spliced
            )
            action = torch.cat([head_chunk, action[:, p_len:, :]], dim=1) if action.size(1) > p_len else head_chunk
        return action[:, : self.chunk_size, :act_d].to(dtype=torch.bfloat16)

    def forward(
        self,
        fast_obs: torch.Tensor,
        state: SemanticStateView,
        frozen_prefix: torch.Tensor,
    ) -> torch.Tensor:
        if fast_obs.ndim < 1:
            raise ValueError(f"XVLAFastHead expects batched fast_obs, got {tuple(fast_obs.shape)}")
        exp_shape = (fast_obs.size(0), *self.obs_shape)
        if fast_obs.shape != exp_shape:
            raise ValueError(f"XVLAFastHead expects fast_obs of shape {exp_shape}, got {tuple(fast_obs.shape)}")
        vl_embs, _delta_sec = state.read_hidden()
        return self._denoise_actions(fast_obs, vl_embs, frozen_prefix, state=state)


def build_xvla(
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
    emb_tag = model_kwargs.pop("embodiment_tag", None)
    ckpt_keys = (
        set(weights.keys())
        if weights is not None
        else (peek_checkpoint_keys(checkpoint_dir, strict=False) or set())
    )
    hf_florence = any(
        ("multi_modal_projector." in k)
        or ("vision_tower.convs.0.conv." in k)
        or ("language_model.encoder." in k)
        for k in ckpt_keys
    )
    if hf_florence and "hf_florence_layout" not in model_kwargs:
        model_kwargs["hf_florence_layout"] = True
    cfg = XVLAConfig.from_dict(
        config,
        checkpoint_dir=checkpoint_dir,
        embodiment_tag=str(emb_tag) if emb_tag is not None else None,
        fast_precision=fast_precision,
        **model_kwargs,
    )
    ign_keys: Tuple[str, ...] = ("vlm.language_model.final_logits_bias",)
    ign_prefixes: Tuple[str, ...] = (
        "vlm.language_model.model.decoder.",
        "vlm.language_model.decoder.",
        "vlm.language_model.lm_head.",
        "vlm.vision_tower.head.",
        "vlm.vision_tower.norms.",
    )
    if cfg.aux_seq_len == 0:
        ign_prefixes = (*ign_prefixes, "transformer.aux_visual_proj.")

    return build_dual_system(
        num_slow_layers=cfg.encoder_layers,
        make_slow_stage=lambda lo, hi, is_first, is_last, dev: XVLASlowStage(
            cfg,
            layer_start=lo,
            layer_end=hi,
            is_first_stage=is_first,
            is_last_stage=is_last,
            device=dev,
        ),
        make_fast_head=lambda dev, _init_w: XVLAFastHead(cfg, device=dev),
        checkpoint_dir=checkpoint_dir,
        weights=weights,
        strict_weights=strict_weights,
        slow_devices=slow_devices,
        fast_devices=fast_devices,
        fast_precision=fast_precision,
        prompt=prompt,
        calibration_obs=calibration_obs,
        model_name="X-VLA Florence-2",
        ignore_weight_keys=ign_keys,
        ignore_weight_prefixes=ign_prefixes,
    )
