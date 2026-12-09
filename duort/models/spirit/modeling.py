"""Native DuoRT System-2 / System-1 implementation of Spirit-v1.8 (Qwen3-VL-4B + shared-KV MoT DiT)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...channel import SemanticStateView, SlowCaptureContext, TemporalChannel, mark_sliceable
from ..base import (
    DualSystemDeployment,
    FlowFastHead,
    SlowBackbone,
    build_dual_system,
    validate_fast_precision,
)
from ..hub import WeightBinder, load_hf_tokenizer, peek_checkpoint_keys
from ..layers import (
    FP8Linear,
    Qwen3VLVisionBlock,
    Qwen3VLVisionPatchMerger,
    RMSNorm,
    apply_rope_cos_sin,
    calibrate_fp8_submodules,
    merge_attention_lse,
    require_fp8_device,
    suffix_self_attention_with_lse,
)
from .config import (
    SpiritConfig,
    _SPIRIT_SYSTEM_PROMPT,
    discretize_spirit_state_text,
)

_SPIRIT_BASE_IGNORED_KEYS: Tuple[str, ...] = (
    "normalize_inputs.buffer_observation_state.min",
    "normalize_inputs.buffer_observation_state.max",
    "normalize_targets.buffer_action.min",
    "normalize_targets.buffer_action.max",
    "unnormalize_outputs.buffer_action.min",
    "unnormalize_outputs.buffer_action.max",
    "state_norm.min",
    "state_norm.max",
    "action_norm.min",
    "action_norm.max",
)

_QWEN3_VL_TOKENIZER_FALLBACK_REPO = "Qwen/Qwen3-VL-4B-Instruct"


class _F32Linear(nn.Module):
    """Buffer-backed float32 linear projection so deploy_modules() preserves FP32 boundary precision."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        w = torch.empty((self.out_features, self.in_features), dtype=torch.float32, device=device)
        nn.init.normal_(w, mean=0.0, std=0.02)
        self.register_buffer("weight", w)
        if bias:
            self.register_buffer("bias", torch.zeros((self.out_features,), dtype=torch.float32, device=device))
        else:
            self.register_buffer("bias", None)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> "_F32Linear":
        super()._apply(fn, recurse=recurse)
        if self.weight.dtype != torch.float32:
            self.weight = self.weight.to(dtype=torch.float32)
        if self.bias is not None and self.bias.dtype != torch.float32:
            self.bias = self.bias.to(dtype=torch.float32)
        return self

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.param("weight", self.weight)
        if self.bias is not None:
            binder.param("bias", self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.float(), self.weight, self.bias)


def _diffusers_timestep_sinusoid(
    timesteps: torch.Tensor,
    num_channels: int = 256,
    *,
    max_period: float = 10000.0,
) -> torch.Tensor:
    """Exact match to ``diffusers.models.embeddings.Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=1)``."""
    half = num_channels // 2
    exponent = -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device)
    exponent = exponent / float(max(half - 1, 1))
    angles = timesteps.reshape(-1, 1).float() * torch.exp(exponent).unsqueeze(0)
    return torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


def _build_qwen3_vl_mrope_from_pos3d(
    pos_3d: torch.Tensor,
    *,
    head_dim: int,
    rope_theta: float,
    mrope_section: Tuple[int, int, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes Qwen3-VL interleaved 3D MRoPE ``(cos, sin)`` in float32 from ``pos_3d`` ``[3, B, S]``."""
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=pos_3d.device) / float(head_dim))
    )
    freqs = pos_3d.float().unsqueeze(-1) * inv_freq.view(1, 1, 1, -1)
    merged = freqs[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        upper = min(int(mrope_section[axis]) * 3, freqs.size(-1))
        merged[..., offset:upper:3] = freqs[axis, ..., offset:upper:3]
    angles = torch.cat([merged, merged], dim=-1)
    return torch.cos(angles), torch.sin(angles)


class SpiritMultiResVisionTower(nn.Module):
    """Multi-camera Qwen3-VL vision encoder supporting uniform or mixed rectangular camera grids."""

    def __init__(self, cfg: SpiritConfig, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.hidden_size = cfg.vision_width
        self.out_hidden_size = cfg.vlm_width
        self.patch_size = cfg.patch_size
        self.spatial_merge_size = cfg.spatial_merge_size
        self.temporal_patch_size = cfg.temporal_patch_size
        self.deepstack_visual_indexes = cfg.deepstack_visual_indexes

        side = int(math.isqrt(cfg.num_vision_pos_embeds))
        if side * side != cfg.num_vision_pos_embeds:
            raise ValueError(f"num_vision_pos_embeds ({cfg.num_vision_pos_embeds}) must be a square")

        in_patch_dim = 3 * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size
        self.patch_embed = mark_sliceable(
            nn.Linear(in_patch_dim, cfg.vision_width, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.pos_embed = nn.Embedding(cfg.num_vision_pos_embeds, cfg.vision_width, device=device, dtype=torch.bfloat16)
        self.blocks = nn.ModuleList(
            [
                mark_sliceable(
                    Qwen3VLVisionBlock(
                        hidden_size=cfg.vision_width,
                        num_heads=cfg.vision_heads,
                        intermediate_size=cfg.vision_mlp_dim,
                        eps=1e-6,
                        device=device,
                    )
                )
                for _ in range(cfg.vision_layers)
            ]
        )
        self.merger = mark_sliceable(
            Qwen3VLVisionPatchMerger(
                hidden_size=cfg.vision_width,
                out_hidden_size=cfg.vlm_width,
                spatial_merge_size=cfg.spatial_merge_size,
                use_postshuffle_norm=False,
                eps=1e-6,
                device=device,
            )
        )
        self.deepstack_mergers = nn.ModuleList(
            [
                mark_sliceable(
                    Qwen3VLVisionPatchMerger(
                        hidden_size=cfg.vision_width,
                        out_hidden_size=cfg.vlm_width,
                        spatial_merge_size=cfg.spatial_merge_size,
                        use_postshuffle_norm=True,
                        eps=1e-6,
                        device=device,
                    )
                )
                for _ in cfg.deepstack_visual_indexes
            ]
        )

        groups: Dict[Tuple[int, int], List[int]] = {}
        for cam_i, hw in enumerate(cfg.proc_camera_sizes):
            groups.setdefault(hw, []).append(cam_i)
        self._res_groups: List[Tuple[Tuple[int, int], Tuple[int, ...], int]] = []
        head_dim = cfg.vision_width // cfg.vision_heads
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / float(spatial_dim)))
        m = cfg.spatial_merge_size

        def _bilinear_axis(idx: torch.Tensor, length: int) -> Tuple[torch.Tensor, torch.Tensor]:
            src = idx.float() * float(side - 1) / float(max(length - 1, 1))
            fl = torch.floor(src)
            offs = torch.tensor([0, 1], dtype=torch.long)
            taps = (fl.long().unsqueeze(1) + offs.unsqueeze(0)).clamp(0, side - 1)
            wts = (1.0 - (src.unsqueeze(1) - fl.unsqueeze(1) - offs.float().unsqueeze(0)).abs()).clamp(min=0.0)
            return taps, wts

        for g_idx, (hw, cam_indices) in enumerate(groups.items()):
            gh, gw = hw[0] // cfg.patch_size, hw[1] // cfg.patch_size
            hpos, wpos = torch.meshgrid(
                torch.arange(gh, dtype=torch.long),
                torch.arange(gw, dtype=torch.long),
                indexing="ij",
            )
            row = hpos.reshape(gh // m, m, gw // m, m).transpose(1, 2).flatten()
            col = wpos.reshape(gh // m, m, gw // m, m).transpose(1, 2).flatten()
            h_taps, h_wts = _bilinear_axis(row, gh)
            w_taps, w_wts = _bilinear_axis(col, gw)
            interp_idx = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4)
            interp_wts = (h_wts[:, :, None] * w_wts[:, None, :]).reshape(-1, 4)
            freq_hw = torch.cat([row.float().unsqueeze(-1) * inv_freq, col.float().unsqueeze(-1) * inv_freq], dim=-1)
            angles = torch.cat([freq_hw, freq_hw], dim=-1)

            self.register_buffer(f"interp_idx_{g_idx}", interp_idx.to(device=device), persistent=False)
            self.register_buffer(f"interp_wts_{g_idx}", interp_wts.to(device=device), persistent=False)
            self.register_buffer(f"rot_cos_{g_idx}", torch.cos(angles).to(device=device), persistent=False)
            self.register_buffer(f"rot_sin_{g_idx}", torch.sin(angles).to(device=device), persistent=False)
            self._res_groups.append((hw, tuple(cam_indices), g_idx))

        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.param(
            "patch_embed.proj.weight",
            self.patch_embed.weight,
            transform=lambda w: w.reshape(self.hidden_size, -1) if w.ndim > 2 and w.size(0) == self.hidden_size else w,
        )
        binder.param("patch_embed.proj.bias", self.patch_embed.bias)
        binder.sub("pos_embed", self.pos_embed)
        for idx, blk in enumerate(self.blocks):
            binder.sub(f"blocks.{idx}", blk)
        binder.sub("merger", self.merger)
        for idx, dsm in enumerate(self.deepstack_mergers):
            binder.sub(f"deepstack_merger_list.{idx}", dsm)

    def forward(self, canvas: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Encodes ``[B, Cams, 3, max_H, max_W]`` -> ``([B, total_vis_tokens, D_vlm], deepstack_list)``."""
        if canvas.dtype == torch.uint8:
            canvas_bf16 = canvas.to(dtype=torch.bfloat16) * (1.0 / 255.0)
        else:
            canvas_bf16 = canvas.to(dtype=torch.bfloat16)
        bsz = canvas_bf16.size(0)
        p = self.patch_size
        m = self.spatial_merge_size
        t_p = self.temporal_patch_size
        ds_map = {layer_i: ds_i for ds_i, layer_i in enumerate(self.deepstack_visual_indexes)}

        per_cam_merged: List[Optional[torch.Tensor]] = [None] * self.cfg.num_cameras
        per_cam_ds: List[List[Optional[torch.Tensor]]] = [
            [None] * self.cfg.num_cameras for _ in self.deepstack_visual_indexes
        ]

        for (ph, pw), cam_indices, g_idx in self._res_groups:
            n_c = len(cam_indices)
            gh, gw = ph // p, pw // p
            merged_tokens = (gh // m) * (gw // m)
            if n_c == self.cfg.num_cameras and ph == canvas_bf16.size(3) and pw == canvas_bf16.size(4):
                sub = canvas_bf16
            else:
                sub = torch.stack([canvas_bf16[:, ci, :, :ph, :pw] for ci in cam_indices], dim=1)
            sub = sub * 2.0 - 1.0
            flat_patches = (
                sub.reshape(bsz * n_c, 3, gh // m, m, p, gw // m, m, p)
                .permute(0, 2, 5, 3, 6, 1, 4, 7)
                .unsqueeze(6)
                .expand(-1, -1, -1, -1, -1, -1, t_p, -1, -1)
                .reshape(bsz * n_c, gh * gw, 3 * t_p * p * p)
            )
            interp_idx = getattr(self, f"interp_idx_{g_idx}")
            interp_wts = getattr(self, f"interp_wts_{g_idx}")
            rot_cos = getattr(self, f"rot_cos_{g_idx}")
            rot_sin = getattr(self, f"rot_sin_{g_idx}")

            pos = (self.pos_embed(interp_idx) * interp_wts.unsqueeze(-1)).sum(dim=1).to(flat_patches.dtype)
            x = self.patch_embed(flat_patches) + pos.unsqueeze(0)
            for b_i, blk in enumerate(self.blocks):
                x = blk(x, rot_cos, rot_sin)
                ds_i = ds_map.get(b_i)
                if ds_i is not None:
                    ds_out = self.deepstack_mergers[ds_i](x).view(bsz, n_c, merged_tokens, self.out_hidden_size)
                    for local_c, ci in enumerate(cam_indices):
                        per_cam_ds[ds_i][ci] = ds_out[:, local_c]

            m_out = self.merger(x).view(bsz, n_c, merged_tokens, self.out_hidden_size)
            for local_c, ci in enumerate(cam_indices):
                per_cam_merged[ci] = m_out[:, local_c]

        vis_concat = torch.cat([t for t in per_cam_merged if t is not None], dim=1)
        ds_concat = [
            torch.cat([t for t in ds_row if t is not None], dim=1)
            for ds_row in per_cam_ds
        ]
        return vis_concat, ds_concat


class _SpiritQwen3VLLayer(nn.Module):
    """Single causal Qwen3-VL decoder layer producing ``(hidden, k_post_rope, v)``."""

    def __init__(self, cfg: SpiritConfig, device: torch.device) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        self.input_layernorm = RMSNorm(cfg.vlm_width, eps=cfg.rms_norm_eps, device=device)
        self.q_proj = mark_sliceable(
            nn.Linear(cfg.vlm_width, q_dim, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.k_proj = mark_sliceable(
            nn.Linear(cfg.vlm_width, kv_dim, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.v_proj = mark_sliceable(
            nn.Linear(cfg.vlm_width, kv_dim, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.o_proj = mark_sliceable(
            nn.Linear(q_dim, cfg.vlm_width, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps, device=device)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps, device=device)

        self.post_attention_layernorm = RMSNorm(cfg.vlm_width, eps=cfg.rms_norm_eps, device=device)
        self.gate_proj = mark_sliceable(
            nn.Linear(cfg.vlm_width, cfg.vlm_mlp_dim, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.up_proj = mark_sliceable(
            nn.Linear(cfg.vlm_width, cfg.vlm_mlp_dim, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.down_proj = mark_sliceable(
            nn.Linear(cfg.vlm_mlp_dim, cfg.vlm_width, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("input_layernorm", self.input_layernorm)
        binder.sub("self_attn.q_norm", self.q_norm)
        binder.sub("self_attn.k_norm", self.k_norm)
        binder.sub("self_attn.q_proj", self.q_proj)
        binder.sub("self_attn.k_proj", self.k_proj)
        binder.sub("self_attn.v_proj", self.v_proj)
        binder.sub("self_attn.o_proj", self.o_proj)
        binder.sub("post_attention_layernorm", self.post_attention_layernorm)
        binder.sub("mlp.gate_proj", self.gate_proj)
        binder.sub("mlp.up_proj", self.up_proj)
        binder.sub("mlp.down_proj", self.down_proj)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_norm(self.q_proj(h).view(bsz, seq_len, self.num_heads, self.head_dim))
        k = self.k_norm(self.k_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim))
        v = self.v_proj(h).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        q = apply_rope_cos_sin(q, rope_cos, rope_sin)
        k = apply_rope_cos_sin(k, rope_cos, rope_sin)

        groups = self.num_heads // self.num_kv_heads
        k_exp = k.transpose(1, 2).repeat_interleave(groups, dim=1)
        v_exp = v.transpose(1, 2).repeat_interleave(groups, dim=1)
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k_exp, v_exp, is_causal=True).transpose(1, 2)
        x = x + self.o_proj(attn.reshape(bsz, seq_len, self.num_heads * self.head_dim))
        h2 = self.post_attention_layernorm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x, k, v


def _load_spirit_fast_tokenizer(checkpoint_dir: Optional[Path], cfg: SpiritConfig) -> Any:
    tok = None
    if checkpoint_dir is not None:
        for cand in (checkpoint_dir / "assets", checkpoint_dir):
            if (cand / "tokenizer.json").is_file():
                tok = load_hf_tokenizer(_QWEN3_VL_TOKENIZER_FALLBACK_REPO, checkpoint_dir=cand)
                break
    if tok is None:
        if cfg.vocab_size <= 151655:
            return None
        assets = (checkpoint_dir / "assets") if checkpoint_dir is not None else None
        tok = load_hf_tokenizer(
            _QWEN3_VL_TOKENIZER_FALLBACK_REPO,
            checkpoint_dir=assets if (assets is not None and assets.is_dir()) else checkpoint_dir,
        )
    if tok is not None and hasattr(tok, "no_padding"):
        tok.no_padding()
    return tok


def _format_spirit_chat_text(
    cfg: SpiritConfig,
    *,
    task: str,
    state_text: str,
    embodiment: str,
) -> str:
    counts = [cfg.camera_merged_tokens(i) for i in range(cfg.num_cameras)]
    placeholders = " ".join(
        "<|vision_start|>" + ("<|image_pad|>" * n) + "<|vision_end|>"
        for n in counts
    )
    clean_task = task.replace("<image>", "")
    user_prompt = f"{placeholders}\nThe current robot is {embodiment}.\nTask: {clean_task}, State: {state_text};"
    return (
        f"<|im_start|>system\n{_SPIRIT_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<|im_end|>\n"
    )


def _measure_spirit_tail_tokens(
    cfg: SpiritConfig,
    tokenizer: Any,
    *,
    instruction: str,
    embodiment: str = "",
) -> int:
    """Computes worst-case post-vision token count (+16 margin) for ``instruction`` and ``cfg.state_dim``."""
    worst_bin = str(max(1, cfg.state_bins - 1))
    worst_state = " ".join([worst_bin] * max(1, cfg.state_dim))
    if tokenizer is None:
        return len(worst_state) + len(embodiment) + len(instruction) + 48
    full_chat = _format_spirit_chat_text(
        cfg,
        task=instruction,
        state_text=worst_state,
        embodiment=embodiment,
    )
    full_ids = [int(t) for t in tokenizer.encode(full_chat, add_special_tokens=False).ids]
    last_ve = len(full_ids) - 1 - full_ids[::-1].index(cfg.vision_end_token_id)
    prefix_cam_span_tokens = last_ve + 1
    return max(32, len(full_ids) - prefix_cam_span_tokens + 16)


def _compute_spirit_static_layout(
    cfg: SpiritConfig,
    tokenizer: Any,
) -> Tuple[List[int], torch.Tensor, int, int]:
    """Computes static image-token indices, 3D MRoPE positions ``[3, 1, S_max]``, and suffix MRoPE delta."""
    counts = [cfg.camera_merged_tokens(i) for i in range(cfg.num_cameras)]
    if tokenizer is not None:
        dummy_state = " ".join(["128"] * cfg.state_dim)
        probe_chat = _format_spirit_chat_text(
            cfg,
            task="warmup",
            state_text=dummy_state,
            embodiment="",
        )
        probe_ids = [int(t) for t in tokenizer.encode(probe_chat, add_special_tokens=False).ids]
        first_vs = probe_ids.index(cfg.vision_start_token_id)
        last_ve = len(probe_ids) - 1 - probe_ids[::-1].index(cfg.vision_end_token_id)
        img_indices = [i for i, tid in enumerate(probe_ids[: last_ve + 1]) if tid == cfg.image_token_id]
        prefix_cam_span_tokens = last_ve + 1
        vs_positions = [i for i, tid in enumerate(probe_ids[: last_ve + 1]) if tid == cfg.vision_start_token_id]
        ve_positions = [i for i, tid in enumerate(probe_ids[: last_ve + 1]) if tid == cfg.vision_end_token_id]
        header_len = first_vs
        inter_gaps = [
            vs_positions[c + 1] - ve_positions[c] - 1
            for c in range(cfg.num_cameras - 1)
        ]
    else:
        header_len = 14
        inter_gaps = [1] * max(0, cfg.num_cameras - 1)
        img_indices = []
        cursor = header_len
        for c, n in enumerate(counts):
            cursor += 1
            img_indices.extend(range(cursor, cursor + n))
            cursor += n
            cursor += 1
            if c + 1 < cfg.num_cameras:
                cursor += inter_gaps[c]
        prefix_cam_span_tokens = cursor

    if len(img_indices) != cfg.total_visual_tokens:
        raise RuntimeError(
            f"Expected {cfg.total_visual_tokens} image pad tokens in Spirit chat template, got {len(img_indices)}"
        )

    total_seq_len = prefix_cam_span_tokens + cfg.text_slot_capacity
    pos_blocks: List[torch.Tensor] = []
    cur = 0
    if header_len > 0:
        hdr = torch.arange(header_len, dtype=torch.long).view(1, -1).expand(3, -1) + cur
        pos_blocks.append(hdr)
        cur += header_len

    for c in range(cfg.num_cameras):
        pos_blocks.append(torch.full((3, 1), cur, dtype=torch.long))
        cur += 1
        mh, mw = cfg.camera_merged_hw(c)
        t_grid = torch.full((mh, mw), cur, dtype=torch.long)
        h_ax = torch.arange(mh, dtype=torch.long) + cur
        w_ax = torch.arange(mw, dtype=torch.long) + cur
        h_grid, w_grid = torch.meshgrid(h_ax, w_ax, indexing="ij")
        pos_blocks.append(torch.stack([t_grid, h_grid, w_grid], dim=0).reshape(3, -1))
        cur += max(mh, mw)
        pos_blocks.append(torch.full((3, 1), cur, dtype=torch.long))
        cur += 1
        if c + 1 < cfg.num_cameras and inter_gaps[c] > 0:
            gap = torch.arange(inter_gaps[c], dtype=torch.long).view(1, -1).expand(3, -1) + cur
            pos_blocks.append(gap)
            cur += inter_gaps[c]

    mrope_delta = cur - prefix_cam_span_tokens
    tail = torch.arange(cfg.text_slot_capacity, dtype=torch.long).view(1, -1).expand(3, -1) + cur
    pos_blocks.append(tail)
    pos_3d = torch.cat(pos_blocks, dim=1).unsqueeze(1)
    if pos_3d.size(2) != total_seq_len:
        raise AssertionError(f"Expected MRoPE length {total_seq_len}, got {pos_3d.size(2)}")
    return img_indices, pos_3d, total_seq_len, mrope_delta


class SpiritSlowStage(SlowBackbone):
    """System-2 36-layer Qwen3-VL-4B Slow encoder publishing last 18 layers' KV to TemporalChannel."""

    def __init__(
        self,
        cfg: SpiritConfig,
        *,
        checkpoint_dir: Optional[Path] = None,
        layer_start: int = 0,
        layer_end: Optional[int] = None,
        is_first_stage: bool = True,
        is_last_stage: bool = True,
        native_weight_keys: bool = False,
        use_lm_head_as_embed: bool = False,
        device: Union[str, torch.device] = "cuda:0",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.cfg = cfg
        self._checkpoint_dir = checkpoint_dir
        self._native_weight_keys = bool(native_weight_keys)
        self._use_lm_head_as_embed = bool(use_lm_head_as_embed)
        self.layer_start = int(layer_start)
        self.layer_end = cfg.vlm_layers if layer_end is None else int(layer_end)
        self.is_first_stage = bool(is_first_stage)
        self.is_last_stage = bool(is_last_stage)
        self._tokenizer = _load_spirit_fast_tokenizer(checkpoint_dir, cfg) if self.is_first_stage else None

        img_indices, pos_3d, total_seq_len, mrope_delta = _compute_spirit_static_layout(cfg, self._tokenizer)
        self.prefix_seq_len = total_seq_len
        self.mrope_position_delta = mrope_delta

        self.channel = TemporalChannel(
            layers=cfg.expert_layers,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            seq_len=total_seq_len,
            spatial_rope=False,
            relative_time_rope=False,
            mode="kv",
        )
        in_ds = 0 if self.is_first_stage else max(0, len(cfg.deepstack_visual_indexes) - self.layer_start)
        self.obs_shape = (
            (cfg.num_cameras, 3, cfg.max_camera_height, cfg.max_camera_width)
            if self.is_first_stage
            else (total_seq_len + in_ds * cfg.total_visual_tokens, cfg.vlm_width)
        )

        self.vision_tower: Optional[SpiritMultiResVisionTower] = (
            SpiritMultiResVisionTower(cfg, dev) if self.is_first_stage else None
        )
        self.layers = nn.ModuleList(
            [_SpiritQwen3VLLayer(cfg, dev) for _ in range(self.layer_end - self.layer_start)]
        )
        self.final_norm: Optional[RMSNorm] = (
            RMSNorm(cfg.vlm_width, eps=cfg.rms_norm_eps, device=dev) if self.is_last_stage else None
        )

        rope_cos, rope_sin = _build_qwen3_vl_mrope_from_pos3d(
            pos_3d.to(device=dev),
            head_dim=cfg.head_dim,
            rope_theta=cfg.rope_theta,
            mrope_section=cfg.mrope_section,
        )
        self.register_buffer("rope_cos", rope_cos, persistent=False)
        self.register_buffer("rope_sin", rope_sin, persistent=False)
        self.register_buffer("img_token_idx", torch.tensor(img_indices, dtype=torch.long, device=dev), persistent=False)

        if self.is_first_stage:
            self._init_prompt_ring(
                total_seq_len,
                cfg.vlm_width,
                total_seq_len,
                dev,
                state_dim=cfg.state_dim,
            )
        self._embed_weight_cpu: Optional[torch.Tensor] = None
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        q_root = "vlm" if self._native_weight_keys else "model.paligemma_with_expert.qwen.model"
        if self.is_first_stage:
            assert self.vision_tower is not None
            embed_aliases: Tuple[str, ...] = (
                "vlm.language_model.embed_tokens.weight",
                "model.paligemma_with_expert.qwen.model.language_model.embed_tokens.weight",
                "paligemma_with_expert.qwen.model.language_model.embed_tokens.weight",
            )
            if self._use_lm_head_as_embed:
                embed_aliases = embed_aliases + (
                    "model.paligemma_with_expert.qwen.lm_head.weight",
                    "paligemma_with_expert.qwen.lm_head.weight",
                    "vlm.lm_head.weight",
                )
            binder.cpu_tensor(
                f"{q_root}.language_model.embed_tokens.weight",
                lambda w: setattr(self, "_embed_weight_cpu", w),
                dtype=torch.bfloat16,
                expected_dim1=self.cfg.vlm_width,
                aliases=embed_aliases,
            )
            binder.sub(f"{q_root}.visual", self.vision_tower)
        for local_i, layer in enumerate(self.layers):
            idx = self.layer_start + local_i
            if self._native_weight_keys or idx < self.cfg.layer_offset:
                binder.sub(f"{q_root}.language_model.layers.{idx}", layer)
            else:
                binder.sub(f"{q_root}.language_model.layers.{idx}.qwen_joint_layer", layer)
        if self.is_last_stage:
            assert self.final_norm is not None
            binder.sub(f"{q_root}.language_model.norm", self.final_norm)

    def split_pipeline(self, stage_devices: Sequence[Union[int, str, torch.device]]) -> List[nn.Module]:
        p_count = len(stage_devices)
        if p_count < 1:
            raise ValueError("stage_devices must be non-empty")
        if p_count == 1:
            d0 = stage_devices[0]
            dev0 = torch.device(f"cuda:{d0}") if isinstance(d0, int) else torch.device(d0)
            for param in self.parameters():
                if param.is_floating_point() and param.dtype != torch.bfloat16:
                    param.data = param.data.to(dtype=torch.bfloat16)
            return [self.to(device=dev0)]
        if not (self.is_first_stage and self.is_last_stage):
            raise RuntimeError("split_pipeline requires an unsplit SpiritSlowStage")
        total_layers = len(self.layers)
        if p_count > total_layers:
            raise ValueError(f"Cannot split {total_layers} Qwen3-VL layers across {p_count} stages")

        stages: List[nn.Module] = []
        for p in range(p_count):
            lo = (p * total_layers) // p_count
            hi = ((p + 1) * total_layers) // p_count
            dp = stage_devices[p]
            dev = torch.device(f"cuda:{dp}") if isinstance(dp, int) else torch.device(dp)
            stg = SpiritSlowStage(
                self.cfg,
                checkpoint_dir=self._checkpoint_dir,
                layer_start=lo,
                layer_end=hi,
                is_first_stage=(p == 0),
                is_last_stage=(p == p_count - 1),
                native_weight_keys=self._native_weight_keys,
                use_lm_head_as_embed=self._use_lm_head_as_embed,
                device=dev,
            )
            with torch.no_grad():
                if p == 0:
                    assert stg.vision_tower is not None and self.vision_tower is not None
                    stg.vision_tower.load_state_dict(self.vision_tower.state_dict())
                    stg._embed_weight_cpu = self._embed_weight_cpu
                    stg._tokenizer = self._tokenizer
                    stg._copy_prompt_ring_from(self, dev)
                for local_i, layer in enumerate(stg.layers):
                    layer.load_state_dict(self.layers[lo + local_i].state_dict())
                if p == p_count - 1:
                    assert stg.final_norm is not None and self.final_norm is not None
                    stg.final_norm.load_state_dict(self.final_norm.state_dict())
            stages.append(stg)
        return stages

    def _encode_prompt_ids(
        self,
        prompt: Union[str, Sequence[int], torch.Tensor],
        *,
        state: Optional[torch.Tensor],
        embodiment: Optional[str],
    ) -> Tuple[List[int], torch.Tensor]:
        if state is not None:
            st_f32 = state.detach().to(dtype=torch.float32, device="cpu").flatten()
            if st_f32.numel() < self.cfg.state_dim:
                st_f32 = F.pad(st_f32, (0, self.cfg.state_dim - st_f32.numel()), value=0.0)
            else:
                st_f32 = st_f32[: self.cfg.state_dim].clone()
        else:
            st_f32 = torch.zeros((self.cfg.state_dim,), dtype=torch.float32)

        if isinstance(prompt, torch.Tensor):
            return [int(v) for v in prompt.flatten().tolist()], st_f32
        if not isinstance(prompt, str):
            return [int(v) for v in prompt], st_f32

        eff_emb = self.cfg.default_embodiment if embodiment is None else str(embodiment)
        state_text = discretize_spirit_state_text(
            st_f32.tolist(),
            state_mask_indices=self.cfg.state_mask_indices,
            state_bins=self.cfg.state_bins,
        )

        if self._tokenizer is None:
            self._tokenizer = _load_spirit_fast_tokenizer(self._checkpoint_dir, self.cfg)
        if self._tokenizer is None:
            raise RuntimeError(
                "Spirit string prompt encoding requires a Qwen3-VL tokenizer (vocab_size > 151655 or tokenizer.json)"
            )
        full_chat = _format_spirit_chat_text(
            self.cfg,
            task=prompt,
            state_text=state_text,
            embodiment=eff_emb,
        )
        return [int(t) for t in self._tokenizer.encode(full_chat, add_special_tokens=False).ids], st_f32

    @torch.no_grad()
    def set_prompt(
        self,
        prompt: Union[str, Sequence[int], torch.Tensor],
        *,
        stream_id: Optional[int] = None,
        busy_rows: Tuple[int, int] = (-1, -1),
        state: Optional[torch.Tensor] = None,
        embodiment: Optional[str] = None,
    ) -> None:
        if not self.is_first_stage:
            return
        if isinstance(prompt, torch.Tensor) and prompt.is_floating_point():
            emb_in = prompt.squeeze(0) if prompt.ndim == 3 and prompt.size(0) == 1 else prompt
            if emb_in.ndim != 2 or emb_in.size(1) != self.cfg.vlm_width:
                raise ValueError(
                    f"Floating-point prompt embedding must have shape [L, {self.cfg.vlm_width}], "
                    f"got {tuple(prompt.shape)}"
                )
            valid_len = min(int(emb_in.size(0)), self.prefix_seq_len)
            if valid_len < 1:
                raise ValueError("Spirit prompt embedding length must be >= 1")
            emb = emb_in[:valid_len].to(dtype=torch.bfloat16)
            if valid_len < self.prefix_seq_len:
                emb = F.pad(emb, (0, 0, 0, self.prefix_seq_len - valid_len), value=0.0)
            self._write_prompt_slot(emb, valid_len, stream_id, busy_rows)
            return

        if self._embed_weight_cpu is None:
            raise RuntimeError("Cannot encode Spirit prompts before loading VLM token embeddings")

        eff_state = state
        if eff_state is None and stream_id is not None and self.slot_states is not None:
            _prev_len, prev_row = self.get_stream_prompt_meta(int(stream_id))
            eff_state = self.slot_states[prev_row].detach().to(dtype=torch.float32, device="cpu")

        ids, st_cpu = self._encode_prompt_ids(prompt, state=eff_state, embodiment=embodiment)
        if len(ids) < 1:
            raise ValueError("Spirit prompt token sequence must be non-empty")
        if len(ids) > self.prefix_seq_len:
            raise ValueError(
                f"Spirit prompt length ({len(ids)}) exceeds static prefix capacity ({self.prefix_seq_len}); "
                "increase text_slot_capacity or shorten task text"
            )
        valid_len = len(ids)
        vocab_n = int(self._embed_weight_cpu.size(0))
        pad_id = int(self.cfg.pad_token_id)
        if not (0 <= pad_id < vocab_n):
            raise ValueError(f"Spirit pad_token_id ({pad_id}) out of vocabulary range [0, {vocab_n})")
        bad_tid = next((tid for tid in ids if tid < 0 or tid >= vocab_n), None)
        if bad_tid is not None:
            raise ValueError(f"Spirit prompt token ID {bad_tid} out of vocabulary range [0, {vocab_n})")
        padded_ids = ids + [pad_id] * (self.prefix_seq_len - valid_len)
        idx_t = torch.tensor(padded_ids, dtype=torch.long)
        emb_cpu = F.embedding(idx_t, self._embed_weight_cpu)
        self._write_prompt_slot(
            emb_cpu,
            valid_len,
            stream_id,
            busy_rows,
            state=st_cpu if state is not None else None,
        )

    def forward(self, obs_or_hidden: torch.Tensor, ctx: SlowCaptureContext) -> torch.Tensor:
        bsz = obs_or_hidden.size(0)
        probe_mode = bool(ctx._probe_mode)
        n_ds = len(self.cfg.deepstack_visual_indexes)
        n_vis = self.cfg.total_visual_tokens
        idx_exp = self.img_token_idx.view(1, -1, 1).expand(bsz, -1, self.cfg.vlm_width)
        if self.is_first_stage:
            assert self.vision_tower is not None
            slot_ids = self._resolve_prompt_slot_ids(bsz, obs_or_hidden.device, ctx)
            if ctx.seq_lens is None and not probe_mode:
                ctx.seq_lens = self.stream_seq_lens_gpu.index_select(0, slot_ids)
            x = self.lang_embeds.index_select(0, slot_ids).clone()
            vis_feats, ds_list = self.vision_tower(obs_or_hidden)
            x.scatter_(1, idx_exp, vis_feats.to(dtype=x.dtype))
            ds_offset = 0
        else:
            in_ds = max(0, n_ds - self.layer_start)
            if in_ds > 0:
                x = obs_or_hidden[:, : self.prefix_seq_len]
                ds_tail = obs_or_hidden[:, self.prefix_seq_len :].view(bsz, in_ds, n_vis, self.cfg.vlm_width)
                ds_list = [ds_tail[:, i] for i in range(in_ds)]
            else:
                x = obs_or_hidden
                ds_list = []
            ds_offset = self.layer_start

        offset = self.cfg.layer_offset
        for local_i, layer in enumerate(self.layers):
            idx = self.layer_start + local_i
            x, k, v = layer(x, self.rope_cos, self.rope_sin)
            ds_local = idx - ds_offset
            if 0 <= ds_local < len(ds_list):
                x = x.scatter_add(1, idx_exp, ds_list[ds_local].to(dtype=x.dtype))
            if idx >= offset:
                ctx.write_layer_kv(idx - offset, k, v)
        if self.is_last_stage:
            assert self.final_norm is not None
            return self.final_norm(x)
        out_ds = max(0, n_ds - self.layer_end)
        if out_ds > 0:
            rem_start = self.layer_end - ds_offset
            return torch.cat([x, *ds_list[rem_start : rem_start + out_ds]], dim=1)
        return x


SpiritSlowBackbone = SpiritSlowStage


class _SpiritAdaRMSNorm(nn.Module):
    """Spirit's AdaRMSNorm: ``Qwen3RMSNorm(x) * (1 + scale) + shift`` from ``linear(silu(temb))``."""

    def __init__(self, width: int, eps: float, device: torch.device) -> None:
        super().__init__()
        self.norm = RMSNorm(width, eps=eps, device=device)
        self.linear = nn.Linear(width, 2 * width, bias=True, device=device, dtype=torch.bfloat16)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("norm", self.norm)
        binder.sub("linear", self.linear)

    def forward(self, x: torch.Tensor, temb_silu: torch.Tensor) -> torch.Tensor:
        scale, shift = self.linear(temb_silu).chunk(2, dim=-1)
        h = self.norm(x).float()
        out = h * (1.0 + scale.float().unsqueeze(1)) + shift.float().unsqueeze(1)
        return out.to(dtype=x.dtype)


def _spirit_state_action_suffix_attn_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Suffix self-attention + LSE when ``use_state=True`` (token 0 sees only token 0; actions see all)."""
    bsz, s_len, h_q, dim = q.shape
    h_kv = k.size(2)
    groups = h_q // h_kv
    scale = 1.0 / math.sqrt(dim)

    if groups > 1:
        k_full = k.unsqueeze(3).expand(bsz, s_len, h_kv, groups, dim).reshape(bsz, s_len, h_q, dim)
        v_full = v.unsqueeze(3).expand(bsz, s_len, h_kv, groups, dim).reshape(bsz, s_len, h_q, dim)
    else:
        k_full = k
        v_full = v

    out_st = v_full[:, :1]
    lse_st = (q[:, :1].float() * k_full[:, :1].float()).sum(dim=-1) * scale

    if q.is_cuda:
        qt_act = q[:, 1:].transpose(1, 2).contiguous()
        kt_all = k_full.transpose(1, 2).contiguous()
        vt_all = v_full.transpose(1, 2).contiguous()
        out_act_t, lse_act_t, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            qt_act, kt_all, vt_all, 0.0, False, False, scale=scale
        )
        out_act = out_act_t.transpose(1, 2)
        lse_act = lse_act_t.transpose(1, 2)
    else:
        scores = torch.matmul(q[:, 1:].transpose(1, 2).float(), k_full.transpose(1, 2).float().transpose(-1, -2)) * scale
        lse_act = torch.logsumexp(scores, dim=-1).transpose(1, 2)
        probs = torch.softmax(scores, dim=-1).to(dtype=v_full.dtype)
        out_act = torch.matmul(probs, v_full.transpose(1, 2)).transpose(1, 2)
    return (
        torch.cat([out_st, out_act], dim=1).contiguous(),
        torch.cat([lse_st, lse_act], dim=1).contiguous(),
    )


class _SpiritExpertLayer(nn.Module):
    """Single shared-KV head-gated MoT expert block reading Slow KV via Paged Split-KV + LSE."""

    def __init__(self, cfg: SpiritConfig, *, use_fp8: bool, device: torch.device) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.use_state = cfg.use_state
        inner = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        self.input_layernorm = _SpiritAdaRMSNorm(cfg.expert_width, cfg.rms_norm_eps, device)
        self.q_proj = FP8Linear(cfg.expert_width, inner + self.num_heads, bias=False, use_fp8=use_fp8, device=device)
        self.k_proj = FP8Linear(cfg.expert_width, kv_dim, bias=False, use_fp8=use_fp8, device=device)
        self.v_proj = FP8Linear(cfg.expert_width, kv_dim, bias=False, use_fp8=use_fp8, device=device)
        self.o_proj = FP8Linear(inner, cfg.expert_width, bias=False, use_fp8=use_fp8, device=device)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps, device=device)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps, device=device)

        self.post_attention_layernorm = _SpiritAdaRMSNorm(cfg.expert_width, cfg.rms_norm_eps, device)
        self.gate_proj = FP8Linear(cfg.expert_width, cfg.expert_mlp_dim, bias=False, use_fp8=use_fp8, device=device)
        self.up_proj = FP8Linear(cfg.expert_width, cfg.expert_mlp_dim, bias=False, use_fp8=use_fp8, device=device)
        self.down_proj = FP8Linear(cfg.expert_mlp_dim, cfg.expert_width, bias=False, use_fp8=use_fp8, device=device)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("input_layernorm", self.input_layernorm)
        binder.sub("self_attn.q_proj", self.q_proj)
        binder.sub("self_attn.k_proj", self.k_proj)
        binder.sub("self_attn.v_proj", self.v_proj)
        binder.sub("self_attn.o_proj", self.o_proj)
        binder.sub("self_attn.q_norm", self.q_norm)
        binder.sub("self_attn.k_norm", self.k_norm)
        binder.sub("post_attention_layernorm", self.post_attention_layernorm)
        binder.sub("mlp.gate_proj", self.gate_proj)
        binder.sub("mlp.up_proj", self.up_proj)
        binder.sub("mlp.down_proj", self.down_proj)

    def forward(
        self,
        suffix: torch.Tensor,
        temb_silu: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        state: SemanticStateView,
        layer_idx: int,
    ) -> torch.Tensor:
        bsz, q_len, _ = suffix.shape
        inner = self.num_heads * self.head_dim
        h = self.input_layernorm(suffix, temb_silu)
        q_raw, gate = self.q_proj(h).split([inner, self.num_heads], dim=-1)

        sq = self.q_norm(q_raw.view(bsz, q_len, self.num_heads, self.head_dim))
        sk = self.k_norm(self.k_proj(h).view(bsz, q_len, self.num_kv_heads, self.head_dim))
        sv = self.v_proj(h).view(bsz, q_len, self.num_kv_heads, self.head_dim)

        sq = apply_rope_cos_sin(sq, rope_cos, rope_sin)
        sk = apply_rope_cos_sin(sk, rope_cos, rope_sin)

        out_pre, lse_pre = state.cross_attend(sq, layer_idx, return_lse=True)  # type: ignore[misc]
        if self.use_state:
            out_suf, lse_suf = _spirit_state_action_suffix_attn_with_lse(sq, sk, sv)
        else:
            out_suf, lse_suf = suffix_self_attention_with_lse(sq, sk, sv, causal=False)
        merged = merge_attention_lse(out_pre, lse_pre, out_suf, lse_suf)

        gated = (merged.float() * torch.sigmoid(gate.float()).unsqueeze(-1)).to(dtype=suffix.dtype)
        suffix = suffix + self.o_proj(gated.reshape(bsz, q_len, inner))
        h2 = self.post_attention_layernorm(suffix, temb_silu)
        return suffix + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))


class SpiritFastHead(FlowFastHead):
    """System-1 18-layer shared-KV MoT DiT Action Expert for Spirit-v1.8."""

    rtc_conditioning_supported: bool = True

    def __init__(
        self,
        cfg: SpiritConfig,
        *,
        mrope_position_delta: int = 0,
        fast_precision: str = "bf16",
        native_weight_keys: bool = False,
        device: Union[str, torch.device] = "cuda:0",
    ) -> None:
        super().__init__()
        validate_fast_precision(fast_precision)
        dev = torch.device(device)
        use_fp8 = fast_precision == "fp8"
        if use_fp8 and dev.type == "cuda":
            require_fp8_device(dev)

        self.cfg = cfg
        self._native_weight_keys = bool(native_weight_keys)
        self.fast_precision = fast_precision
        self.mrope_position_delta = int(mrope_position_delta)
        self.action_dim = cfg.action_dim
        self.chunk_size = cfg.chunk_size
        self.model_chunk_size = cfg.model_chunk_size
        self.suffix_len = (1 if cfg.use_state else 0) + cfg.model_chunk_size
        self.fast_obs_is_noise = not cfg.use_state
        self.obs_shape = (
            (cfg.model_chunk_size, cfg.max_action_dim)
            if self.fast_obs_is_noise
            else (cfg.max_state_dim,)
        )
        self.max_q_len = max(64, self.suffix_len)
        self.max_q_heads = cfg.num_heads
        self.num_flow_steps = cfg.num_inference_steps
        self.flow_noise_at_one = True
        self.default_step_dt_ms: Optional[float] = 1000.0 / 30.0

        self.state_proj = _F32Linear(cfg.max_state_dim, cfg.expert_width, bias=True, device=dev)
        self.action_in_proj = _F32Linear(cfg.max_action_dim, cfg.expert_width, bias=True, device=dev)
        self.action_out_proj = _F32Linear(cfg.expert_width, cfg.max_action_dim, bias=True, device=dev)

        self.time_linear_1 = nn.Linear(256, cfg.expert_width, bias=True, device=dev, dtype=torch.bfloat16)
        self.time_linear_2 = nn.Linear(cfg.expert_width, cfg.expert_width, bias=True, device=dev, dtype=torch.bfloat16)
        self.layers = nn.ModuleList(
            [_SpiritExpertLayer(cfg, use_fp8=use_fp8, device=dev) for _ in range(cfg.expert_layers)]
        )
        self.norm_out = RMSNorm(cfg.expert_width, eps=cfg.rms_norm_eps, device=dev)
        self.proj_out = nn.Linear(cfg.expert_width, 2 * cfg.expert_width, bias=True, device=dev, dtype=torch.bfloat16)

        steps_t = torch.tensor(
            [1.0 - s / float(cfg.num_inference_steps) for s in range(cfg.num_inference_steps)],
            dtype=torch.float32,
            device=dev,
        )
        self.register_buffer("step_time_sin", _diffusers_timestep_sinusoid(steps_t, 256), persistent=False)
        self.register_buffer(
            "suffix_arange",
            torch.arange(self.suffix_len, dtype=torch.long, device=dev),
            persistent=False,
        )
        state_valid_mask = torch.zeros((1, cfg.max_state_dim), dtype=torch.float32, device=dev)
        valid_s = min(cfg.state_dim, cfg.max_state_dim)
        state_valid_mask[:, :valid_s] = 1.0
        for m_idx in cfg.state_mask_indices:
            if 0 <= m_idx < valid_s:
                state_valid_mask[:, m_idx] = 0.0
        self.register_buffer("state_valid_mask", state_valid_mask, persistent=False)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(0)
        base_noise = torch.randn(
            (1, self.model_chunk_size, cfg.max_action_dim),
            generator=gen,
            dtype=torch.float32,
        ).to(dev)
        self.register_buffer("base_noise", base_noise, persistent=False)
        self.requires_grad_(False)

    def resolve_step_dt_ms(self) -> float:
        base_dt = (
            float(self.default_step_dt_ms)
            if self.default_step_dt_ms is not None
            else float(self.default_horizon_ms) / float(max(1, self.chunk_size - 1))
        )
        min_dt = float(self.default_horizon_ms) / float(max(1, self.chunk_size - 1))
        return max(base_dt, min_dt)

    def bind_weights(self, binder: WeightBinder) -> None:
        proj_prefix = "" if self._native_weight_keys else "model."
        binder.sub(f"{proj_prefix}state_proj", self.state_proj)
        binder.sub(f"{proj_prefix}action_in_proj", self.action_in_proj)
        binder.sub(f"{proj_prefix}action_out_proj", self.action_out_proj)

        if self._native_weight_keys:
            binder.sub("expert.time_embedding.linear_1", self.time_linear_1)
            binder.sub("expert.time_embedding.linear_2", self.time_linear_2)
            binder.sub("expert.norm_out", self.norm_out)
            binder.sub("expert.proj_out", self.proj_out)
            for i, layer in enumerate(self.layers):
                binder.sub(f"expert.layers.{i}", layer)
        else:
            dit_mot = "model.paligemma_with_expert.qwen_dit"
            binder.sub(f"{dit_mot}.timestep_encoder.timestep_embedder.linear_1", self.time_linear_1)
            binder.sub(f"{dit_mot}.timestep_encoder.timestep_embedder.linear_2", self.time_linear_2)
            binder.sub(f"{dit_mot}.norm_out", self.norm_out)
            binder.sub(f"{dit_mot}.proj_out_1", self.proj_out)
            offset = self.cfg.layer_offset
            for i, layer in enumerate(self.layers):
                vlm_i = offset + i
                binder.sub(
                    f"model.paligemma_with_expert.qwen.model.language_model.layers.{vlm_i}.expert_joint_layer",
                    layer,
                )

    def validate_channel(self, channel: TemporalChannel) -> None:
        if channel.mode != "kv":
            raise ValueError(f"SpiritFastHead requires TemporalChannel(mode='kv'), got {channel.mode!r}")
        if (
            channel.layers != self.cfg.expert_layers
            or channel.num_kv_heads != self.cfg.num_kv_heads
            or channel.head_dim != self.cfg.head_dim
        ):
            raise ValueError(
                f"SpiritFastHead expects KV channel ({self.cfg.expert_layers}, {self.cfg.num_kv_heads}, "
                f"{self.cfg.head_dim}), got ({channel.layers}, {channel.num_kv_heads}, {channel.head_dim})"
            )

    def _compute_suffix_rope(self, state: SemanticStateView, bsz: int, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_lens = state.seq_lens
        if seq_lens is None:
            starts = torch.full((bsz,), state.max_seq_len + self.mrope_position_delta, dtype=torch.long, device=dev)
        else:
            starts = seq_lens.to(dtype=torch.long) + self.mrope_position_delta
        pos_2d = starts.unsqueeze(1) + self.suffix_arange.unsqueeze(0)
        pos_3d = pos_2d.unsqueeze(0).expand(3, -1, -1)
        return _build_qwen3_vl_mrope_from_pos3d(
            pos_3d,
            head_dim=self.cfg.head_dim,
            rope_theta=self.cfg.rope_theta,
            mrope_section=self.cfg.mrope_section,
        )

    def prepare_flow_velocity(
        self,
        fast_obs: torch.Tensor,
        state: SemanticStateView,
    ) -> Callable[[torch.Tensor, int], torch.Tensor]:
        bsz = fast_obs.size(0)
        dev = fast_obs.device
        rope_cos, rope_sin = self._compute_suffix_rope(state, bsz, dev)
        state_tok: Optional[torch.Tensor] = None
        if self.cfg.use_state:
            masked_obs = fast_obs.float() * self.state_valid_mask
            state_tok = self.state_proj(masked_obs[:, None, :]).to(torch.bfloat16)

        temb_all = self.time_linear_2(F.silu(self.time_linear_1(self.step_time_sin.to(torch.bfloat16))))
        temb_silu_all = F.silu(temb_all)

        def _step_fn(x_t: torch.Tensor, step_idx: int) -> torch.Tensor:
            act_emb = self.action_in_proj(x_t).to(torch.bfloat16)
            suffix = torch.cat([state_tok, act_emb], dim=1) if state_tok is not None else act_emb
            temb_silu = temb_silu_all[step_idx : step_idx + 1].expand(bsz, -1)
            for l_i, layer in enumerate(self.layers):
                suffix = layer(suffix, temb_silu, rope_cos, rope_sin, state, l_i)
            shift, scale = self.proj_out(temb_silu).chunk(2, dim=-1)
            normed = self.norm_out(suffix).float()
            finished = normed * (1.0 + scale.float().unsqueeze(1)) + shift.float().unsqueeze(1)
            return self.action_out_proj(finished[:, -self.model_chunk_size :])

        return _step_fn

    def integrate_flow(
        self,
        step_fn: Callable[[torch.Tensor, int], torch.Tensor],
        noise: torch.Tensor,
        state: Optional[SemanticStateView] = None,
        *,
        frozen_prefix: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_steps = int(self.num_flow_steps)
        x_t = noise.float().clone()
        noise_f32 = noise.float()
        dt = -1.0 / float(num_steps)
        p_len = frozen_prefix.size(1) if frozen_prefix is not None else 0
        pref_f32 = frozen_prefix.float() if (frozen_prefix is not None and p_len > 0) else None
        act_d = int(self.action_dim)

        for step in range(num_steps):
            v_t = step_fn(x_t, step).float()
            x_t = x_t + dt * v_t
            t_next = max(0.0, 1.0 - float(step + 1) / float(num_steps))
            if x_t.size(-1) > act_d:
                x_t = torch.cat([x_t[:, :, :act_d], noise_f32[:, :, act_d:] * t_next], dim=-1)
            if pref_f32 is not None:
                inpaint = (1.0 - t_next) * pref_f32 + t_next * noise_f32[:, :p_len, :act_d]
                if state is not None:
                    inpaint = state.splice_prefix(x_t[:, :p_len, :act_d], inpaint)
                head_chunk = (
                    torch.cat([inpaint, x_t[:, :p_len, act_d:]], dim=-1)
                    if x_t.size(-1) > act_d
                    else inpaint
                )
                x_t = torch.cat([head_chunk, x_t[:, p_len:, :]], dim=1) if x_t.size(1) > p_len else head_chunk

        return x_t[:, : self.chunk_size, :act_d].to(torch.bfloat16)

    def calibrate_fp8(
        self,
        channel: TemporalChannel,
        device: torch.device,
        sample_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        sample_seq_len: Optional[int] = None,
    ) -> None:
        if self.fast_precision != "fp8":
            return
        from ...channel import _load_ext

        _duort_C = _load_ext()
        bsz = 4
        eff_seq_len = (
            min(int(sample_seq_len), channel.max_seq_len)
            if (sample_kv is not None and sample_seq_len is not None and sample_seq_len > 0)
            else channel.max_seq_len
        )
        max_pages = bsz * math.ceil(channel.max_seq_len / channel.page_size) + 8
        tsc = _duort_C.TemporalStateCache(
            bsz,
            1,
            max_pages,
            channel.layers,
            channel.page_size,
            channel.num_kv_heads,
            channel.head_dim,
            channel.max_seq_len,
            True,
            self.max_q_len,
            self.max_q_heads,
            device.index or 0,
        )
        num_p = math.ceil(channel.max_seq_len / channel.page_size)
        pt_rows = [list(range(b * num_p, (b + 1) * num_p)) for b in range(bsz)]
        view = SemanticStateView(
            k_pool=tsc.k_pool,
            v_pool=tsc.v_pool,
            page_timestamps=tsc.page_timestamps,
            splitk_partial_out=tsc.splitk_partial_out(0),
            splitk_partial_lse=tsc.splitk_partial_lse(0),
            page_table=torch.tensor(pt_rows, dtype=torch.int32, device=device),
            seq_lens=torch.full((bsz,), eff_seq_len, dtype=torch.int32, device=device),
            t_now_ns=torch.full((bsz,), 100_000_000, dtype=torch.int64, device=device),
            relative_time_rope=channel.relative_time_rope,
            max_seq_len=channel.max_seq_len,
            mode="kv",
        )
        p_len = min(8, max(0, self.chunk_size - 1)) if self.rtc_conditioning_supported else 0

        def _cal_pass() -> None:
            for b in range(bsz):
                if sample_kv is not None:
                    src_b = b % sample_kv[0].size(1)
                    k = sample_kv[0][:, src_b : src_b + 1].to(device=device, dtype=torch.bfloat16).contiguous()
                    v = sample_kv[1][:, src_b : src_b + 1].to(device=device, dtype=torch.bfloat16).contiguous()
                else:
                    k = (
                        torch.randn(
                            (channel.layers, 1, channel.max_seq_len, channel.num_kv_heads, channel.head_dim),
                            dtype=torch.bfloat16,
                            device=device,
                        )
                        * 0.5
                    )
                    v = torch.randn_like(k)
                tsc.write_single_stream_kv(b, k, v, 100_000_000, False)
            dummy_fast = torch.randn((bsz, *self.obs_shape), dtype=torch.bfloat16, device=device)
            empty_pref = torch.zeros((bsz, 0, self.action_dim), dtype=torch.bfloat16, device=device)
            self.forward(dummy_fast, view, empty_pref)
            if p_len > 0:
                rtc_pref = torch.randn((bsz, p_len, self.action_dim), dtype=torch.bfloat16, device=device) * 0.3
                self.forward(dummy_fast, view, rtc_pref)

        calibrate_fp8_submodules(self, _cal_pass)


def build_spirit(
    config: Dict[str, Any],
    checkpoint_dir: Optional[Path],
    *,
    slow_devices: Sequence[Sequence[int]] = ((0,),),
    fast_devices: Sequence[int] = (0,),
    fast_precision: str = "bf16",
    prompt: Optional[Union[str, Sequence[int], torch.Tensor]] = None,
    calibration_obs: Optional[torch.Tensor] = None,
    weights: Optional[Mapping[str, torch.Tensor]] = None,
    strict_weights: bool = True,
    **model_kwargs: Any,
) -> DualSystemDeployment:
    validate_fast_precision(fast_precision)
    emb_tag = model_kwargs.pop("embodiment_tag", None)
    default_emb = model_kwargs.pop("default_embodiment", None)
    if default_emb is None and emb_tag is not None:
        default_emb = str(emb_tag)
    prompt_len = model_kwargs.pop("prompt_len", None)
    raw_text_cap = model_kwargs.pop("text_slot_capacity", None)
    text_cap = int(prompt_len) if prompt_len is not None else int(160 if raw_text_cap is None else raw_text_cap)

    act_dim_arg = model_kwargs.pop("action_dim", None)
    chunk_arg = model_kwargs.pop("chunk_size", None)
    cams_arg = model_kwargs.pop("num_cameras", None)
    steps_arg = model_kwargs.pop("num_inference_steps", None)
    if model_kwargs:
        raise TypeError(f"Unsupported Spirit model_kwargs: {sorted(model_kwargs)}")

    cfg = SpiritConfig.from_config_dict(
        config,
        checkpoint_dir=checkpoint_dir,
        action_dim=act_dim_arg,
        chunk_size=chunk_arg,
        num_cameras=cams_arg,
        num_inference_steps=steps_arg,
        default_embodiment=str(default_emb or ""),
        text_slot_capacity=text_cap,
    )
    tok = _load_spirit_fast_tokenizer(checkpoint_dir, cfg)
    eff_prompt = "pick up the object" if prompt is None else prompt
    if isinstance(eff_prompt, str) and prompt_len is None and raw_text_cap is None:
        needed_cap = _measure_spirit_tail_tokens(
            cfg,
            tok,
            instruction=eff_prompt,
            embodiment=cfg.default_embodiment,
        )
        if needed_cap > cfg.text_slot_capacity:
            cfg = SpiritConfig.from_config_dict(
                config,
                checkpoint_dir=checkpoint_dir,
                action_dim=act_dim_arg,
                chunk_size=chunk_arg,
                num_cameras=cams_arg,
                num_inference_steps=steps_arg,
                default_embodiment=str(default_emb or ""),
                text_slot_capacity=needed_cap,
            )

    ckpt_keys = (
        set(weights.keys())
        if weights is not None
        else (peek_checkpoint_keys(checkpoint_dir, strict=False) or set())
    )
    has_explicit_embed = any(
        k in ckpt_keys
        for k in (
            "model.paligemma_with_expert.qwen.model.language_model.embed_tokens.weight",
            "vlm.language_model.embed_tokens.weight",
            "paligemma_with_expert.qwen.model.language_model.embed_tokens.weight",
        )
    )
    use_lm_head_as_embed = bool(cfg.tie_word_embeddings and not has_explicit_embed)
    ign_keys = list(_SPIRIT_BASE_IGNORED_KEYS)
    if not use_lm_head_as_embed:
        ign_keys.extend(
            (
                "model.paligemma_with_expert.qwen.lm_head.weight",
                "paligemma_with_expert.qwen.lm_head.weight",
                "vlm.lm_head.weight",
            )
        )

    native_keys = any(k.startswith(("vlm.", "expert.")) for k in ckpt_keys)
    _, _, _, mrope_delta = _compute_spirit_static_layout(cfg, tok)

    return build_dual_system(
        num_slow_layers=cfg.vlm_layers,
        make_slow_stage=lambda lo, hi, is_first, is_last, dev: SpiritSlowStage(
            cfg,
            checkpoint_dir=checkpoint_dir,
            layer_start=lo,
            layer_end=hi,
            is_first_stage=is_first,
            is_last_stage=is_last,
            native_weight_keys=native_keys,
            use_lm_head_as_embed=use_lm_head_as_embed,
            device=dev,
        ),
        make_fast_head=lambda dev, _init_w: SpiritFastHead(
            cfg,
            mrope_position_delta=mrope_delta,
            fast_precision=fast_precision,
            native_weight_keys=native_keys,
            device=dev,
        ),
        checkpoint_dir=checkpoint_dir,
        weights=weights,
        strict_weights=strict_weights,
        slow_devices=slow_devices,
        fast_devices=fast_devices,
        fast_precision=fast_precision,
        prompt="pick up the object" if prompt is None else prompt,
        calibration_obs=calibration_obs,
        model_name="Spirit-v1.8",
        ignore_weight_keys=tuple(ign_keys),
    )
