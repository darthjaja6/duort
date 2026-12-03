from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from ...channel import SemanticStateView, SlowCaptureContext, TemporalChannel, mark_sliceable
from ..base import DualSystemDeployment, FastHead, SlowBackbone, validate_fast_precision
from ..hub import SafetensorLoader, load_hf_tokenizer
from ..layers import (
    FP8Linear,
    Qwen3VLVisionTower,
    RMSNorm,
    apply_rope_1d,
    apply_rope_cos_sin,
    calibrate_fp8_submodules,
    capture_slow_calibration_sample,
    merge_attention_lse,
    require_fp8_device,
    sinusoidal_time_embedding,
)
from .config import (
    LingBotConfig,
    _QWEN_PAD_ID,
    _QWEN_VISION_END_ID,
    _QWEN_VISION_START_ID,
    discover_lingbot_post_train_files,
    encode_lingbot_prompt_ids,
    has_lingbot_visual_input_features,
    resolve_lingbot_tokenizer_repo,
)
from .processor import LingBotProcessor

_MOE_BLOCK_M = 16

_AUX_ALIGN_PROJECTOR_PREFIXES: Tuple[str, ...] = (
    "model.depth_align_head.projector.",
    "model.current_video_align_head.projector.",
    "model.future_depth_align_head.projector.",
    "model.future_video_align_head.projector.",
    "depth_align_head.projector.",
    "current_video_align_head.projector.",
    "future_depth_align_head.projector.",
    "future_video_align_head.projector.",
)

_OPTIONAL_LM_HEAD_KEYS: Tuple[str, ...] = (
    "model.qwenvl_with_expert.qwenvl.lm_head.weight",
    "model.qwenvl_with_expert.qwen_expert.lm_head.weight",
    "qwenvl_with_expert.qwenvl.lm_head.weight",
    "qwenvl_with_expert.qwen_expert.lm_head.weight",
)


def _build_lingbot_slow_mrope_cos_sin(
    cfg: LingBotConfig,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precomputes Qwen3-VL interleaved 3D mRoPE tables ``(cos, sin)`` for ``[0, prefix_seq_len)``."""
    inv_freq = 1.0 / (
        cfg.rope_theta
        ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32, device=device) / float(cfg.head_dim))
    )
    if not cfg.use_vision_boundaries:
        pos_1d = torch.arange(cfg.prefix_seq_len, dtype=torch.float32, device=device)
        freqs_1d = pos_1d.unsqueeze(-1) * inv_freq.unsqueeze(0)
        angles_1d = torch.cat([freqs_1d, freqs_1d], dim=-1).unsqueeze(0)
        return torch.cos(angles_1d), torch.sin(angles_1d)

    llm_side = cfg.llm_grid_side
    pos_blocks: List[torch.Tensor] = []
    cur = 0
    for _ in range(cfg.num_cameras):
        pos_blocks.append(torch.full((3, 1), float(cur), dtype=torch.float32, device=device))
        cur += 1
        t_grid = torch.full((llm_side, llm_side), float(cur), dtype=torch.float32, device=device)
        h_ax = torch.arange(llm_side, dtype=torch.float32, device=device) + float(cur)
        w_ax = torch.arange(llm_side, dtype=torch.float32, device=device) + float(cur)
        h_grid, w_grid = torch.meshgrid(h_ax, w_ax, indexing="ij")
        pos_blocks.append(torch.stack([t_grid, h_grid, w_grid], dim=0).reshape(3, -1))
        cur += llm_side
        pos_blocks.append(torch.full((3, 1), float(cur), dtype=torch.float32, device=device))
        cur += 1

    text_1d = torch.arange(cfg.text_slot_capacity, dtype=torch.float32, device=device) + float(cur)
    pos_blocks.append(text_1d.view(1, -1).expand(3, -1))
    pos_3d = torch.cat(pos_blocks, dim=1)

    freqs = pos_3d.unsqueeze(-1) * inv_freq.view(1, 1, -1)
    merged = freqs[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        upper = min(cfg.mrope_section[axis] * 3, freqs.size(-1))
        merged[:, offset:upper:3] = freqs[axis, :, offset:upper:3]
    angles = torch.cat([merged, merged], dim=-1).unsqueeze(0)
    return torch.cos(angles), torch.sin(angles)


def _pool_align_tokens(tokens: torch.Tensor, num_task_tokens: int) -> torch.Tensor:
    """Pools ``[num_backbone_tokens, width]`` -> ``[num_task_tokens, width]`` per ``_get_align_tokens``."""
    f = tokens.float()
    return f.view(num_task_tokens, f.size(0) // num_task_tokens, f.size(1)).mean(dim=1)


class _Qwen3VLSlowAttn(nn.Module):
    def __init__(self, cfg: LingBotConfig, device: torch.device) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.vlm_causal = cfg.vlm_causal
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        self.input_layernorm = RMSNorm(cfg.vlm_width, eps=cfg.rms_norm_eps, device=device)
        self.q_proj = nn.Linear(cfg.vlm_width, q_dim, bias=False, device=device, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(cfg.vlm_width, kv_dim, bias=False, device=device, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(cfg.vlm_width, kv_dim, bias=False, device=device, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(q_dim, cfg.vlm_width, bias=False, device=device, dtype=torch.bfloat16)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps, device=device)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps, device=device)
        self.requires_grad_(False)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        pos_ids: torch.Tensor,
        seq_lens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_norm(self.q_proj(h).view(B, S, self.num_heads, self.head_dim))
        k = self.k_norm(self.k_proj(h).view(B, S, self.num_kv_heads, self.head_dim))
        v = self.v_proj(h).view(B, S, self.num_kv_heads, self.head_dim)

        q = apply_rope_cos_sin(q, rope_cos, rope_sin)
        k = apply_rope_cos_sin(k, rope_cos, rope_sin)

        groups = self.num_heads // self.num_kv_heads
        k_exp = k.transpose(1, 2).repeat_interleave(groups, dim=1)
        v_exp = v.transpose(1, 2).repeat_interleave(groups, dim=1)
        if self.vlm_causal:
            attn = F.scaled_dot_product_attention(q.transpose(1, 2), k_exp, v_exp, is_causal=True).transpose(1, 2)
        else:
            attn_mask = (
                pos_ids.view(1, 1, 1, S) < seq_lens.to(torch.int64).clamp(1, S).view(B, 1, 1, 1)
                if seq_lens is not None
                else None
            )
            attn = F.scaled_dot_product_attention(q.transpose(1, 2), k_exp, v_exp, attn_mask=attn_mask).transpose(1, 2)
        out = x + self.o_proj(attn.reshape(B, S, self.num_heads * self.head_dim))
        return out, k, v


class _Qwen3VLSlowMLP(nn.Module):
    def __init__(self, cfg: LingBotConfig, device: torch.device) -> None:
        super().__init__()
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.post_attention_layernorm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class Qwen3VLDecoderLayer(nn.Module):
    def __init__(self, cfg: LingBotConfig, device: torch.device) -> None:
        super().__init__()
        self.attn = mark_sliceable(_Qwen3VLSlowAttn(cfg, device))
        self.mlp = mark_sliceable(_Qwen3VLSlowMLP(cfg, device))
        self.requires_grad_(False)

    def load_weights(self, loader: SafetensorLoader, prefix: str, device: torch.device) -> None:
        with torch.no_grad():
            self.attn.input_layernorm.weight.copy_(
                loader.tensor(f"{prefix}.input_layernorm.weight", device=device)
            )
            self.attn.q_norm.weight.copy_(loader.tensor(f"{prefix}.self_attn.q_norm.weight", device=device))
            self.attn.k_norm.weight.copy_(loader.tensor(f"{prefix}.self_attn.k_norm.weight", device=device))
            loader.load_linear(self.attn.q_proj, f"{prefix}.self_attn.q_proj", device=device)
            loader.load_linear(self.attn.k_proj, f"{prefix}.self_attn.k_proj", device=device)
            loader.load_linear(self.attn.v_proj, f"{prefix}.self_attn.v_proj", device=device)
            loader.load_linear(self.attn.o_proj, f"{prefix}.self_attn.o_proj", device=device)
            self.mlp.post_attention_layernorm.weight.copy_(
                loader.tensor(f"{prefix}.post_attention_layernorm.weight", device=device)
            )
            loader.load_linear(self.mlp.gate_proj, f"{prefix}.mlp.gate_proj", device=device)
            loader.load_linear(self.mlp.up_proj, f"{prefix}.mlp.up_proj", device=device)
            loader.load_linear(self.mlp.down_proj, f"{prefix}.mlp.down_proj", device=device)

    def forward(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        pos_ids: torch.Tensor,
        seq_lens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, k, v = self.attn(x, rope_cos, rope_sin, pos_ids, seq_lens)
        x = self.mlp(x)
        return x, k, v


class LingBotSlowStage(SlowBackbone):
    """Pipeline-capable System-2 Qwen3-VL-4B Slow encoder for LingBot-VLA 2.0."""

    def __init__(
        self,
        cfg: LingBotConfig,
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
        self.layer_end = cfg.num_layers if layer_end is None else layer_end
        self.is_first_stage = is_first_stage
        self.is_last_stage = is_last_stage

        if is_first_stage and self.layer_end < len(cfg.deepstack_visual_indexes):
            raise ValueError(
                f"Stage 0 of LingBotSlowStage must cover at least {len(cfg.deepstack_visual_indexes)} "
                f"Qwen3-VL layers for DeepStack visual fusion (got layer_end={self.layer_end})"
            )

        self.channel = TemporalChannel(
            layers=cfg.num_layers,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            seq_len=cfg.prefix_seq_len,
            spatial_rope=False,
            relative_time_rope=False,
            mode="kv",
        )
        self.obs_shape = (cfg.num_cameras, 3, cfg.image_size, cfg.image_size)

        if is_first_stage:
            self.vision_tower: Optional[Qwen3VLVisionTower] = Qwen3VLVisionTower(
                hidden_size=cfg.vision_width,
                out_hidden_size=cfg.vlm_width,
                intermediate_size=cfg.vision_mlp_dim,
                num_layers=cfg.vision_layers,
                num_heads=cfg.vision_heads,
                image_size=cfg.image_size,
                patch_size=cfg.patch_size,
                spatial_merge_size=cfg.spatial_merge_size,
                temporal_patch_size=cfg.temporal_patch_size,
                num_position_embeddings=cfg.num_vision_pos_embeds,
                deepstack_visual_indexes=cfg.deepstack_visual_indexes,
                device=dev,
            )
            self.register_buffer(
                "vstart_emb",
                torch.zeros((1, 1, cfg.vlm_width), dtype=torch.bfloat16, device=dev),
            )
            self.register_buffer(
                "vend_emb",
                torch.zeros((1, 1, cfg.vlm_width), dtype=torch.bfloat16, device=dev),
            )
            self.register_buffer(
                "img_token_idx",
                torch.tensor(cfg.image_token_indices(), dtype=torch.long, device=dev),
            )
            self.register_buffer(
                "task_query_embs",
                torch.zeros((cfg.total_task_query_tokens, cfg.vlm_width), dtype=torch.bfloat16, device=dev),
            )
            self._init_prompt_ring(cfg.text_slot_capacity, cfg.vlm_width, cfg.prefix_seq_len, dev)
        else:
            self.vision_tower = None

        rope_cos, rope_sin = _build_lingbot_slow_mrope_cos_sin(cfg, dev)
        self.register_buffer("rope_cos", rope_cos)
        self.register_buffer("rope_sin", rope_sin)
        self.register_buffer("pos_ids", torch.arange(cfg.prefix_seq_len, dtype=torch.int64, device=dev))
        self.layers = nn.ModuleList(
            [Qwen3VLDecoderLayer(cfg, dev) for _ in range(self.layer_start, self.layer_end)]
        )
        self.final_norm = RMSNorm(cfg.vlm_width, eps=cfg.rms_norm_eps, device=dev) if is_last_stage else None

        self._embed_weight_cpu: Optional[torch.Tensor] = None
        self._task_query_cpu: Optional[torch.Tensor] = (
            torch.zeros((cfg.total_task_query_tokens, cfg.vlm_width), dtype=torch.bfloat16)
            if is_first_stage and cfg.total_task_query_tokens > 0
            else None
        )
        self._checkpoint_dir: Optional[Path] = None
        self._tokenizer: Any = None
        self.requires_grad_(False)

    def _load_static_task_queries(self, loader: SafetensorLoader, m_prefix: str) -> torch.Tensor:
        """Precomputes the static perceptual query embeddings appended after valid language tokens."""
        n_task = self.cfg.num_task_tokens
        cur_depth = _pool_align_tokens(
            loader.tensor(f"{m_prefix}depth_align_embs", device="cpu", dtype=torch.float32),
            n_task,
        )
        if self.cfg.use_future_video and self.cfg.use_current_shared_task_proj:
            cur_vid = _pool_align_tokens(
                loader.tensor(f"{m_prefix}current_video_align_embs", device="cpu", dtype=torch.float32),
                n_task,
            )
            w_cur = loader.tensor(f"{m_prefix}current_shared_task_proj.weight", device="cpu", dtype=torch.float32)
            b_cur = loader.tensor(f"{m_prefix}current_shared_task_proj.bias", device="cpu", dtype=torch.float32)
            cur_task = F.linear(torch.cat([cur_depth, cur_vid], dim=-1), w_cur, b_cur)
        else:
            cur_task = cur_depth

        segs: List[torch.Tensor] = [cur_task]
        if self.cfg.use_future_video and not self.cfg.share_future_depth_query:
            fut_vid_only = _pool_align_tokens(
                loader.tensor(f"{m_prefix}future_video_align_embs", device="cpu", dtype=torch.float32),
                n_task,
            )
            segs.append(fut_vid_only)

        if self.cfg.use_future_depth:
            fut_depth = _pool_align_tokens(
                loader.tensor(f"{m_prefix}future_depth_align_embs", device="cpu", dtype=torch.float32),
                n_task,
            )
            if (
                self.cfg.use_future_video
                and self.cfg.share_future_depth_query
                and self.cfg.use_shared_future_task_proj
            ):
                fut_vid = _pool_align_tokens(
                    loader.tensor(f"{m_prefix}future_video_align_embs", device="cpu", dtype=torch.float32),
                    n_task,
                )
                w_fut = loader.tensor(f"{m_prefix}future_shared_task_proj.weight", device="cpu", dtype=torch.float32)
                b_fut = loader.tensor(f"{m_prefix}future_shared_task_proj.bias", device="cpu", dtype=torch.float32)
                fut_task = F.linear(torch.cat([fut_depth, fut_vid], dim=-1), w_fut, b_fut)
            else:
                fut_task = fut_depth
            segs.append(fut_task)

        return torch.cat(segs, dim=0).to(dtype=torch.bfloat16).contiguous()

    def load_weights(
        self,
        loader: SafetensorLoader,
        device: Union[str, torch.device],
        *,
        embed_weight_cpu: Optional[torch.Tensor] = None,
        task_query_cpu: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        dev = torch.device(device)
        self._checkpoint_dir = loader.ckpt_dir
        m_prefix = "model." if loader.has("model.action_in_proj.weight") else ""
        q_root = f"{m_prefix}qwenvl_with_expert.qwenvl.model"

        if embed_weight_cpu is None:
            embed_weight_cpu = loader.tensor(
                f"{q_root}.language_model.embed_tokens.weight",
                device="cpu",
                dtype=torch.bfloat16,
            )
        if task_query_cpu is None and self.cfg.use_depth_align:
            task_query_cpu = self._load_static_task_queries(loader, m_prefix)

        if self.is_first_stage:
            assert self.vision_tower is not None
            self.vision_tower.load_weights(loader, f"{q_root}.visual", dev)
            with torch.no_grad():
                self.vstart_emb.copy_(embed_weight_cpu[_QWEN_VISION_START_ID].view(1, 1, -1).to(device=dev))
                self.vend_emb.copy_(embed_weight_cpu[_QWEN_VISION_END_ID].view(1, 1, -1).to(device=dev))
                if task_query_cpu is not None and self.task_query_embs.numel() > 0:
                    self.task_query_embs.copy_(task_query_cpu.to(device=dev))
            self._embed_weight_cpu = embed_weight_cpu
            self._task_query_cpu = task_query_cpu

        for local_i, layer in enumerate(self.layers):
            g_idx = self.layer_start + local_i
            layer.load_weights(loader, f"{q_root}.language_model.layers.{g_idx}", dev)

        if self.is_last_stage and self.final_norm is not None:
            with torch.no_grad():
                self.final_norm.weight.copy_(
                    loader.tensor(f"{q_root}.language_model.norm.weight", device=dev)
                )
        return embed_weight_cpu, task_query_cpu

    def _get_tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = load_hf_tokenizer(self.cfg.tokenizer_repo, checkpoint_dir=self._checkpoint_dir)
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
        vis_pref = self.cfg.vision_prefix_len
        slot_cap = self.cfg.text_slot_capacity
        n_task_q = self.cfg.total_task_query_tokens
        task_q_cpu = (
            self._task_query_cpu
            if self._task_query_cpu is not None
            else self.task_query_embs.detach().cpu()
        )

        if isinstance(prompt, torch.Tensor) and prompt.is_floating_point():
            emb_in = prompt.squeeze(0) if prompt.ndim == 3 and prompt.size(0) == 1 else prompt
            if emb_in.ndim != 2 or emb_in.size(1) != self.cfg.vlm_width:
                raise ValueError(
                    f"Floating-point prompt embedding must have shape [L, {self.cfg.vlm_width}], "
                    f"got {tuple(prompt.shape)}"
                )
            valid_lang_len = max(1, min(int(emb_in.size(0)), self.cfg.prompt_len))
            lang_valid = emb_in[:valid_lang_len].detach().cpu().to(dtype=torch.bfloat16)
            segs = [lang_valid, task_q_cpu] if n_task_q > 0 else [lang_valid]
            packed = torch.cat(segs, dim=0)
            valid_text_len = int(packed.size(0))
            if packed.size(0) < slot_cap:
                packed = F.pad(packed, (0, 0, 0, slot_cap - packed.size(0)), value=0.0)
            self._write_prompt_slot(packed, vis_pref + valid_text_len, stream_id, busy_rows)
            return

        if self._embed_weight_cpu is None:
            raise RuntimeError(
                "LingBotSlowBackbone cannot embed text or token IDs without loaded vocabulary weights; "
                "load a checkpoint or pass 2D floating-point prompt embeddings [L, vlm_width]"
            )

        if isinstance(prompt, str):
            tok = self._get_tokenizer()
            ids = encode_lingbot_prompt_ids(
                tok,
                prompt,
                use_qwen3_chat_template=self.cfg.use_qwen3_chat_template,
            )
        elif isinstance(prompt, torch.Tensor):
            ids = [int(v) for v in prompt.flatten().tolist()]
        else:
            ids = [int(v) for v in prompt]

        if not ids:
            ids = [_QWEN_PAD_ID]
        ids = ids[: self.cfg.prompt_len]
        valid_lang_len = len(ids)

        idx_t = torch.tensor(ids, dtype=torch.long)
        lang_valid_cpu = F.embedding(idx_t, self._embed_weight_cpu)
        segs_cpu = [lang_valid_cpu, task_q_cpu] if n_task_q > 0 else [lang_valid_cpu]
        packed_cpu = torch.cat(segs_cpu, dim=0)
        valid_text_len = valid_lang_len + n_task_q
        if packed_cpu.size(0) < slot_cap:
            pad_emb = self._embed_weight_cpu[_QWEN_PAD_ID].unsqueeze(0).expand(slot_cap - packed_cpu.size(0), -1)
            packed_cpu = torch.cat([packed_cpu, pad_emb], dim=0)
        self._write_prompt_slot(packed_cpu, vis_pref + valid_text_len, stream_id, busy_rows)

    def encode_prefix_embeds(
        self,
        obs: torch.Tensor,
        prompt_slot_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        assert self.is_first_stage and self.vision_tower is not None
        B = obs.size(0)
        if prompt_slot_ids is None:
            prompt_slot_ids = self._resolve_prompt_slot_ids(B, obs.device)
        text_embs = self.lang_embeds.index_select(0, prompt_slot_ids.to(torch.int64))
        vis_merged, deepstack_outs = self.vision_tower(obs)

        segs: List[torch.Tensor] = []
        if self.cfg.use_vision_boundaries:
            vstart = self.vstart_emb.expand(B, -1, -1)
            vend = self.vend_emb.expand(B, -1, -1)
            for cam_i in range(self.cfg.num_cameras):
                segs.extend((vstart, vis_merged[:, cam_i], vend))
        else:
            segs.append(vis_merged.reshape(B, -1, self.cfg.vlm_width))
        segs.append(text_embs)
        return torch.cat(segs, dim=1), deepstack_outs

    def forward(self, obs_or_hidden: torch.Tensor, ctx: SlowCaptureContext) -> torch.Tensor:
        B = obs_or_hidden.size(0)
        probe_mode = bool(ctx._probe_mode)
        slot_ids = (
            self._resolve_prompt_slot_ids(B, obs_or_hidden.device, ctx)
            if self.is_first_stage
            else None
        )
        seq_lens = ctx.seq_lens
        if seq_lens is None and not probe_mode and self.is_first_stage:
            assert slot_ids is not None
            seq_lens = self.stream_seq_lens_gpu.index_select(0, slot_ids)
            ctx.seq_lens = seq_lens

        deepstack_outs: Optional[List[torch.Tensor]] = None
        if self.is_first_stage:
            x, deepstack_outs = self.encode_prefix_embeds(obs_or_hidden, prompt_slot_ids=slot_ids)
        else:
            x = obs_or_hidden

        for local_i, layer in enumerate(self.layers):
            g_idx = self.layer_start + local_i
            x, k, v = layer(x, self.rope_cos, self.rope_sin, self.pos_ids, seq_lens)
            ctx.write_layer_kv(g_idx, k, v)
            if deepstack_outs is not None and g_idx < len(deepstack_outs):
                x = x.index_add(1, self.img_token_idx, deepstack_outs[g_idx].to(x.dtype))

        if self.is_last_stage and self.final_norm is not None:
            x = self.final_norm(x)
        return x

    def split_pipeline(self, stage_devices: Sequence[int]) -> List[nn.Module]:
        P = len(stage_devices)
        if P == 1:
            return [self.to(device=f"cuda:{int(stage_devices[0])}")]
        if not (self.is_first_stage and self.is_last_stage):
            raise RuntimeError("split_pipeline requires a full unsplit LingBotSlowBackbone")
        L = len(self.layers)
        if P > L:
            raise ValueError(f"Cannot split {L} LingBot Qwen3-VL layers across {P} pipeline stages")

        stages: List[nn.Module] = []
        for p in range(P):
            lo = (p * L) // P
            hi = ((p + 1) * L) // P
            dev = torch.device(f"cuda:{int(stage_devices[p])}")
            stg = LingBotSlowStage(
                self.cfg,
                layer_start=lo,
                layer_end=hi,
                is_first_stage=(p == 0),
                is_last_stage=(p == P - 1),
                device=dev,
            )
            with torch.no_grad():
                if p == 0:
                    assert stg.vision_tower is not None and self.vision_tower is not None
                    stg._copy_prompt_ring_from(self, dev)
                    stg.vision_tower.load_state_dict(self.vision_tower.state_dict())
                    stg.vstart_emb.copy_(self.vstart_emb.to(device=dev))
                    stg.vend_emb.copy_(self.vend_emb.to(device=dev))
                    stg.task_query_embs.copy_(self.task_query_embs.to(device=dev))
                    stg._embed_weight_cpu = self._embed_weight_cpu
                    stg._task_query_cpu = self._task_query_cpu
                    stg._checkpoint_dir = self._checkpoint_dir
                    stg._tokenizer = self._tokenizer
                for idx_local in range(hi - lo):
                    stg.layers[idx_local].load_state_dict(self.layers[lo + idx_local].state_dict())
                if p == P - 1 and stg.final_norm is not None and self.final_norm is not None:
                    stg.final_norm.load_state_dict(self.final_norm.state_dict())
            stages.append(stg)
        return stages


LingBotSlowBackbone = LingBotSlowStage


class _F32Linear(nn.Module):
    """Inference-only float32 Linear storing weights as buffers so deploy_modules() preserves FP32."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        device: Optional[Union[str, torch.device]] = None,
        zero_init: bool = False,
        init_weights: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        if zero_init:
            w = torch.zeros((out_features, in_features), dtype=torch.float32, device=device)
        elif init_weights:
            w = torch.empty((out_features, in_features), dtype=torch.float32, device=device)
            nn.init.normal_(w, mean=0.0, std=0.02)
        else:
            w = torch.empty((out_features, in_features), dtype=torch.float32, device=device)
        self.register_buffer("weight", w)
        if bias:
            b = torch.zeros((out_features,), dtype=torch.float32, device=device)
            self.register_buffer("bias", b)
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class LingBotAdaRMSNorm(nn.Module):
    """FiLM-modulated Adaptive RMSNorm used in LingBot-VLA2's Qwen2 Action Expert (no residual gate)."""

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        *,
        eps: float = 1e-6,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.register_buffer("weight", torch.ones((dim,), dtype=torch.float32, device=device))
        self.gamma = _F32Linear(cond_dim, dim, bias=True, device=device, zero_init=True)
        self.beta = _F32Linear(cond_dim, dim, bias=True, device=device, zero_init=True)
        self.requires_grad_(False)

    def load_weights(self, loader: SafetensorLoader, prefix: str, device: torch.device) -> None:
        with torch.no_grad():
            self.weight.copy_(loader.tensor(f"{prefix}.weight", device=device, dtype=torch.float32))
        loader.load_linear(self.gamma, f"{prefix}.gamma", device=device, dtype=torch.float32)  # type: ignore[arg-type]
        loader.load_linear(self.beta, f"{prefix}.beta", device=device, dtype=torch.float32)  # type: ignore[arg-type]

    def forward(self, x: torch.Tensor, cond_f32: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = self.weight * (x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps))
        g = self.gamma(cond_f32).unsqueeze(1)
        b = self.beta(cond_f32).unsqueeze(1)
        return ((1.0 + g) * normed + b).to(dtype=torch.bfloat16)


@triton.jit
def _scatter_moe_pairs_kernel(
    sorted_exp_ptr,
    order_ptr,
    raw_starts_ptr,
    tile_starts_ptr,
    padded_pair_ptr,
    M_total,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * 256 + tl.arange(0, 256)
    valid = offs < M_total
    exp_id = tl.load(sorted_exp_ptr + offs, mask=valid, other=0)
    raw_start = tl.load(raw_starts_ptr + exp_id, mask=valid, other=0)
    tile_start = tl.load(tile_starts_ptr + exp_id, mask=valid, other=0)
    dst_slot = tile_start * BLOCK_M + (offs - raw_start)
    pair_val = tl.load(order_ptr + offs, mask=valid, other=-1).to(tl.int32)
    tl.store(padded_pair_ptr + dst_slot, pair_val, mask=valid)


@triton.jit
def _assign_moe_tile_experts_kernel(
    tile_starts_ptr,
    tiles_per_e_ptr,
    tile_expert_ptr,
    MAX_TILES,
    E: tl.constexpr,
):
    pid = tl.program_id(0)
    ot = pid * 64 + tl.arange(0, 64)
    mask_t = ot < MAX_TILES
    e_ids = tl.arange(0, E)
    ts = tl.load(tile_starts_ptr + e_ids)
    te = tl.load(tiles_per_e_ptr + e_ids)
    total_tiles = tl.sum(te, axis=0)
    match = (ot[:, None] >= ts[None, :]) & (ot[:, None] < (ts + te)[None, :])
    exp_val = tl.sum(tl.where(match, e_ids[None, :], 0), axis=1)
    tl.store(tile_expert_ptr + ot, tl.where(ot < total_tiles, exp_val, -1), mask=mask_t)


@triton.jit
def _moe_gemm_up_kernel(
    x_ptr,
    w_ptr,
    w_gate_scale_ptr,
    w_up_scale_ptr,
    act_scale_ptr,
    tile_expert_ptr,
    padded_pair_ptr,
    out_act_ptr,
    D: tl.constexpr,
    I: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_FP8: tl.constexpr,
):
    tile_id = tl.program_id(0)
    pid_n = tl.program_id(1)
    exp_id = tl.load(tile_expert_ptr + tile_id)
    if exp_id < 0:
        return

    offs_m = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
    pair_ids = tl.load(padded_pair_ptr + offs_m)
    valid_m = pair_ids >= 0
    tok_ids = tl.where(valid_m, pair_ids // TOP_K, 0)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < I

    acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    w_gate_base = w_ptr + exp_id.to(tl.int64) * (2 * I * D)
    w_up_base = w_gate_base + I * D

    for k0 in range(0, D, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < D
        x_tile = tl.load(
            x_ptr + tok_ids[:, None] * D + offs_k[None, :],
            mask=valid_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        wg_nk = tl.load(
            w_gate_base + offs_n[:, None] * D + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        )
        wu_nk = tl.load(
            w_up_base + offs_n[:, None] * D + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        )
        acc_gate = tl.dot(x_tile, tl.trans(wg_nk), acc_gate)
        acc_up = tl.dot(x_tile, tl.trans(wu_nk), acc_up)

    if USE_FP8:
        act_s = tl.load(act_scale_ptr)
        gs = tl.load(w_gate_scale_ptr + exp_id * I + offs_n, mask=mask_n, other=0.0) * act_s
        us = tl.load(w_up_scale_ptr + exp_id * I + offs_n, mask=mask_n, other=0.0) * act_s
        acc_gate = acc_gate * gs[None, :]
        acc_up = acc_up * us[None, :]

    act = (acc_gate * tl.sigmoid(acc_gate) * acc_up).to(tl.bfloat16)
    tl.store(out_act_ptr + offs_m[:, None] * I + offs_n[None, :], act, mask=valid_m[:, None] & mask_n[None, :])


@triton.jit
def _moe_gemm_down_kernel(
    act_ptr,
    w_ptr,
    w_down_scale_ptr,
    act_scale_ptr,
    w_rout_ptr,
    tile_expert_ptr,
    padded_pair_ptr,
    out_pair_ptr,
    D: tl.constexpr,
    I: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    USE_FP8: tl.constexpr,
):
    tile_id = tl.program_id(0)
    pid_n = tl.program_id(1)
    exp_id = tl.load(tile_expert_ptr + tile_id)
    if exp_id < 0:
        return

    offs_m = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
    pair_ids = tl.load(padded_pair_ptr + offs_m)
    valid_m = pair_ids >= 0

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < D

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    w_down_base = w_ptr + exp_id.to(tl.int64) * (D * I)

    for k0 in range(0, I, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < I
        a_tile = tl.load(
            act_ptr + offs_m[:, None] * I + offs_k[None, :],
            mask=valid_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        wd_nk = tl.load(
            w_down_base + offs_n[:, None] * I + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        )
        acc = tl.dot(a_tile, tl.trans(wd_nk), acc)

    if USE_FP8:
        ds = tl.load(w_down_scale_ptr + exp_id * D + offs_n, mask=mask_n, other=0.0) * tl.load(act_scale_ptr)
        acc = acc * ds[None, :]

    rw = tl.load(w_rout_ptr + pair_ids, mask=valid_m, other=0.0).to(tl.float32)
    out_val = (acc * rw[:, None]).to(tl.bfloat16)
    safe_pair = tl.where(valid_m, pair_ids, 0)
    tl.store(out_pair_ptr + safe_pair[:, None] * D + offs_n[None, :], out_val, mask=valid_m[:, None] & mask_n[None, :])


_LINGBOT_CUSTOM_OPS_REGISTERED = False


def _schedule_moe_tiles(
    top_idx: torch.Tensor,
    expert_ids_col: torch.Tensor,
    num_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    M_total = int(top_idx.numel())
    max_tiles = (M_total // _MOE_BLOCK_M) + num_experts

    flat_exp = top_idx.reshape(-1)
    order = torch.argsort(flat_exp)
    sorted_exp = flat_exp.index_select(0, order)

    counts = (sorted_exp.unsqueeze(0) == expert_ids_col).sum(dim=1, dtype=torch.int32)
    tiles_per_e = (counts + (_MOE_BLOCK_M - 1)) // _MOE_BLOCK_M
    tile_starts = tiles_per_e.cumsum(0, dtype=torch.int32) - tiles_per_e
    raw_starts = counts.cumsum(0, dtype=torch.int32) - counts

    padded_pair = torch.full((max_tiles * _MOE_BLOCK_M,), -1, dtype=torch.int32, device=top_idx.device)
    tile_expert = torch.empty((max_tiles,), dtype=torch.int32, device=top_idx.device)

    _scatter_moe_pairs_kernel[(triton.cdiv(M_total, 256),)](
        sorted_exp,
        order,
        raw_starts,
        tile_starts,
        padded_pair,
        M_total,
        BLOCK_M=_MOE_BLOCK_M,
    )
    _assign_moe_tile_experts_kernel[(triton.cdiv(max_tiles, 64),)](
        tile_starts,
        tiles_per_e,
        tile_expert,
        max_tiles,
        E=num_experts,
    )
    return padded_pair, tile_expert, M_total, max_tiles


def _routed_moe_bf16_impl(
    h_flat: torch.Tensor,
    top_idx: torch.Tensor,
    w_flat: torch.Tensor,
    expert_ids_col: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    dummy_scale: torch.Tensor,
) -> torch.Tensor:
    N, D = h_flat.shape
    K = int(top_idx.size(1))
    E = int(gate_up_weight.size(0))
    I = int(down_weight.size(2))
    padded_pair, tile_expert, M_total, max_tiles = _schedule_moe_tiles(top_idx, expert_ids_col, E)

    out_act = torch.empty((max_tiles * _MOE_BLOCK_M, I), dtype=torch.bfloat16, device=h_flat.device)
    out_pair = torch.empty((M_total, D), dtype=torch.bfloat16, device=h_flat.device)
    block_n_up = 128 if I >= 128 else 64
    block_n_dn = 128 if D >= 128 else 64

    _moe_gemm_up_kernel[(max_tiles, triton.cdiv(I, block_n_up))](
        h_flat,
        gate_up_weight,
        dummy_scale,
        dummy_scale,
        dummy_scale,
        tile_expert,
        padded_pair,
        out_act,
        D=D,
        I=I,
        TOP_K=K,
        BLOCK_M=_MOE_BLOCK_M,
        BLOCK_N=block_n_up,
        BLOCK_K=64,
        USE_FP8=False,
        num_warps=4,
        num_stages=3,
    )
    _moe_gemm_down_kernel[(max_tiles, triton.cdiv(D, block_n_dn))](
        out_act,
        down_weight,
        dummy_scale,
        dummy_scale,
        w_flat,
        tile_expert,
        padded_pair,
        out_pair,
        D=D,
        I=I,
        BLOCK_M=_MOE_BLOCK_M,
        BLOCK_N=block_n_dn,
        BLOCK_K=64,
        USE_FP8=False,
        num_warps=4,
        num_stages=3,
    )
    return out_pair.view(N, K, D).sum(dim=1)


def _routed_moe_fp8_impl(
    h_flat: torch.Tensor,
    top_idx: torch.Tensor,
    w_flat: torch.Tensor,
    expert_ids_col: torch.Tensor,
    gate_up_fp8: torch.Tensor,
    down_fp8: torch.Tensor,
    w_gate_scale: torch.Tensor,
    w_up_scale: torch.Tensor,
    w_down_scale: torch.Tensor,
    up_act_scale: torch.Tensor,
    inv_up_act_scale: torch.Tensor,
    down_act_scale: torch.Tensor,
    inv_down_act_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, D = h_flat.shape
    K = int(top_idx.size(1))
    E = int(gate_up_fp8.size(0))
    I = int(down_fp8.size(2))
    padded_pair, tile_expert, M_total, max_tiles = _schedule_moe_tiles(top_idx, expert_ids_col, E)

    out_act = torch.empty((max_tiles * _MOE_BLOCK_M, I), dtype=torch.bfloat16, device=h_flat.device)
    out_pair = torch.empty((M_total, D), dtype=torch.bfloat16, device=h_flat.device)
    block_n_up = 128 if I >= 128 else 64
    block_n_dn = 128 if D >= 128 else 64

    x_fp8 = (h_flat.float() * inv_up_act_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    _moe_gemm_up_kernel[(max_tiles, triton.cdiv(I, block_n_up))](
        x_fp8,
        gate_up_fp8,
        w_gate_scale,
        w_up_scale,
        up_act_scale,
        tile_expert,
        padded_pair,
        out_act,
        D=D,
        I=I,
        TOP_K=K,
        BLOCK_M=_MOE_BLOCK_M,
        BLOCK_N=block_n_up,
        BLOCK_K=128 if D >= 128 else 64,
        USE_FP8=True,
        num_warps=4,
        num_stages=3,
    )
    act_fp8 = (out_act.float() * inv_down_act_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    _moe_gemm_down_kernel[(max_tiles, triton.cdiv(D, block_n_dn))](
        act_fp8,
        down_fp8,
        w_down_scale,
        down_act_scale,
        w_flat,
        tile_expert,
        padded_pair,
        out_pair,
        D=D,
        I=I,
        BLOCK_M=_MOE_BLOCK_M,
        BLOCK_N=block_n_dn,
        BLOCK_K=128 if I >= 128 else 64,
        USE_FP8=True,
        num_warps=4,
        num_stages=3,
    )
    return out_pair.view(N, K, D).sum(dim=1), out_act, padded_pair


def _ensure_lingbot_custom_ops() -> None:
    global _LINGBOT_CUSTOM_OPS_REGISTERED
    if _LINGBOT_CUSTOM_OPS_REGISTERED:
        return

    @torch.library.custom_op("duort_lingbot::routed_moe_bf16", mutates_args=())
    def routed_moe_bf16(
        h_flat: torch.Tensor,
        top_idx: torch.Tensor,
        w_flat: torch.Tensor,
        expert_ids_col: torch.Tensor,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        dummy_scale: torch.Tensor,
    ) -> torch.Tensor:
        return _routed_moe_bf16_impl(
            h_flat, top_idx, w_flat, expert_ids_col, gate_up_weight, down_weight, dummy_scale
        )

    @routed_moe_bf16.register_fake
    def _routed_moe_bf16_fake(
        h_flat: torch.Tensor,
        top_idx: torch.Tensor,
        w_flat: torch.Tensor,
        expert_ids_col: torch.Tensor,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        dummy_scale: torch.Tensor,
    ) -> torch.Tensor:
        return torch.empty_like(h_flat)

    @torch.library.custom_op("duort_lingbot::routed_moe_fp8", mutates_args=())
    def routed_moe_fp8(
        h_flat: torch.Tensor,
        top_idx: torch.Tensor,
        w_flat: torch.Tensor,
        expert_ids_col: torch.Tensor,
        gate_up_fp8: torch.Tensor,
        down_fp8: torch.Tensor,
        w_gate_scale: torch.Tensor,
        w_up_scale: torch.Tensor,
        w_down_scale: torch.Tensor,
        up_act_scale: torch.Tensor,
        inv_up_act_scale: torch.Tensor,
        down_act_scale: torch.Tensor,
        inv_down_act_scale: torch.Tensor,
    ) -> torch.Tensor:
        routed_out, _, _ = _routed_moe_fp8_impl(
            h_flat,
            top_idx,
            w_flat,
            expert_ids_col,
            gate_up_fp8,
            down_fp8,
            w_gate_scale,
            w_up_scale,
            w_down_scale,
            up_act_scale,
            inv_up_act_scale,
            down_act_scale,
            inv_down_act_scale,
        )
        return routed_out

    @routed_moe_fp8.register_fake
    def _routed_moe_fp8_fake(
        h_flat: torch.Tensor,
        top_idx: torch.Tensor,
        w_flat: torch.Tensor,
        expert_ids_col: torch.Tensor,
        gate_up_fp8: torch.Tensor,
        down_fp8: torch.Tensor,
        w_gate_scale: torch.Tensor,
        w_up_scale: torch.Tensor,
        w_down_scale: torch.Tensor,
        up_act_scale: torch.Tensor,
        inv_up_act_scale: torch.Tensor,
        down_act_scale: torch.Tensor,
        inv_down_act_scale: torch.Tensor,
    ) -> torch.Tensor:
        return torch.empty_like(h_flat)

    _LINGBOT_CUSTOM_OPS_REGISTERED = True


class LingBotSparseMoE(nn.Module):
    """CUDA-Graph-safe 32-expert top-4 Sparse-MoE + Shared-Expert block (BF16 or per-channel FP8)."""

    def __init__(
        self,
        cfg: LingBotConfig,
        *,
        use_fp8: bool,
        device: torch.device,
        init_weights: bool = True,
    ) -> None:
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.top_k
        self.hidden_size = cfg.expert_width
        self.moe_inter = cfg.moe_intermediate_size
        self.shared_inter = cfg.shared_intermediate_size
        self.router_activation = cfg.router_activation
        self.routed_scaling_factor = cfg.routed_scaling_factor
        self.use_shared_expert_gate = cfg.use_shared_expert_gate
        self.use_fp8 = use_fp8 and (self.hidden_size % 16 == 0) and (self.moe_inter % 16 == 0)
        if use_fp8 and not self.use_fp8:
            raise ValueError(
                f"LingBotSparseMoE FP8 requires expert_width ({self.hidden_size}) and "
                f"moe_intermediate_size ({self.moe_inter}) to be multiples of 16"
            )
        if self.use_fp8 and device.type == "cuda":
            require_fp8_device(device)
        if (self.num_experts & (self.num_experts - 1)) != 0:
            raise ValueError(f"LingBotSparseMoE requires power-of-2 num_experts, got {self.num_experts}")
        _ensure_lingbot_custom_ops()

        self.gate = _F32Linear(
            self.hidden_size, self.num_experts, bias=False, device=device, init_weights=init_weights
        )
        self.register_buffer(
            "e_score_correction_bias",
            torch.zeros((self.num_experts,), dtype=torch.float32, device=device),
        )
        self.register_buffer(
            "expert_ids_col",
            torch.arange(self.num_experts, dtype=torch.int64, device=device).unsqueeze(1),
        )

        E, D, I = self.num_experts, self.hidden_size, self.moe_inter
        if self.use_fp8:
            self.register_parameter("gate_up_weight", None)
            self.register_parameter("down_weight", None)
            self.register_buffer(
                "gate_up_fp8",
                torch.zeros((E, 2 * I, D), dtype=torch.float8_e4m3fn, device=device),
            )
            self.register_buffer(
                "down_fp8",
                torch.zeros((E, D, I), dtype=torch.float8_e4m3fn, device=device),
            )
            self.register_buffer("w_gate_scale", torch.ones((E, I), dtype=torch.float32, device=device) * (0.02 / 448.0))
            self.register_buffer("w_up_scale", torch.ones((E, I), dtype=torch.float32, device=device) * (0.02 / 448.0))
            self.register_buffer("w_down_scale", torch.ones((E, D), dtype=torch.float32, device=device) * (0.02 / 448.0))
            self.register_buffer("up_act_scale", torch.full((1,), 8.0 / 448.0, dtype=torch.float32, device=device))
            self.register_buffer("inv_up_act_scale", torch.full((1,), 448.0 / 8.0, dtype=torch.float32, device=device))
            self.register_buffer("down_act_scale", torch.full((1,), 8.0 / 448.0, dtype=torch.float32, device=device))
            self.register_buffer("inv_down_act_scale", torch.full((1,), 448.0 / 8.0, dtype=torch.float32, device=device))
            if init_weights:
                self._init_random_fp8()
        else:
            if init_weights:
                gu_init = torch.randn((E, 2 * I, D), dtype=torch.bfloat16, device=device) * 0.02
                dn_init = torch.randn((E, D, I), dtype=torch.bfloat16, device=device) * 0.02
            else:
                gu_init = torch.empty((E, 2 * I, D), dtype=torch.bfloat16, device=device)
                dn_init = torch.empty((E, D, I), dtype=torch.bfloat16, device=device)
            self.gate_up_weight = nn.Parameter(gu_init, requires_grad=False)
            self.down_weight = nn.Parameter(dn_init, requires_grad=False)
            self.register_buffer("dummy_scale", torch.ones((1,), dtype=torch.float32, device=device))

        self.shared_gate_up = FP8Linear(D, 2 * self.shared_inter, use_fp8=use_fp8, device=device)
        self.shared_down = FP8Linear(self.shared_inter, D, use_fp8=use_fp8, device=device)
        self.shared_expert_gate: Optional[nn.Linear] = (
            nn.Linear(D, 1, bias=False, device=device, dtype=torch.bfloat16)
            if self.use_shared_expert_gate
            else None
        )

        self._calibrating: bool = False
        self._obs_up_amax: float = 0.0
        self._obs_down_amax: float = 0.0
        self.requires_grad_(False)

    @torch.no_grad()
    def _init_random_fp8(self) -> None:
        dev = self.gate_up_fp8.device
        E, D, I = self.num_experts, self.hidden_size, self.moe_inter
        gu = torch.randn((E, 2 * I, D), dtype=torch.float32, device=dev) * 0.02
        dn = torch.randn((E, D, I), dtype=torch.float32, device=dev) * 0.02
        self._quantize_routed_weights(gu[:, :I], gu[:, I:], dn)

    @torch.no_grad()
    def _quantize_routed_weights(self, wg_f32: torch.Tensor, wu_f32: torch.Tensor, wd_f32: torch.Tensor) -> None:
        gs = (wg_f32.abs().amax(dim=-1) / 448.0).clamp_min(1e-12)
        us = (wu_f32.abs().amax(dim=-1) / 448.0).clamp_min(1e-12)
        ds = (wd_f32.abs().amax(dim=-1) / 448.0).clamp_min(1e-12)
        qg = (wg_f32 / gs.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        qu = (wu_f32 / us.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        qd = (wd_f32 / ds.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        self.gate_up_fp8.copy_(torch.cat([qg, qu], dim=1))
        self.down_fp8.copy_(qd)
        self.w_gate_scale.copy_(gs)
        self.w_up_scale.copy_(us)
        self.w_down_scale.copy_(ds)

    def load_weights(self, loader: SafetensorLoader, prefix: str, device: torch.device) -> None:
        loader.load_linear(self.gate, f"{prefix}.gate", device=device, dtype=torch.float32)
        with torch.no_grad():
            self.e_score_correction_bias.copy_(
                loader.tensor(f"{prefix}.e_score_correction_bias", device=device, dtype=torch.float32)
            )
            if self.use_fp8:
                wg = loader.tensor(f"{prefix}.experts.gate_proj", device=device, dtype=torch.float32)
                wu = loader.tensor(f"{prefix}.experts.up_proj", device=device, dtype=torch.float32)
                wd = loader.tensor(f"{prefix}.experts.down_proj", device=device, dtype=torch.float32)
                self._quantize_routed_weights(wg, wu, wd)
            else:
                wg = loader.tensor(f"{prefix}.experts.gate_proj", device=device, dtype=torch.bfloat16)
                wu = loader.tensor(f"{prefix}.experts.up_proj", device=device, dtype=torch.bfloat16)
                wd = loader.tensor(f"{prefix}.experts.down_proj", device=device, dtype=torch.bfloat16)
                self.gate_up_weight.copy_(torch.cat([wg, wu], dim=1))
                self.down_weight.copy_(wd)

        sg = loader.tensor(f"{prefix}.shared_expert.gate_proj.weight", device=device)
        su = loader.tensor(f"{prefix}.shared_expert.up_proj.weight", device=device)
        self.shared_gate_up.set_weight(torch.cat([sg, su], dim=0))
        self.shared_down.set_weight(loader.tensor(f"{prefix}.shared_expert.down_proj.weight", device=device))
        if self.shared_expert_gate is not None:
            loader.load_linear(self.shared_expert_gate, f"{prefix}.shared_expert_gate", device=device)

    def begin_calibration(self) -> None:
        if self.use_fp8:
            require_fp8_device(self.gate_up_fp8.device)
            self._calibrating = True
            self._obs_up_amax = 0.0
            self._obs_down_amax = 0.0

    @torch.no_grad()
    def finish_calibration(self) -> None:
        if self.use_fp8 and self._calibrating:
            self._calibrating = False
            su = max(self._obs_up_amax * 1.25 / 448.0, 1e-4)
            sd = max(self._obs_down_amax * 1.25 / 448.0, 1e-4)
            self.up_act_scale.fill_(su)
            self.inv_up_act_scale.fill_(1.0 / su)
            self.down_act_scale.fill_(sd)
            self.inv_down_act_scale.fill_(1.0 / sd)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, S, D = hidden_states.shape
        N = B * S
        h_flat = hidden_states.reshape(N, D).contiguous()
        router_logits = F.linear(h_flat.float(), self.gate.weight)
        if self.router_activation == "sigmoid":
            scores = torch.sigmoid(router_logits)
        else:
            scores = F.softmax(router_logits, dim=-1, dtype=torch.float32)

        _, top_idx = torch.topk(scores + self.e_score_correction_bias.unsqueeze(0), self.top_k, dim=-1)
        w = scores.gather(1, top_idx)
        w = (w / (w.sum(dim=-1, keepdim=True) + 1e-20)) * self.routed_scaling_factor
        w_flat = w.to(dtype=torch.bfloat16).reshape(-1).contiguous()

        if not self.use_fp8:
            routed_out = torch.ops.duort_lingbot.routed_moe_bf16(
                h_flat,
                top_idx,
                w_flat,
                self.expert_ids_col,
                self.gate_up_weight,
                self.down_weight,
                self.dummy_scale,
            )
        elif self._calibrating:
            cur_up = float(h_flat.detach().abs().amax().item())
            if cur_up > self._obs_up_amax:
                self._obs_up_amax = cur_up
            routed_out, out_act, padded_pair = _routed_moe_fp8_impl(
                h_flat,
                top_idx,
                w_flat,
                self.expert_ids_col,
                self.gate_up_fp8,
                self.down_fp8,
                self.w_gate_scale,
                self.w_up_scale,
                self.w_down_scale,
                self.up_act_scale,
                self.inv_up_act_scale,
                self.down_act_scale,
                self.inv_down_act_scale,
            )
            valid_rows = padded_pair >= 0
            if valid_rows.any():
                cur_dn = float(out_act[valid_rows].detach().abs().amax().item())
                if cur_dn > self._obs_down_amax:
                    self._obs_down_amax = cur_dn
        else:
            routed_out = torch.ops.duort_lingbot.routed_moe_fp8(
                h_flat,
                top_idx,
                w_flat,
                self.expert_ids_col,
                self.gate_up_fp8,
                self.down_fp8,
                self.w_gate_scale,
                self.w_up_scale,
                self.w_down_scale,
                self.up_act_scale,
                self.inv_up_act_scale,
                self.down_act_scale,
                self.inv_down_act_scale,
            )

        sg, su = self.shared_gate_up(h_flat).chunk(2, dim=-1)
        shared_out = self.shared_down(F.silu(sg) * su)
        if self.shared_expert_gate is not None:
            shared_out = torch.sigmoid(self.shared_expert_gate(h_flat)) * shared_out
        return (routed_out + shared_out).view(B, S, D)


class _LingBotDenseMLP(nn.Module):
    def __init__(self, cfg: LingBotConfig, *, use_fp8: bool, device: torch.device) -> None:
        super().__init__()
        self.gate_up = FP8Linear(cfg.expert_width, 2 * cfg.expert_mlp_dim, use_fp8=use_fp8, device=device)
        self.down = FP8Linear(cfg.expert_mlp_dim, cfg.expert_width, use_fp8=use_fp8, device=device)
        self.requires_grad_(False)

    def load_weights(self, loader: SafetensorLoader, prefix: str, device: torch.device) -> None:
        wg = loader.tensor(f"{prefix}.gate_proj.weight", device=device)
        wu = loader.tensor(f"{prefix}.up_proj.weight", device=device)
        self.gate_up.set_weight(torch.cat([wg, wu], dim=0))
        self.down.set_weight(loader.tensor(f"{prefix}.down_proj.weight", device=device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


def _lingbot_suffix_self_attention_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact suffix self-attention + float32 LSE for ``[state_tok, action_toks_1..50]``.

    Per ``FlowMatching.embed_suffix`` (``att_masks[:, :2] = True``):
    - Token ``0`` (robot state) attends ONLY to token ``0`` (closed-form single-key attention).
    - Tokens ``1..N-1`` (50 action tokens) attend bidirectionally to ALL ``0..N-1`` suffix tokens.
    """
    B, S_len, H_q, D = q.shape
    H_kv = k.size(2)
    groups = H_q // H_kv
    scale = 1.0 / math.sqrt(D)

    if groups > 1:
        k_full = k.unsqueeze(3).expand(B, S_len, H_kv, groups, D).reshape(B, S_len, H_q, D)
        v_full = v.unsqueeze(3).expand(B, S_len, H_kv, groups, D).reshape(B, S_len, H_q, D)
    else:
        k_full = k
        v_full = v

    # Token 0 (state): single-key exact attention & LSE
    q_st = q[:, :1]
    k_st = k_full[:, :1]
    out_st = v_full[:, :1]
    lse_st = (q_st.float() * k_st.float()).sum(dim=-1) * scale

    # Tokens 1..S-1 (action chunk): FlashAttention-2 over all S_len suffix keys/values
    qt_act = q[:, 1:].transpose(1, 2).contiguous()
    kt_all = k_full.transpose(1, 2).contiguous()
    vt_all = v_full.transpose(1, 2).contiguous()
    out_act_t, lse_act_t, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
        qt_act, kt_all, vt_all, 0.0, False, False, scale=scale
    )
    out_act = out_act_t.transpose(1, 2)
    lse_act = lse_act_t.transpose(1, 2)

    return (
        torch.cat([out_st, out_act], dim=1).contiguous(),
        torch.cat([lse_st, lse_act], dim=1).contiguous(),
    )


class LingBotExpertLayer(nn.Module):
    def __init__(
        self,
        cfg: LingBotConfig,
        *,
        use_fp8: bool,
        device: torch.device,
        init_weights: bool = True,
    ) -> None:
        super().__init__()
        self.num_heads = cfg.action_heads
        self.num_kv_heads = cfg.action_kv_heads
        self.head_dim = cfg.action_head_dim
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.rope_theta = cfg.rope_theta
        self.adanorm_time = cfg.adanorm_time

        if cfg.adanorm_time:
            self.input_layernorm: nn.Module = LingBotAdaRMSNorm(
                cfg.expert_width, cfg.expert_width, eps=cfg.rms_norm_eps, device=device
            )
            self.post_attention_layernorm: nn.Module = LingBotAdaRMSNorm(
                cfg.expert_width, cfg.expert_width, eps=cfg.rms_norm_eps, device=device
            )
        else:
            self.input_layernorm = RMSNorm(cfg.expert_width, eps=cfg.rms_norm_eps, device=device)
            self.post_attention_layernorm = RMSNorm(cfg.expert_width, eps=cfg.rms_norm_eps, device=device)

        # Qwen2 attention uses biases on q_proj, k_proj, v_proj and NO bias on o_proj
        self.qkv_proj = FP8Linear(
            cfg.expert_width, self.q_dim + 2 * self.kv_dim, bias=True, use_fp8=use_fp8, device=device
        )
        self.o_proj = FP8Linear(self.q_dim, cfg.expert_width, bias=False, use_fp8=use_fp8, device=device)

        if cfg.use_moe:
            self.mlp: nn.Module = LingBotSparseMoE(
                cfg, use_fp8=use_fp8, device=device, init_weights=init_weights
            )
        else:
            self.mlp = _LingBotDenseMLP(cfg, use_fp8=use_fp8, device=device)
        self.requires_grad_(False)

    def load_weights(self, loader: SafetensorLoader, prefix: str, device: torch.device) -> None:
        if self.adanorm_time:
            assert isinstance(self.input_layernorm, LingBotAdaRMSNorm)
            assert isinstance(self.post_attention_layernorm, LingBotAdaRMSNorm)
            self.input_layernorm.load_weights(loader, f"{prefix}.input_layernorm", device)
            self.post_attention_layernorm.load_weights(loader, f"{prefix}.post_attention_layernorm", device)
        else:
            with torch.no_grad():
                self.input_layernorm.weight.copy_(loader.tensor(f"{prefix}.input_layernorm.weight", device=device))
                self.post_attention_layernorm.weight.copy_(
                    loader.tensor(f"{prefix}.post_attention_layernorm.weight", device=device)
                )

        wq = loader.tensor(f"{prefix}.self_attn.q_proj.weight", device=device)
        wk = loader.tensor(f"{prefix}.self_attn.k_proj.weight", device=device)
        wv = loader.tensor(f"{prefix}.self_attn.v_proj.weight", device=device)
        bq = loader.tensor(f"{prefix}.self_attn.q_proj.bias", device=device)
        bk = loader.tensor(f"{prefix}.self_attn.k_proj.bias", device=device)
        bv = loader.tensor(f"{prefix}.self_attn.v_proj.bias", device=device)
        self.qkv_proj.set_weight(torch.cat([wq, wk, wv], dim=0), torch.cat([bq, bk, bv], dim=0))
        self.o_proj.set_weight(loader.tensor(f"{prefix}.self_attn.o_proj.weight", device=device))
        self.mlp.load_weights(loader, f"{prefix}.mlp", device)  # type: ignore[operator]

    def forward(
        self,
        x: torch.Tensor,
        cond_f32: torch.Tensor,
        pos_ids: torch.Tensor,
        state: SemanticStateView,
        layer_idx: int,
    ) -> torch.Tensor:
        B, Q_len, _ = x.shape
        h = self.input_layernorm(x, cond_f32) if self.adanorm_time else self.input_layernorm(x)
        qkv = self.qkv_proj(h)
        q, k_suf, v_suf = qkv.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q.view(B, Q_len, self.num_heads, self.head_dim)
        k_suf = k_suf.view(B, Q_len, self.num_kv_heads, self.head_dim)
        v_suf = v_suf.view(B, Q_len, self.num_kv_heads, self.head_dim)

        q = apply_rope_1d(q, pos_ids, rope_theta=self.rope_theta)
        k_suf = apply_rope_1d(k_suf, pos_ids, rope_theta=self.rope_theta)

        out_pre, lse_pre = state.cross_attend(q, layer_idx, return_lse=True)  # type: ignore[misc]
        out_suf, lse_suf = _lingbot_suffix_self_attention_with_lse(q, k_suf, v_suf)
        attn_out = merge_attention_lse(out_pre, lse_pre, out_suf, lse_suf)

        x = x + self.o_proj(attn_out.reshape(B, Q_len, self.q_dim))
        h2 = self.post_attention_layernorm(x, cond_f32) if self.adanorm_time else self.post_attention_layernorm(x)
        return x + self.mlp(h2)


class LingBotFastHead(FastHead):
    """System-1 36-layer Qwen2 Sparse-MoE Flow-Matching Action Head for LingBot-VLA 2.0.

    ``fast_obs`` has shape ``(max_state_dim,)`` carrying the continuous robot state vector;
    Euler timesteps, state/action projections, and FiLM modulations stay in ``float32``.
    """

    fast_obs_is_noise: bool = False
    default_step_dt_ms: Optional[float] = 20.0

    def __init__(
        self,
        cfg: LingBotConfig,
        *,
        device: Union[str, torch.device] = "cuda:0",
        init_weights: bool = True,
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.cfg = cfg
        self.action_dim = cfg.action_dim
        self.chunk_size = cfg.chunk_size
        self.obs_shape = (cfg.max_state_dim,)
        self.max_q_len = max(64, 1 + cfg.chunk_size)
        self.max_q_heads = cfg.action_heads
        self.rtc_conditioning_supported = bool(cfg.rtc_conditioning_supported)

        validate_fast_precision(cfg.fast_precision)
        use_fp8 = cfg.fast_precision == "fp8"

        self.state_proj = _F32Linear(
            cfg.max_state_dim, cfg.expert_width, bias=True, device=dev, init_weights=init_weights
        )
        self.action_in_proj = _F32Linear(
            cfg.max_action_dim, cfg.expert_width, bias=True, device=dev, init_weights=init_weights
        )
        self.action_time_mlp_in = _F32Linear(
            cfg.expert_width * 2, cfg.expert_width, bias=True, device=dev, init_weights=init_weights
        )
        self.action_time_mlp_out = _F32Linear(
            cfg.expert_width, cfg.expert_width, bias=True, device=dev, init_weights=init_weights
        )
        self.layers = nn.ModuleList(
            [
                LingBotExpertLayer(cfg, use_fp8=use_fp8, device=dev, init_weights=init_weights)
                for _ in range(cfg.num_layers)
            ]
        )
        if cfg.final_norm_adanorm:
            self.final_norm: nn.Module = LingBotAdaRMSNorm(
                cfg.expert_width, cfg.expert_width, eps=cfg.rms_norm_eps, device=dev
            )
        else:
            self.final_norm = RMSNorm(cfg.expert_width, eps=cfg.rms_norm_eps, device=dev)
        self.action_out_proj = _F32Linear(
            cfg.expert_width, cfg.max_action_dim, bias=True, device=dev, init_weights=init_weights
        )

        self.register_buffer(
            "suffix_offsets",
            torch.arange(1 + cfg.chunk_size, dtype=torch.int64, device=dev),
        )
        steps_t = torch.tensor(
            [1.0 - s / float(cfg.num_inference_steps) for s in range(cfg.num_inference_steps)],
            dtype=torch.float32,
            device=dev,
        )
        sin_embs = sinusoidal_time_embedding(
            steps_t,
            cfg.expert_width,
            min_period=cfg.min_period,
            max_period=cfg.max_period,
        )
        self.register_buffer("step_sin_embs", sin_embs)

        gen = torch.Generator().manual_seed(42)
        init_eps = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=gen, dtype=torch.float32)
        self.register_buffer("base_noise", init_eps.to(device=dev))
        self.requires_grad_(False)

    def load_weights(self, loader: SafetensorLoader, device: Union[str, torch.device]) -> None:
        dev = torch.device(device)
        m_prefix = "model." if loader.has("model.action_in_proj.weight") else ""
        loader.load_linear(self.state_proj, f"{m_prefix}state_proj", device=dev, dtype=torch.float32)
        loader.load_linear(self.action_in_proj, f"{m_prefix}action_in_proj", device=dev, dtype=torch.float32)
        loader.load_linear(self.action_time_mlp_in, f"{m_prefix}action_time_mlp_in", device=dev, dtype=torch.float32)
        loader.load_linear(self.action_time_mlp_out, f"{m_prefix}action_time_mlp_out", device=dev, dtype=torch.float32)
        loader.load_linear(self.action_out_proj, f"{m_prefix}action_out_proj", device=dev, dtype=torch.float32)

        e_root = f"{m_prefix}qwenvl_with_expert.qwen_expert.model"
        for idx, layer in enumerate(self.layers):
            layer.load_weights(loader, f"{e_root}.layers.{idx}", dev)
        if self.cfg.final_norm_adanorm:
            assert isinstance(self.final_norm, LingBotAdaRMSNorm)
            self.final_norm.load_weights(loader, f"{e_root}.norm", dev)
        else:
            with torch.no_grad():
                self.final_norm.weight.copy_(loader.tensor(f"{e_root}.norm.weight", device=dev))

    def validate_channel(self, channel: TemporalChannel) -> None:
        if channel.mode != "kv":
            raise ValueError(f"LingBotFastHead requires TemporalChannel(mode='kv'), got '{channel.mode}'")
        if (
            channel.layers != self.cfg.num_layers
            or channel.num_kv_heads != self.cfg.num_kv_heads
            or channel.head_dim != self.cfg.head_dim
        ):
            raise ValueError(
                f"LingBotFastHead expects KV channel (layers={self.cfg.num_layers}, "
                f"num_kv_heads={self.cfg.num_kv_heads}, head_dim={self.cfg.head_dim}), "
                f"got (layers={channel.layers}, num_kv_heads={channel.num_kv_heads}, head_dim={channel.head_dim})"
            )

    def calibrate_fp8(
        self,
        channel: TemporalChannel,
        device: torch.device,
        sample_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        sample_seq_len: Optional[int] = None,
    ) -> None:
        if self.cfg.fast_precision != "fp8":
            return
        from ...channel import _load_ext

        _duort_C = _load_ext()
        B = 4
        eff_seq_len = (
            max(1, min(int(sample_seq_len), channel.max_seq_len))
            if (sample_kv is not None and sample_seq_len is not None and sample_seq_len > 0)
            else channel.max_seq_len
        )
        max_pages = B * math.ceil(channel.max_seq_len / channel.page_size) + 8
        tsc = _duort_C.TemporalStateCache(
            B, 1, max_pages, channel.layers, channel.page_size,
            channel.num_kv_heads, channel.head_dim, channel.max_seq_len,
            True, self.max_q_len, self.max_q_heads, device.index or 0,
        )
        num_p = math.ceil(channel.max_seq_len / channel.page_size)
        pt_rows = []
        for b in range(B):
            if sample_kv is not None:
                src_b = b % sample_kv[0].size(1)
                k = sample_kv[0][:, src_b : src_b + 1].to(device=device, dtype=torch.bfloat16).contiguous()
                v = sample_kv[1][:, src_b : src_b + 1].to(device=device, dtype=torch.bfloat16).contiguous()
            else:
                k = torch.randn(
                    (channel.layers, 1, channel.max_seq_len, channel.num_kv_heads, channel.head_dim),
                    dtype=torch.bfloat16,
                    device=device,
                ) * 0.5
                v = torch.randn_like(k)
            tsc.write_single_stream_kv(b, k, v, 100_000_000, False)
            pt_rows.append(list(range(b * num_p, (b + 1) * num_p)))
        view = SemanticStateView(
            k_pool=tsc.k_pool,
            v_pool=tsc.v_pool,
            page_timestamps=tsc.page_timestamps,
            splitk_partial_out=tsc.splitk_partial_out(0),
            splitk_partial_lse=tsc.splitk_partial_lse(0),
            page_table=torch.tensor(pt_rows, dtype=torch.int32, device=device),
            seq_lens=torch.full((B,), eff_seq_len, dtype=torch.int32, device=device),
            t_now_ns=torch.full((B,), 100_000_000, dtype=torch.int64, device=device),
            relative_time_rope=channel.relative_time_rope,
            max_seq_len=channel.max_seq_len,
            mode="kv",
        )
        dummy_obs = torch.randn((B, self.cfg.max_state_dim), dtype=torch.bfloat16, device=device) * 0.5
        p_len = min(10, self.chunk_size - 1) if self.rtc_conditioning_supported else 0
        dummy_pref = torch.zeros((B, p_len, self.action_dim), dtype=torch.bfloat16, device=device)

        moe_mods = [m for m in self.modules() if isinstance(m, LingBotSparseMoE) and m.use_fp8]
        for m in moe_mods:
            m.begin_calibration()
        try:
            calibrate_fp8_submodules(self, lambda: self.forward(dummy_obs, view, dummy_pref))
        finally:
            for m in moe_mods:
                m.finish_calibration()

    def _step_velocity(
        self,
        state_emb_f32: torch.Tensor,
        x_t_f32: torch.Tensor,
        step_idx: int,
        pos_ids: torch.Tensor,
        state: SemanticStateView,
    ) -> torch.Tensor:
        B = x_t_f32.size(0)
        sin_emb_f32 = self.step_sin_embs[step_idx : step_idx + 1].expand(B, -1)
        act_emb_f32 = self.action_in_proj(x_t_f32)
        t_rep_f32 = sin_emb_f32.unsqueeze(1).expand(-1, act_emb_f32.size(1), -1)
        act_time_f32 = self.action_time_mlp_out(
            F.silu(self.action_time_mlp_in(torch.cat([act_emb_f32, t_rep_f32], dim=-1)))
        )

        h = torch.cat([state_emb_f32, act_time_f32], dim=1).to(torch.bfloat16)
        for idx, layer in enumerate(self.layers):
            h = layer(h, sin_emb_f32, pos_ids, state, idx)
        h_out = self.final_norm(h, sin_emb_f32) if self.cfg.final_norm_adanorm else self.final_norm(h)
        return self.action_out_proj(h_out[:, -self.chunk_size :, :].float())

    def forward_with_noise(
        self,
        robot_state: torch.Tensor,
        state: SemanticStateView,
        noise: torch.Tensor,
        *,
        frozen_prefix: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Runs exact NOISE_AT_ONE Euler integration from ``noise`` ``[B, chunk_size, max_action_dim]``."""
        x_t = noise.float().clone()
        state_emb_f32 = self.state_proj(robot_state.float()).unsqueeze(1)
        prefix_offsets = (state.seq_lens.to(torch.int64) + self.cfg.mrope_delta).clamp_min(0)
        pos_ids = prefix_offsets.unsqueeze(1) + self.suffix_offsets.unsqueeze(0)

        num_steps = self.cfg.num_inference_steps
        dt = -1.0 / float(num_steps)
        P_len = frozen_prefix.size(1) if frozen_prefix is not None else 0
        pref_f32 = frozen_prefix.float() if frozen_prefix is not None else None

        for step in range(num_steps):
            t_cur = 1.0 - step / float(num_steps)
            v_t = self._step_velocity(state_emb_f32, x_t, step, pos_ids, state)
            x_t = x_t + dt * v_t
            if pref_f32 is not None and P_len > 0:
                t_next = max(0.0, t_cur + dt)
                inpaint = (1.0 - t_next) * pref_f32 + t_next * noise[:, :P_len, : self.action_dim].float()
                inpaint = state.splice_prefix(x_t[:, :P_len, : self.action_dim], inpaint)
                x_t = torch.cat(
                    [
                        torch.cat([inpaint, x_t[:, :P_len, self.action_dim :]], dim=-1),
                        x_t[:, P_len:, :],
                    ],
                    dim=1,
                )

        return x_t[:, :, : self.action_dim].to(torch.bfloat16)

    def forward(
        self,
        fast_obs: torch.Tensor,
        state: SemanticStateView,
        frozen_prefix: torch.Tensor,
    ) -> torch.Tensor:
        if fast_obs.ndim != 2 or fast_obs.size(1) != self.cfg.max_state_dim:
            raise ValueError(
                f"LingBotFastHead expects fast_obs state of shape (B, {self.cfg.max_state_dim}), "
                f"got {tuple(fast_obs.shape)}"
            )
        noise = self.base_noise.expand(fast_obs.size(0), -1, -1)
        return self.forward_with_noise(fast_obs, state, noise, frozen_prefix=frozen_prefix)


def build_lingbot(
    config: Dict[str, Any],
    checkpoint_dir: Optional[Path],
    *,
    slow_devices: Sequence[Sequence[int]],
    fast_devices: Sequence[int],
    fast_precision: str = "bf16",
    prompt: Optional[Union[str, Sequence[int], torch.Tensor]] = None,
    **model_kwargs: Any,
) -> DualSystemDeployment:
    validate_fast_precision(fast_precision)
    embodiment_tag = model_kwargs.pop("embodiment_tag", None)
    if embodiment_tag is not None:
        if checkpoint_dir is None:
            raise ValueError("embodiment_tag requires a checkpoint directory")
        proc = LingBotProcessor.from_checkpoint(config, checkpoint_dir, embodiment_tag=str(embodiment_tag))
        if (
            "action_dim" not in model_kwargs
            and proc.out_action_dim is not None
            and not proc.uses_canonical_action_space
        ):
            model_kwargs["action_dim"] = proc.out_action_dim

    if checkpoint_dir is not None:
        pt_meta = discover_lingbot_post_train_files(checkpoint_dir)
        if pt_meta.ensure_complete(checkpoint_dir) and "action_dim" not in model_kwargs:
            model_kwargs["action_dim"] = int(config.get("max_action_dim", LingBotConfig.max_action_dim))
        if (
            pt_meta.cameras is not None
            and "num_cameras" not in model_kwargs
            and "num_cameras" not in config
            and "cameras" not in config
            and not has_lingbot_visual_input_features(config)
        ):
            model_kwargs["num_cameras"] = len(pt_meta.cameras)
        if (
            pt_meta.image_size is not None
            and "image_size" not in model_kwargs
            and "image_size" not in config
            and "img_size" not in config
        ):
            model_kwargs["image_size"] = pt_meta.image_size

    tok_repo = resolve_lingbot_tokenizer_repo(config, **model_kwargs)
    use_chat = bool(model_kwargs.get("use_qwen3_chat_template", config.get("use_qwen3_chat_template", True)))

    if prompt is not None and "prompt_len" not in model_kwargs:
        if isinstance(prompt, str):
            tok = load_hf_tokenizer(tok_repo, checkpoint_dir=checkpoint_dir)
            req_len = len(encode_lingbot_prompt_ids(tok, prompt, use_qwen3_chat_template=use_chat))
        elif isinstance(prompt, torch.Tensor) and prompt.is_floating_point():
            req_len = int(prompt.size(-2))
        else:
            seq = prompt.flatten().tolist() if isinstance(prompt, torch.Tensor) else list(prompt)
            req_len = len(seq)
        base_plen = int(config.get("tokenizer_max_length", config.get("prompt_len", LingBotConfig.prompt_len)))
        model_kwargs["prompt_len"] = max(base_plen, req_len)

    eff_prompt = prompt if prompt is not None else "manipulate the object"
    slow_replicas: List[List[nn.Module]] = []
    fast_shards: List[FastHead] = []

    if checkpoint_dir is not None:
        with SafetensorLoader(checkpoint_dir) as loader:
            m_prefix = "model." if loader.has("model.action_in_proj.weight") else ""
            if "align_params" not in config:
                if "use_depth_align" not in config and "use_depth_align" not in model_kwargs:
                    model_kwargs["use_depth_align"] = loader.has(f"{m_prefix}depth_align_embs")
                eff_depth_align = bool(model_kwargs.get("use_depth_align", config.get("use_depth_align", True)))
                if eff_depth_align:
                    if "use_future_depth" not in config and "use_future_depth" not in model_kwargs:
                        model_kwargs["use_future_depth"] = loader.has(f"{m_prefix}future_depth_align_embs")
                    if "use_future_video" not in config and "use_future_video" not in model_kwargs:
                        model_kwargs["use_future_video"] = loader.has(
                            f"{m_prefix}current_video_align_embs"
                        ) or loader.has(f"{m_prefix}future_video_align_embs")
                    if (
                        "use_current_shared_task_proj" not in config
                        and "use_current_shared_task_proj" not in model_kwargs
                    ):
                        model_kwargs["use_current_shared_task_proj"] = loader.has(
                            f"{m_prefix}current_shared_task_proj.weight"
                        )
                    if (
                        "use_shared_future_task_proj" not in config
                        and "use_shared_future_task_proj" not in model_kwargs
                    ):
                        model_kwargs["use_shared_future_task_proj"] = loader.has(
                            f"{m_prefix}future_shared_task_proj.weight"
                        )
                    if (
                        "share_future_depth_query" not in config
                        and "share_future_depth_query" not in model_kwargs
                    ):
                        eff_fut_depth = bool(
                            model_kwargs.get("use_future_depth", config.get("use_future_depth", True))
                        )
                        eff_shared_fut_proj = bool(
                            model_kwargs.get(
                                "use_shared_future_task_proj",
                                config.get("use_shared_future_task_proj", True),
                            )
                        )
                        has_fut_vid_embs = loader.has(f"{m_prefix}future_video_align_embs")
                        model_kwargs["share_future_depth_query"] = not (
                            has_fut_vid_embs and (not eff_fut_depth or not eff_shared_fut_proj)
                        )

            cfg = LingBotConfig.from_dict(config, fast_precision=fast_precision, **model_kwargs)
            P = len(slow_devices[0])
            L = cfg.num_layers
            if P > L:
                raise ValueError(f"Cannot split {L} LingBot Qwen3-VL layers across {P} pipeline stages")

            embed_cpu: Optional[torch.Tensor] = None
            task_q_cpu: Optional[torch.Tensor] = None
            for pipe_devs in slow_devices:
                stages: List[nn.Module] = []
                for p, dev_id in enumerate(pipe_devs):
                    lo = (p * L) // P
                    hi = ((p + 1) * L) // P
                    stg = LingBotSlowStage(
                        cfg,
                        layer_start=lo,
                        layer_end=hi,
                        is_first_stage=(p == 0),
                        is_last_stage=(p == P - 1),
                        device=f"cuda:{int(dev_id)}",
                    )
                    embed_cpu, task_q_cpu = stg.load_weights(
                        loader,
                        f"cuda:{int(dev_id)}",
                        embed_weight_cpu=embed_cpu,
                        task_query_cpu=task_q_cpu,
                    )
                    if p == 0:
                        stg.set_prompt(eff_prompt)
                    stg.eval()
                    stages.append(stg)
                slow_replicas.append(stages)

            ch_cal = slow_replicas[0][0].channel  # type: ignore[attr-defined]
            cal_seq_len = slow_replicas[0][0].get_stream_prompt_meta(0)[0]  # type: ignore[attr-defined]
            sample_kv = (
                capture_slow_calibration_sample(
                    slow_replicas[0], ch_cal, (cfg.num_cameras, 3, cfg.image_size, cfg.image_size)
                )[0]
                if fast_precision == "fp8"
                else None
            )
            for dev_id in fast_devices:
                f_dev = torch.device(f"cuda:{int(dev_id)}")
                head = LingBotFastHead(cfg, device=f_dev, init_weights=False)
                head.load_weights(loader, f_dev)
                head.eval()
                head.calibrate_fp8(ch_cal, f_dev, sample_kv=sample_kv, sample_seq_len=cal_seq_len)
                fast_shards.append(head)

            loader.verify_all_consumed(
                ignore_keys=_OPTIONAL_LM_HEAD_KEYS,
                ignore_prefixes=_AUX_ALIGN_PROJECTOR_PREFIXES,
            )
    else:
        cfg = LingBotConfig.from_dict(config, fast_precision=fast_precision, **model_kwargs)
        P = len(slow_devices[0])
        L = cfg.num_layers
        if P > L:
            raise ValueError(f"Cannot split {L} LingBot Qwen3-VL layers across {P} pipeline stages")

        for pipe_devs in slow_devices:
            stages = []
            for p, dev_id in enumerate(pipe_devs):
                lo = (p * L) // P
                hi = ((p + 1) * L) // P
                stg = LingBotSlowStage(
                    cfg,
                    layer_start=lo,
                    layer_end=hi,
                    is_first_stage=(p == 0),
                    is_last_stage=(p == P - 1),
                    device=f"cuda:{int(dev_id)}",
                )
                if p == 0 and prompt is not None:
                    stg.set_prompt(prompt)
                stg.eval()
                stages.append(stg)
            slow_replicas.append(stages)

        ch_cal = slow_replicas[0][0].channel  # type: ignore[attr-defined]
        cal_seq_len = slow_replicas[0][0].get_stream_prompt_meta(0)[0]  # type: ignore[attr-defined]
        sample_kv = (
            capture_slow_calibration_sample(
                slow_replicas[0], ch_cal, (cfg.num_cameras, 3, cfg.image_size, cfg.image_size)
            )[0]
            if fast_precision == "fp8"
            else None
        )
        for dev_id in fast_devices:
            f_dev = torch.device(f"cuda:{int(dev_id)}")
            head = LingBotFastHead(cfg, device=f_dev)
            head.eval()
            head.calibrate_fp8(ch_cal, f_dev, sample_kv=sample_kv, sample_seq_len=cal_seq_len)
            fast_shards.append(head)

    ch = slow_replicas[0][0].channel  # type: ignore[attr-defined]
    return DualSystemDeployment(
        channel=ch,
        slow_replicas=slow_replicas,
        fast_shards=fast_shards,
        action_dim=cfg.action_dim,
        chunk_size=cfg.chunk_size,
        slow_obs_shape=(cfg.num_cameras, 3, cfg.image_size, cfg.image_size),
        fast_obs_shape=(cfg.max_state_dim,),
        fast_obs_is_noise=bool(fast_shards[0].fast_obs_is_noise),
        rtc_conditioning_supported=bool(fast_shards[0].rtc_conditioning_supported),
        step_dt_ms=fast_shards[0].resolve_step_dt_ms(),
        max_q_len=max(64, 1 + cfg.chunk_size),
        max_q_heads=cfg.action_heads,
    )
