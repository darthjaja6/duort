from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...channel import SemanticStateView, SlowCaptureContext, TemporalChannel, mark_sliceable
from ..base import DualSystemDeployment, FlowFastHead, SlowBackbone, build_dual_system, validate_fast_precision
from ..hub import WeightBinder, load_hf_tokenizer
from ..layers import (
    FP8Linear,
    Qwen3VLVisionTower,
    RMSNorm,
    SigLIPVisionTower,
    apply_rope_cos_sin,
    calibrate_fp8_submodules,
)
from .config import (
    GR00TConfig,
    _QWEN3_TOKENIZER_REPO,
    _QWEN3_VL_TOKENIZER_REPO,
    _QWEN_IM_END_ID,
    _QWEN_IM_START_ID,
    _QWEN_NEWLINE_ID,
    _QWEN_PAD_ID,
    _QWEN_USER_ID,
    _QWEN_VISION_END_ID,
    _QWEN_VISION_START_ID,
    _cfg_val,
    _resolve_gr00t_embodiment_info,
    is_gr00t_n17_config,
)


def _build_slow_rope_cos_sin(cfg: GR00TConfig, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (
        cfg.llm_rope_theta ** (torch.arange(0, cfg.llm_head_dim, 2, dtype=torch.float32, device=device) / float(cfg.llm_head_dim))
    )
    if cfg.backbone_type == "qwen3_vl":
        llm_side = (cfg.image_size // cfg.patch_size) // cfg.spatial_merge_size
        pos_blocks: List[torch.Tensor] = [
            torch.arange(3, dtype=torch.float32, device=device).view(1, -1).expand(3, -1)
        ]
        cur = 3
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
        pos_blocks.append(
            (torch.arange(cfg.prompt_len, dtype=torch.float32, device=device) + float(cur)).view(1, -1).expand(3, -1)
        )
        pos_3d = torch.cat(pos_blocks, dim=1)
        freqs = pos_3d.unsqueeze(-1) * inv_freq.view(1, 1, -1)
        merged = freqs[0].clone()
        for axis, offset in ((1, 1), (2, 2)):
            upper = min(cfg.mrope_section[axis] * 3, freqs.size(-1))
            merged[:, offset:upper:3] = freqs[axis, :, offset:upper:3]
        angles = torch.cat([merged, merged], dim=-1).unsqueeze(0)
    else:
        pos_1d = torch.arange(cfg.prefix_seq_len, dtype=torch.float32, device=device)
        freqs = pos_1d.unsqueeze(-1) * inv_freq.unsqueeze(0)
        angles = torch.cat([freqs, freqs], dim=-1).unsqueeze(0)
    return torch.cos(angles), torch.sin(angles)


class _Qwen3SlowAttn(nn.Module):
    def __init__(self, cfg: GR00TConfig, device: torch.device) -> None:
        super().__init__()
        self.num_heads = cfg.llm_heads
        self.num_kv_heads = cfg.llm_kv_heads
        self.head_dim = cfg.llm_head_dim
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        self.input_layernorm = RMSNorm(cfg.llm_width, eps=1e-6, device=device)
        self.q_proj = nn.Linear(cfg.llm_width, q_dim, bias=False, device=device, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(cfg.llm_width, kv_dim, bias=False, device=device, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(cfg.llm_width, kv_dim, bias=False, device=device, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(q_dim, cfg.llm_width, bias=False, device=device, dtype=torch.bfloat16)
        self.q_norm = RMSNorm(self.head_dim, eps=1e-6, device=device)
        self.k_norm = RMSNorm(self.head_dim, eps=1e-6, device=device)
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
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
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k_exp, v_exp, is_causal=True).transpose(1, 2)
        return x + self.o_proj(attn.reshape(B, S, self.num_heads * self.head_dim))


class _Qwen3SlowMLP(nn.Module):
    def __init__(self, cfg: GR00TConfig, device: torch.device) -> None:
        super().__init__()
        self.post_attention_layernorm = RMSNorm(cfg.llm_width, eps=1e-6, device=device)
        self.gate_proj = mark_sliceable(
            nn.Linear(cfg.llm_width, cfg.llm_mlp_dim, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.up_proj = mark_sliceable(
            nn.Linear(cfg.llm_width, cfg.llm_mlp_dim, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.down_proj = mark_sliceable(
            nn.Linear(cfg.llm_mlp_dim, cfg.llm_width, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.post_attention_layernorm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, cfg: GR00TConfig, device: torch.device) -> None:
        super().__init__()
        self.attn = mark_sliceable(_Qwen3SlowAttn(cfg, device))
        self.mlp = mark_sliceable(_Qwen3SlowMLP(cfg, device))
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("input_layernorm", self.attn.input_layernorm)
        binder.sub("self_attn.q_norm", self.attn.q_norm)
        binder.sub("self_attn.k_norm", self.attn.k_norm)
        binder.sub("self_attn.q_proj", self.attn.q_proj)
        binder.sub("self_attn.k_proj", self.attn.k_proj)
        binder.sub("self_attn.v_proj", self.attn.v_proj)
        binder.sub("self_attn.o_proj", self.attn.o_proj)
        binder.sub("post_attention_layernorm", self.mlp.post_attention_layernorm)
        binder.sub("mlp.gate_proj", self.mlp.gate_proj)
        binder.sub("mlp.up_proj", self.mlp.up_proj)
        binder.sub("mlp.down_proj", self.mlp.down_proj)

    def forward(self, x: torch.Tensor, rope_cos: torch.Tensor, rope_sin: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.attn(x, rope_cos, rope_sin))


class VLSelfAttnBlock(nn.Module):
    """4-layer VL refinement Transformer at the top of GR00T's Slow encoder."""

    def __init__(self, cfg: GR00TConfig, device: torch.device) -> None:
        super().__init__()
        self.heads = cfg.vl_sa_heads
        self.head_dim = cfg.vl_sa_head_dim
        dim = self.heads * self.head_dim
        self.norm1 = nn.LayerNorm(dim, eps=1e-5, device=device, dtype=torch.bfloat16)
        self.to_q = nn.Linear(dim, dim, bias=True, device=device, dtype=torch.bfloat16)
        self.to_k = nn.Linear(dim, dim, bias=True, device=device, dtype=torch.bfloat16)
        self.to_v = nn.Linear(dim, dim, bias=True, device=device, dtype=torch.bfloat16)
        self.to_out = mark_sliceable(nn.Linear(dim, dim, bias=True, device=device, dtype=torch.bfloat16))
        self.norm3 = nn.LayerNorm(dim, eps=1e-5, device=device, dtype=torch.bfloat16)
        self.ff_in = mark_sliceable(
            nn.Linear(dim, cfg.vl_sa_mlp_dim, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.ff_out = mark_sliceable(
            nn.Linear(cfg.vl_sa_mlp_dim, dim, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("norm1", self.norm1)
        binder.sub("norm3", self.norm3)
        binder.sub("attn1.to_q", self.to_q)
        binder.sub("attn1.to_k", self.to_k)
        binder.sub("attn1.to_v", self.to_v)
        binder.sub("attn1.to_out.0", self.to_out)
        binder.sub("ff.net.0.proj", self.ff_in)
        binder.sub("ff.net.2", self.ff_out)

    def forward(
        self,
        x: torch.Tensor,
        pos_ids: torch.Tensor,
        seq_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        q = self.to_q(h).view(B, S, self.heads, self.head_dim).transpose(1, 2)
        k = self.to_k(h).view(B, S, self.heads, self.head_dim).transpose(1, 2)
        v = self.to_v(h).view(B, S, self.heads, self.head_dim).transpose(1, 2)
        attn_mask = (
            pos_ids.view(1, 1, 1, S) < seq_lens.to(torch.int64).clamp(1, S).view(B, 1, 1, 1)
            if seq_lens is not None
            else None
        )
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask).transpose(1, 2).reshape(B, S, D)
        x = x + self.to_out(attn)
        h2 = F.gelu(self.ff_in(self.norm3(x)), approximate="tanh")
        return x + self.ff_out(h2)


class GR00TSlowStage(SlowBackbone):
    """Pipeline-capable System-2 Slow encoder for GR00T-N1.5 (Eagle2) and GR00T-N1.7 (Cosmos-Reason2 / Qwen3-VL)."""

    def __init__(
        self,
        cfg: GR00TConfig,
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
        self.layer_end = cfg.llm_layers if layer_end is None else layer_end
        self.is_first_stage = is_first_stage
        self.is_last_stage = is_last_stage

        if cfg.backbone_type == "qwen3_vl" and is_first_stage and self.layer_end < len(cfg.deepstack_visual_indexes):
            raise ValueError(
                f"Stage 0 of GR00T Qwen3-VL must cover at least {len(cfg.deepstack_visual_indexes)} LLM layers "
                f"for DeepStack visual fusion (got layer_end={self.layer_end})"
            )

        self.channel = TemporalChannel(
            hidden_dim=cfg.llm_width,
            seq_len=cfg.prefix_seq_len,
            mode="hidden",
        )
        self.obs_shape = (cfg.num_cameras, 3, cfg.image_size, cfg.image_size)

        if is_first_stage:
            if cfg.backbone_type == "qwen3_vl":
                self.vision_tower: Optional[nn.Module] = Qwen3VLVisionTower(
                    hidden_size=cfg.vision_width,
                    out_hidden_size=cfg.llm_width,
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
                self.mlp1: Optional[nn.Linear] = None
                self.register_buffer(
                    "user_hdr_emb",
                    torch.zeros((1, 3, cfg.llm_width), dtype=torch.bfloat16, device=dev),
                )
                self.register_buffer(
                    "vstart_emb",
                    torch.zeros((1, 1, cfg.llm_width), dtype=torch.bfloat16, device=dev),
                )
                self.register_buffer(
                    "vend_emb",
                    torch.zeros((1, 1, cfg.llm_width), dtype=torch.bfloat16, device=dev),
                )
                self.register_buffer(
                    "img_token_idx",
                    torch.tensor(cfg.image_token_indices(), dtype=torch.long, device=dev),
                )
            else:
                self.vision_tower = SigLIPVisionTower(
                    hidden_size=cfg.vision_width,
                    intermediate_size=cfg.vision_mlp_dim,
                    num_layers=cfg.vision_layers,
                    num_heads=cfg.vision_heads,
                    image_size=cfg.image_size,
                    patch_size=cfg.patch_size,
                    device=dev,
                )
                self.mlp1 = mark_sliceable(
                    nn.Linear(cfg.vision_width, cfg.llm_width, bias=True, device=dev, dtype=torch.bfloat16)
                )
            self._init_prompt_ring(cfg.prompt_len, cfg.llm_width, cfg.prefix_seq_len, dev)
        else:
            self.vision_tower = None
            self.mlp1 = None

        rope_cos, rope_sin = _build_slow_rope_cos_sin(cfg, dev)
        self.register_buffer("rope_cos", rope_cos)
        self.register_buffer("rope_sin", rope_sin)
        self.register_buffer("pos_ids", torch.arange(cfg.prefix_seq_len, dtype=torch.int64, device=dev))
        self.llm_layers = nn.ModuleList(
            [Qwen3DecoderLayer(cfg, dev) for _ in range(self.layer_start, self.layer_end)]
        )

        if is_last_stage:
            # Upstream Qwen3Backbone (GR00T-N1.7) returns pre-norm hidden_states[-1] directly into vlln,
            # whereas EagleBackbone (GR00T-N1.5) returns post-norm hidden_states[select_layer].
            self.llm_norm: Optional[RMSNorm] = (
                None
                if cfg.backbone_type == "qwen3_vl"
                else RMSNorm(cfg.llm_width, eps=1e-6, device=dev)
            )
            self.vlln: Optional[nn.LayerNorm] = (
                nn.LayerNorm(cfg.llm_width, eps=1e-5, device=dev, dtype=torch.bfloat16)
                if cfg.use_vlln
                else None
            )
            self.vl_blocks: Optional[nn.ModuleList] = nn.ModuleList(
                [mark_sliceable(VLSelfAttnBlock(cfg, dev)) for _ in range(cfg.vl_sa_layers)]
            )
        else:
            self.llm_norm = None
            self.vlln = None
            self.vl_blocks = None

        self._embed_weight_cpu: Optional[torch.Tensor] = None
        self._checkpoint_dir: Optional[Path] = None
        self._tokenizer: Any = None
        self.requires_grad_(False)

    @torch.no_grad()
    def _update_qwen_boundary_embs(self) -> None:
        if not self.is_first_stage or self._embed_weight_cpu is None or self.cfg.backbone_type != "qwen3_vl":
            return
        dev = self.user_hdr_emb.device
        hdr_ids = torch.tensor([_QWEN_IM_START_ID, _QWEN_USER_ID, _QWEN_NEWLINE_ID], dtype=torch.long)
        self.user_hdr_emb.copy_(F.embedding(hdr_ids, self._embed_weight_cpu).unsqueeze(0).to(device=dev))
        self.vstart_emb.copy_(self._embed_weight_cpu[_QWEN_VISION_START_ID].view(1, 1, -1).to(device=dev))
        self.vend_emb.copy_(self._embed_weight_cpu[_QWEN_VISION_END_ID].view(1, 1, -1).to(device=dev))

    def bind_weights(self, binder: WeightBinder) -> None:
        is_qwen3_vl = self.cfg.backbone_type == "qwen3_vl"
        llm_root = (
            "backbone.model.model.language_model"
            if is_qwen3_vl
            else "backbone.eagle_model.language_model.model"
        )
        if self.is_first_stage:
            assert self.vision_tower is not None
            emb_slot = binder.cpu_tensor(
                f"{llm_root}.embed_tokens.weight",
                lambda w: setattr(self, "_embed_weight_cpu", w),
                dtype=torch.bfloat16,
                expected_dim1=self.cfg.llm_width,
            )
            if is_qwen3_vl:
                binder.post_load(self._update_qwen_boundary_embs, slots=(emb_slot,))
                binder.sub("backbone.model.model.visual", self.vision_tower)
            else:
                assert self.mlp1 is not None
                binder.sub("backbone.eagle_model.vision_model.vision_model", self.vision_tower)
                binder.sub("backbone.eagle_model.mlp1.0", self.mlp1)

        for local_i, layer in enumerate(self.llm_layers):
            binder.sub(f"{llm_root}.layers.{self.layer_start + local_i}", layer)

        if self.is_last_stage:
            assert self.vl_blocks is not None
            if self.llm_norm is not None:
                binder.sub(f"{llm_root}.norm", self.llm_norm)
            if self.vlln is not None:
                binder.sub("action_head.vlln", self.vlln)
            for idx, blk in enumerate(self.vl_blocks):
                binder.sub(f"action_head.vl_self_attention.transformer_blocks.{idx}", blk)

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
        if isinstance(prompt, torch.Tensor) and prompt.is_floating_point():
            emb_in = prompt.squeeze(0) if prompt.ndim == 3 and prompt.size(0) == 1 else prompt
            if emb_in.ndim != 2 or emb_in.size(1) != self.cfg.llm_width:
                raise ValueError(
                    f"Floating-point prompt embedding must have shape [L, {self.cfg.llm_width}], "
                    f"got {tuple(prompt.shape)}"
                )
            emb = emb_in.to(dtype=torch.bfloat16)
            valid_prompt_len = max(1, min(int(emb.size(0)), self.cfg.prompt_len))
            if emb.size(0) >= self.cfg.prompt_len:
                emb = emb[: self.cfg.prompt_len]
            else:
                emb = F.pad(emb, (0, 0, 0, self.cfg.prompt_len - emb.size(0)), value=0.0)
            self._write_prompt_slot(emb, vis_pref + valid_prompt_len, stream_id, busy_rows)
            return

        if self._embed_weight_cpu is None:
            raise RuntimeError(
                "GR00TSlowBackbone cannot embed text or token IDs without loaded vocabulary weights; "
                "load a checkpoint or pass 2D floating-point prompt embeddings [L, llm_width]"
            )

        if isinstance(prompt, str):
            text = re.sub(r"[^\w\s]", "", prompt.lower()) if self.cfg.formalize_language else prompt
            tok = self._get_tokenizer()
            ids = tok.encode(text, add_special_tokens=False).ids
        elif isinstance(prompt, torch.Tensor):
            ids = [int(v) for v in prompt.flatten().tolist()]
        else:
            ids = [int(v) for v in prompt]

        if self.cfg.backbone_type == "qwen3_vl" and _QWEN_IM_END_ID not in ids:
            max_body = max(0, self.cfg.prompt_len - 2)
            ids = ids[:max_body] + [_QWEN_IM_END_ID, _QWEN_NEWLINE_ID]

        valid_prompt_len = max(1, min(len(ids), self.cfg.prompt_len))
        if len(ids) >= self.cfg.prompt_len:
            ids = ids[: self.cfg.prompt_len]
        else:
            ids = ids + [_QWEN_PAD_ID] * (self.cfg.prompt_len - len(ids))

        idx_t = torch.tensor(ids, dtype=torch.long)
        emb_cpu = F.embedding(idx_t, self._embed_weight_cpu)
        self._write_prompt_slot(emb_cpu, vis_pref + valid_prompt_len, stream_id, busy_rows)

    def encode_vl_hidden(
        self,
        obs_or_hidden: torch.Tensor,
        prompt_slot_ids: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        deepstack_outs: Optional[List[torch.Tensor]] = None
        if self.is_first_stage:
            assert self.vision_tower is not None
            B = obs_or_hidden.size(0)
            if prompt_slot_ids is None:
                prompt_slot_ids = self._resolve_prompt_slot_ids(B, obs_or_hidden.device)
            if seq_lens is None:
                seq_lens = self.stream_seq_lens_gpu.index_select(0, prompt_slot_ids.to(torch.int64))
            lang = self.lang_embeds.index_select(0, prompt_slot_ids.to(torch.int64))

            if self.cfg.backbone_type == "qwen3_vl":
                assert isinstance(self.vision_tower, Qwen3VLVisionTower)
                vis_merged, deepstack_outs = self.vision_tower(obs_or_hidden)
                segs: List[torch.Tensor] = [self.user_hdr_emb.expand(B, -1, -1)]
                vstart = self.vstart_emb.expand(B, -1, -1)
                vend = self.vend_emb.expand(B, -1, -1)
                for cam_i in range(self.cfg.num_cameras):
                    segs.extend((vstart, vis_merged[:, cam_i], vend))
                segs.append(lang)
                x = torch.cat(segs, dim=1)
            else:
                assert self.mlp1 is not None
                vis = self.vision_tower(obs_or_hidden)
                img_embs = self.mlp1(vis.reshape(B, -1, self.cfg.vision_width))
                x = torch.cat([img_embs, lang], dim=1)
        else:
            x = obs_or_hidden

        for local_i, layer in enumerate(self.llm_layers):
            x = layer(x, self.rope_cos, self.rope_sin)
            g_idx = self.layer_start + local_i
            if deepstack_outs is not None and g_idx < len(deepstack_outs):
                x = x.index_add(1, self.img_token_idx, deepstack_outs[g_idx].to(x.dtype))

        if self.is_last_stage:
            assert self.vl_blocks is not None
            if self.llm_norm is not None:
                x = self.llm_norm(x)
            if self.vlln is not None:
                x = self.vlln(x)
            for blk in self.vl_blocks:
                x = blk(x, self.pos_ids, seq_lens)
        return x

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
        x = self.encode_vl_hidden(obs_or_hidden, prompt_slot_ids=slot_ids, seq_lens=seq_lens)
        if self.is_last_stage:
            ctx.write_hidden_state(x)
        return x

    def split_pipeline(self, stage_devices: Sequence[int]) -> List[nn.Module]:
        P = len(stage_devices)
        if P == 1:
            dev0 = torch.device(f"cuda:{int(stage_devices[0])}")
            for param in self.parameters():
                if param.is_floating_point() and param.dtype != torch.bfloat16:
                    param.data = param.data.to(dtype=torch.bfloat16)
            return [self.to(device=dev0)]
        if not (self.is_first_stage and self.is_last_stage):
            raise RuntimeError("split_pipeline requires a full unsplit GR00TSlowBackbone")
        L = len(self.llm_layers)
        if P > L:
            raise ValueError(f"Cannot split {L} Qwen3 layers across {P} pipeline stages")

        stages: List[nn.Module] = []
        for p in range(P):
            lo = (p * L) // P
            hi = ((p + 1) * L) // P
            dev = torch.device(f"cuda:{int(stage_devices[p])}")
            stg = GR00TSlowStage(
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
                    if self.mlp1 is not None and stg.mlp1 is not None:
                        stg.mlp1.load_state_dict(self.mlp1.state_dict())
                    if self.cfg.backbone_type == "qwen3_vl":
                        stg.user_hdr_emb.copy_(self.user_hdr_emb.to(device=dev))
                        stg.vstart_emb.copy_(self.vstart_emb.to(device=dev))
                        stg.vend_emb.copy_(self.vend_emb.to(device=dev))
                    stg._embed_weight_cpu = self._embed_weight_cpu
                    stg._checkpoint_dir = self._checkpoint_dir
                    stg._tokenizer = self._tokenizer
                for idx_local in range(hi - lo):
                    stg.llm_layers[idx_local].load_state_dict(self.llm_layers[lo + idx_local].state_dict())
                if p == P - 1:
                    assert stg.vl_blocks is not None and self.vl_blocks is not None
                    if self.llm_norm is not None and stg.llm_norm is not None:
                        stg.llm_norm.load_state_dict(self.llm_norm.state_dict())
                    if self.vlln is not None and stg.vlln is not None:
                        stg.vlln.load_state_dict(self.vlln.state_dict())
                    stg.vl_blocks.load_state_dict(self.vl_blocks.state_dict())
            stages.append(stg)
        return stages


GR00TSlowBackbone = GR00TSlowStage


class CategoryLinear(nn.Module):
    def __init__(self, num_cats: int, in_dim: int, out_dim: int, device: torch.device) -> None:
        super().__init__()
        self.W = nn.Parameter(
            torch.randn((num_cats, in_dim, out_dim), dtype=torch.bfloat16, device=device) * 0.02,
            requires_grad=False,
        )
        self.b = nn.Parameter(
            torch.zeros((num_cats, out_dim), dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )

    def forward(self, x: torch.Tensor, cat_id: int) -> torch.Tensor:
        return torch.matmul(x, self.W[cat_id]) + self.b[cat_id]


class GR00TDiTBlock(nn.Module):
    def __init__(
        self,
        cfg: GR00TConfig,
        *,
        is_cross_attn: bool,
        use_fp8: bool,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.heads = cfg.dit_heads
        self.head_dim = cfg.dit_head_dim
        self.dim = cfg.dit_dim
        self.is_cross_attn = is_cross_attn
        kv_in_dim = cfg.llm_width if is_cross_attn else self.dim

        self.ada_linear = nn.Linear(self.dim, self.dim * 2, bias=True, device=device, dtype=torch.bfloat16)
        self.norm1 = nn.LayerNorm(self.dim, elementwise_affine=False, eps=1e-5)
        self.to_q = FP8Linear(self.dim, self.dim, bias=True, use_fp8=use_fp8, device=device)
        self.to_k = FP8Linear(kv_in_dim, self.dim, bias=True, use_fp8=use_fp8, device=device)
        self.to_v = FP8Linear(kv_in_dim, self.dim, bias=True, use_fp8=use_fp8, device=device)
        self.to_out = FP8Linear(self.dim, self.dim, bias=True, use_fp8=use_fp8, device=device)

        self.norm3 = nn.LayerNorm(self.dim, elementwise_affine=False, eps=1e-5)
        self.ff_in = FP8Linear(self.dim, self.dim * 4, bias=True, use_fp8=use_fp8, device=device)
        self.ff_out = FP8Linear(self.dim * 4, self.dim, bias=True, use_fp8=use_fp8, device=device)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("norm1.linear", self.ada_linear)
        binder.sub("attn1.to_q", self.to_q)
        binder.sub("attn1.to_k", self.to_k)
        binder.sub("attn1.to_v", self.to_v)
        binder.sub("attn1.to_out.0", self.to_out)
        binder.sub("ff.net.0.proj", self.ff_in)
        binder.sub("ff.net.2", self.ff_out)

    def project_cross_kv(self, vl_embs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S, _ = vl_embs.shape
        k = self.to_k(vl_embs).view(B, S, self.heads, self.head_dim).transpose(1, 2)
        v = self.to_v(vl_embs).view(B, S, self.heads, self.head_dim).transpose(1, 2)
        return k, v

    def project_modulation(self, temb_silu: torch.Tensor) -> torch.Tensor:
        return self.ada_linear(temb_silu)

    def forward(
        self,
        x: torch.Tensor,
        ada_mod: torch.Tensor,
        cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        cross_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        scale, shift = ada_mod.chunk(2, dim=-1)
        h = (self.norm1(x.float()) * (1.0 + scale.float().unsqueeze(1)) + shift.float().unsqueeze(1)).to(
            torch.bfloat16
        )
        q = self.to_q(h).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        if self.is_cross_attn:
            assert cross_kv is not None
            k, v = cross_kv
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=cross_mask).transpose(1, 2).reshape(B, T, D)
        else:
            k = self.to_k(h).view(B, T, self.heads, self.head_dim).transpose(1, 2)
            v = self.to_v(h).view(B, T, self.heads, self.head_dim).transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D)
        x = x + self.to_out(attn)
        h2 = self.norm3(x.float()).to(torch.bfloat16)
        x = x + self.ff_out(F.gelu(self.ff_in(h2), approximate="tanh"))
        return x


class GR00TFastHead(FlowFastHead):
    """System-1 Cross-Attention DiT / AlternateVL-DiT Action Head for NVIDIA GR00T-N1.5 & N1.7."""

    flow_step_dtype: torch.dtype = torch.bfloat16

    def __init__(
        self,
        cfg: GR00TConfig,
        *,
        device: Union[str, torch.device] = "cuda:0",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.cfg = cfg
        self.action_dim = cfg.action_dim
        self.chunk_size = cfg.chunk_size
        self.dit_chunk_size = max(cfg.chunk_size, int(cfg.dit_action_horizon or cfg.chunk_size))
        self.obs_shape = (cfg.state_dim,)
        n_fut = cfg.num_future_tokens if cfg.use_future_tokens else 0
        self.max_q_len = max(64, 1 + n_fut + self.dit_chunk_size)
        self.max_q_heads = cfg.dit_heads
        self.embodiment_id = cfg.embodiment_id
        self.rtc_conditioning_supported = bool(cfg.rtc_conditioning_supported)
        self.num_flow_steps = cfg.num_inference_steps
        self.flow_noise_at_one = False

        validate_fast_precision(cfg.fast_precision)
        use_fp8 = cfg.fast_precision == "fp8"
        dim = cfg.dit_dim  # 1536
        hid = cfg.dit_output_dim  # 1024

        self.state_fc1 = CategoryLinear(cfg.num_embodiments, cfg.state_dim, hid, dev)
        self.state_fc2 = CategoryLinear(cfg.num_embodiments, hid, dim, dev)

        self.act_W1 = CategoryLinear(cfg.num_embodiments, cfg.action_dim, dim, dev)
        self.act_W2 = CategoryLinear(cfg.num_embodiments, dim * 2, dim, dev)
        self.act_W3 = CategoryLinear(cfg.num_embodiments, dim, dim, dev)

        self.dec_fc1 = CategoryLinear(cfg.num_embodiments, hid, hid, dev)
        self.dec_fc2 = CategoryLinear(cfg.num_embodiments, hid, cfg.action_dim, dev)

        self.future_tokens: Optional[nn.Embedding] = (
            nn.Embedding(cfg.num_future_tokens, dim, device=dev, dtype=torch.bfloat16)
            if cfg.use_future_tokens and cfg.num_future_tokens > 0
            else None
        )
        self.position_embedding: Optional[nn.Embedding] = (
            nn.Embedding(cfg.max_pos_embeds, dim, device=dev, dtype=torch.bfloat16)
            if cfg.add_pos_embed
            else None
        )

        self.time_fc1 = nn.Linear(256, dim, bias=True, device=dev, dtype=torch.bfloat16)
        self.time_fc2 = nn.Linear(dim, dim, bias=True, device=dev, dtype=torch.bfloat16)

        self.blocks = nn.ModuleList(
            [
                GR00TDiTBlock(cfg, is_cross_attn=(idx % 2 == 0), use_fp8=use_fp8, device=dev)
                for idx in range(cfg.dit_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(dim, dim * 2, bias=True, device=dev, dtype=torch.bfloat16)
        self.proj_out_2 = nn.Linear(dim, hid, bias=True, device=dev, dtype=torch.bfloat16)

        act_half = dim // 2
        act_exp = -torch.arange(act_half, dtype=torch.float32, device=dev) * (math.log(10000.0) / act_half)
        self.register_buffer("act_pos_freqs", torch.exp(act_exp))

        t_exp = -math.log(10000.0) * torch.arange(128, dtype=torch.float32, device=dev) / 127.0
        self.register_buffer("dit_time_freqs", torch.exp(t_exp))
        self.register_buffer("action_pos_ids", torch.arange(self.dit_chunk_size, dtype=torch.long, device=dev))

        img_idx = cfg.image_token_indices()
        is_img = torch.zeros(cfg.prefix_seq_len, dtype=torch.bool, device=dev)
        if img_idx:
            is_img[torch.tensor(img_idx, dtype=torch.long, device=dev)] = True
        self.register_buffer("img_token_idx", torch.tensor(img_idx, dtype=torch.long, device=dev))
        self.register_buffer("non_img_mask_1d", ~is_img)

        gen = torch.Generator().manual_seed(202615)
        init_eps = torch.randn((1, self.dit_chunk_size, cfg.action_dim), generator=gen, dtype=torch.bfloat16)
        self.register_buffer("base_noise", init_eps.to(device=dev))
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("action_head.state_encoder.layer1", self.state_fc1)
        binder.sub("action_head.state_encoder.layer2", self.state_fc2)
        binder.sub("action_head.action_encoder.W1", self.act_W1)
        binder.sub("action_head.action_encoder.W2", self.act_W2)
        binder.sub("action_head.action_encoder.W3", self.act_W3)
        binder.sub("action_head.action_decoder.layer1", self.dec_fc1)
        binder.sub("action_head.action_decoder.layer2", self.dec_fc2)
        if self.future_tokens is not None:
            binder.sub("action_head.future_tokens", self.future_tokens)
        if self.position_embedding is not None:
            binder.sub("action_head.position_embedding", self.position_embedding)
        binder.sub("action_head.model.timestep_encoder.timestep_embedder.linear_1", self.time_fc1)
        binder.sub("action_head.model.timestep_encoder.timestep_embedder.linear_2", self.time_fc2)
        for idx, blk in enumerate(self.blocks):
            binder.sub(f"action_head.model.transformer_blocks.{idx}", blk)
        binder.sub("action_head.model.proj_out_1", self.proj_out_1)
        binder.sub("action_head.model.proj_out_2", self.proj_out_2)

    def validate_channel(self, channel: TemporalChannel) -> None:
        if channel.mode != "hidden":
            raise ValueError(f"GR00TFastHead requires TemporalChannel(mode='hidden'), got '{channel.mode}'")
        if channel.feature_dim != self.cfg.llm_width:
            raise ValueError(
                f"GR00TFastHead expects hidden_dim={self.cfg.llm_width}, got {channel.feature_dim}"
            )
        if self.cfg.use_alternate_vl_dit and channel.max_seq_len != self.cfg.prefix_seq_len:
            raise ValueError(
                f"AlternateVL-DiT GR00TFastHead expects channel seq_len={self.cfg.prefix_seq_len}, "
                f"got {channel.max_seq_len}"
            )

    def calibrate_fp8(
        self,
        channel: TemporalChannel,
        device: torch.device,
        sample_hidden: Optional[torch.Tensor] = None,
        sample_seq_len: Optional[int] = None,
    ) -> None:
        if self.cfg.fast_precision != "fp8":
            return
        B = 4
        eff_seq = (
            max(1, min(int(sample_seq_len), channel.max_seq_len))
            if sample_seq_len is not None
            else channel.max_seq_len
        )
        seq_t = torch.full((B,), eff_seq, dtype=torch.int32, device=device)
        dummy_noise = self.base_noise.expand(B, -1, -1)
        p_len = min(8, max(0, self.chunk_size - 1)) if self.rtc_conditioning_supported else 0

        def _cal_pass() -> None:
            dummy_obs = torch.randn((B, self.cfg.state_dim), dtype=torch.bfloat16, device=device) * 0.2
            if sample_hidden is not None:
                reps = (B + sample_hidden.size(0) - 1) // sample_hidden.size(0)
                dummy_vl = sample_hidden.repeat(reps, 1, 1)[:B].to(device=device, dtype=torch.bfloat16).contiguous()
            else:
                dummy_vl = (
                    torch.randn((B, channel.max_seq_len, channel.feature_dim), dtype=torch.bfloat16, device=device) * 0.5
                )
            S = dummy_vl.size(1)
            if eff_seq < S:
                valid = torch.arange(S, device=device).view(1, S, 1) < seq_t.view(B, 1, 1)
                dummy_vl = torch.where(valid, dummy_vl, torch.zeros_like(dummy_vl))
            st_tok, fut_tok, c_kvs, c_masks, step_taus, blk_mods, fin_mods = self._prepare_dit_context(
                dummy_obs, dummy_vl, seq_lens=seq_t
            )
            step_fn = lambda x_t, step: self._dit_step_velocity(
                x_t, step, st_tok, fut_tok, c_kvs, c_masks, step_taus, blk_mods, fin_mods
            )
            self.integrate_flow(step_fn, dummy_noise)
            if p_len > 0:
                rtc_pref = torch.randn((B, p_len, self.action_dim), dtype=torch.bfloat16, device=device) * 0.3
                self.integrate_flow(step_fn, dummy_noise, frozen_prefix=rtc_pref)

        calibrate_fp8_submodules(self, _cal_pass)

    def _compute_step_modulations(
        self,
        device: torch.device,
    ) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]], List[torch.Tensor]]:
        num_steps = int(self.num_flow_steps)
        step_ids = torch.arange(num_steps, dtype=torch.float64, device=device)
        t_discs = torch.floor((step_ids / float(num_steps)) * float(self.cfg.num_timestep_buckets)).to(
            dtype=torch.float32
        )
        dit_angles = t_discs.unsqueeze(1) * self.dit_time_freqs.unsqueeze(0)
        dit_proj = torch.cat([torch.cos(dit_angles), torch.sin(dit_angles)], dim=-1).to(torch.bfloat16)
        temb_silu_all = F.silu(self.time_fc2(F.silu(self.time_fc1(dit_proj))))

        act_angles = t_discs.unsqueeze(1) * self.act_pos_freqs.unsqueeze(0)
        taus_all = torch.cat([torch.sin(act_angles), torch.cos(act_angles)], dim=-1).to(torch.bfloat16)
        step_taus = [taus_all[s_i : s_i + 1] for s_i in range(num_steps)]

        blk_mods_by_step: List[List[torch.Tensor]] = [[] for _ in range(num_steps)]
        for blk in self.blocks:
            assert isinstance(blk, GR00TDiTBlock)
            m_all = blk.project_modulation(temb_silu_all)
            for s_i in range(num_steps):
                blk_mods_by_step[s_i].append(m_all[s_i : s_i + 1])
        fin_all = self.proj_out_1(temb_silu_all)
        fin_mods = [fin_all[s_i : s_i + 1] for s_i in range(num_steps)]
        return step_taus, blk_mods_by_step, fin_mods

    def _encode_actions(self, actions: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        B, T, _ = actions.shape
        cat = self.embodiment_id
        a_emb = self.act_W1(actions, cat)
        tau_exp = tau.view(1, 1, -1).expand(B, T, -1)
        x = F.silu(self.act_W2(torch.cat([a_emb, tau_exp], dim=-1), cat))
        out = self.act_W3(x, cat)
        if self.position_embedding is not None:
            out = out + self.position_embedding(self.action_pos_ids[:T]).unsqueeze(0)
        return out

    def _attends_text(self, block_idx: int) -> bool:
        return (block_idx % (2 * self.cfg.attend_text_every_n_blocks)) == 0

    def _prepare_dit_context(
        self,
        fast_obs: torch.Tensor,
        vl_embs: torch.Tensor,
        seq_lens: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
        List[Optional[torch.Tensor]],
        List[torch.Tensor],
        List[List[torch.Tensor]],
        List[torch.Tensor],
    ]:
        B = fast_obs.size(0)
        cat = self.embodiment_id
        state_tok = self.state_fc2(F.relu(self.state_fc1(fast_obs.unsqueeze(1), cat)), cat)
        fut_tok = (
            self.future_tokens.weight.unsqueeze(0).expand(B, -1, -1)
            if self.future_tokens is not None
            else None
        )

        S = vl_embs.size(1)
        pos_row = torch.arange(S, device=vl_embs.device).view(1, 1, 1, S)
        cross_kvs: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
        cross_masks: List[Optional[torch.Tensor]] = []

        if self.cfg.use_alternate_vl_dit:
            min_valid = min(S, self.cfg.vision_prefix_len + 1)
            valid_mask = (
                pos_row < seq_lens.to(torch.int64).clamp(min_valid, S).view(B, 1, 1, 1)
                if seq_lens is not None
                else None
            )
            non_img_base = self.non_img_mask_1d[:S].view(1, 1, 1, S)
            text_mask = (non_img_base & valid_mask) if valid_mask is not None else non_img_base
            vl_img = vl_embs.index_select(1, self.img_token_idx)
            for idx, blk in enumerate(self.blocks):
                if not blk.is_cross_attn:
                    cross_kvs.append(None)
                    cross_masks.append(None)
                elif self._attends_text(idx):
                    cross_kvs.append(blk.project_cross_kv(vl_embs))
                    cross_masks.append(text_mask)
                else:
                    cross_kvs.append(blk.project_cross_kv(vl_img))
                    cross_masks.append(None)
        else:
            full_mask = (
                pos_row < seq_lens.to(torch.int64).clamp(1, S).view(B, 1, 1, 1)
                if seq_lens is not None
                else None
            )
            for blk in self.blocks:
                if blk.is_cross_attn:
                    cross_kvs.append(blk.project_cross_kv(vl_embs))
                    cross_masks.append(full_mask)
                else:
                    cross_kvs.append(None)
                    cross_masks.append(None)
        step_taus, blk_mods_by_step, fin_mods = self._compute_step_modulations(fast_obs.device)
        return state_tok, fut_tok, cross_kvs, cross_masks, step_taus, blk_mods_by_step, fin_mods

    def _dit_step_velocity(
        self,
        actions_bf16: torch.Tensor,
        step: int,
        state_tok: torch.Tensor,
        fut_tok: Optional[torch.Tensor],
        cross_kvs: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
        cross_masks: List[Optional[torch.Tensor]],
        step_taus: List[torch.Tensor],
        blk_mods_by_step: List[List[torch.Tensor]],
        fin_mods: List[torch.Tensor],
    ) -> torch.Tensor:
        cat = self.embodiment_id
        act_feats = self._encode_actions(actions_bf16, step_taus[step])
        h = (
            torch.cat([state_tok, fut_tok, act_feats], dim=1)
            if fut_tok is not None
            else torch.cat([state_tok, act_feats], dim=1)
        )
        step_blk_mods = blk_mods_by_step[step]
        for idx, blk in enumerate(self.blocks):
            h = blk(h, step_blk_mods[idx], cross_kvs[idx], cross_masks[idx])

        shift, scale = fin_mods[step].chunk(2, dim=-1)
        h_norm = (
            self.norm_out(h.float()) * (1.0 + scale.float().unsqueeze(1)) + shift.float().unsqueeze(1)
        ).to(torch.bfloat16)
        out_hid = self.proj_out_2(h_norm[:, -actions_bf16.size(1) :, :])
        return self.dec_fc2(F.relu(self.dec_fc1(out_hid, cat)), cat)

    def prepare_flow_velocity(
        self,
        fast_obs: torch.Tensor,
        state: SemanticStateView,
    ) -> Callable[[torch.Tensor, int], torch.Tensor]:
        vl_embs, _delta_sec = state.read_hidden()
        st_tok, fut_tok, c_kvs, c_masks, step_taus, blk_mods, fin_mods = self._prepare_dit_context(
            fast_obs, vl_embs, seq_lens=state.seq_lens
        )
        return lambda x_t, step: self._dit_step_velocity(
            x_t, step, st_tok, fut_tok, c_kvs, c_masks, step_taus, blk_mods, fin_mods
        )


def build_gr00t(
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
    is_n17 = is_gr00t_n17_config(config) or model_kwargs.get("backbone_type") == "qwen3_vl"
    emb_tag = model_kwargs.pop("embodiment_tag", None)
    eff_config = dict(config)
    if emb_tag is not None or checkpoint_dir is not None:
        resolved_eid, resolved_cams, _, proc_kwargs = _resolve_gr00t_embodiment_info(
            checkpoint_dir,
            str(emb_tag) if emb_tag is not None else None,
            is_n17=is_n17,
            require_tag_on_multi=("embodiment_id" not in model_kwargs),
            require_eid=("embodiment_id" not in model_kwargs),
        )
        for pk_key in (
            "formalize_language",
            "use_albumentations",
            "shortest_image_edge",
            "image_target_size",
            "strict_action_padding_mask",
        ):
            if proc_kwargs.get(pk_key) is not None:
                eff_config[pk_key] = proc_kwargs[pk_key]
        if resolved_eid is not None and "embodiment_id" not in model_kwargs:
            model_kwargs["embodiment_id"] = resolved_eid
        if resolved_cams is not None and "num_cameras" not in model_kwargs:
            model_kwargs["num_cameras"] = resolved_cams

    default_tok_repo = _QWEN3_VL_TOKENIZER_REPO if is_n17 else _QWEN3_TOKENIZER_REPO
    tok_repo = str(_cfg_val(model_kwargs, "tokenizer_repo", default_tok_repo))
    formalize = bool(_cfg_val(model_kwargs, "formalize_language", _cfg_val(eff_config, "formalize_language", is_n17)))

    if prompt is not None and "prompt_len" not in model_kwargs:
        if isinstance(prompt, str):
            tok = load_hf_tokenizer(tok_repo, checkpoint_dir=checkpoint_dir)
            text = re.sub(r"[^\w\s]", "", prompt.lower()) if formalize else prompt
            req_len = len(tok.encode(text, add_special_tokens=False).ids) + (2 if is_n17 else 0)
        elif isinstance(prompt, torch.Tensor) and prompt.is_floating_point():
            req_len = int(prompt.size(-2))
        else:
            seq = prompt.flatten().tolist() if isinstance(prompt, torch.Tensor) else list(prompt)
            req_len = len(seq) + (2 if is_n17 and _QWEN_IM_END_ID not in seq else 0)
        model_kwargs["prompt_len"] = max(GR00TConfig.prompt_len, req_len)

    cfg = GR00TConfig.from_dict(eff_config, fast_precision=fast_precision, **model_kwargs)
    if cfg.backbone_type == "qwen3_vl":
        ign_keys: Tuple[str, ...] = (
            "backbone.model.lm_head.weight",
            "backbone.model.model.language_model.norm.weight",
        )
        ign_prefixes: Tuple[str, ...] = tuple(
            f"backbone.model.model.language_model.layers.{i}."
            for i in range(cfg.llm_layers, 64)
        )
    else:
        ign_keys = ("backbone.eagle_model.language_model.lm_head.weight",)
        ign_prefixes = (
            "backbone.eagle_model.vision_model.vision_model.head.",
            *(
                f"backbone.eagle_model.language_model.model.layers.{i}."
                for i in range(cfg.llm_layers, 64)
            ),
        )

    return build_dual_system(
        num_slow_layers=cfg.llm_layers,
        make_slow_stage=lambda lo, hi, is_first, is_last, dev: GR00TSlowStage(
            cfg,
            layer_start=lo,
            layer_end=hi,
            is_first_stage=is_first,
            is_last_stage=is_last,
            device=dev,
        ),
        make_fast_head=lambda dev, _init_w: GR00TFastHead(cfg, device=dev),
        checkpoint_dir=checkpoint_dir,
        weights=weights,
        strict_weights=strict_weights,
        slow_devices=slow_devices,
        fast_devices=fast_devices,
        fast_precision=fast_precision,
        prompt=prompt,
        calibration_obs=calibration_obs,
        model_name="GR00T Qwen3",
        ignore_weight_keys=ign_keys,
        ignore_weight_prefixes=ign_prefixes,
    )
