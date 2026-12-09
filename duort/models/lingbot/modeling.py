from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from ...channel import SemanticStateView, SlowCaptureContext, TemporalChannel, mark_sliceable
from ..base import DualSystemDeployment, FlowFastHead, SlowBackbone, build_dual_system, validate_fast_precision
from ..hub import WeightBinder, load_hf_tokenizer, peek_checkpoint_keys
from ..layers import (
    FP8Linear,
    Qwen3VLVisionTower,
    RMSNorm,
    apply_ada_rmsnorm_modulation,
    apply_rope_cos_sin,
    build_rope_1d_cos_sin,
    calibrate_fp8_submodules,
    merge_suffix_self_attention,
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
    if tokens.ndim != 2 or tokens.size(0) < num_task_tokens or tokens.size(0) % num_task_tokens != 0:
        raise ValueError(
            f"Expected 2D align tokens with dim0 divisible by {num_task_tokens}, got {tuple(tokens.shape)}"
        )
    f = tokens.float()
    return f.reshape(num_task_tokens, f.size(0) // num_task_tokens, f.size(1)).mean(dim=1)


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
        self._task_query_raw_cpu: Dict[str, torch.Tensor] = (
            {
                "depth_align_embs": torch.zeros((cfg.num_task_tokens, cfg.vlm_width), dtype=torch.float32),
                "current_video_align_embs": torch.zeros((cfg.num_task_tokens, cfg.vlm_width), dtype=torch.float32),
                "current_shared_task_proj.weight": torch.zeros((cfg.vlm_width, 2 * cfg.vlm_width), dtype=torch.float32),
                "current_shared_task_proj.bias": torch.zeros((cfg.vlm_width,), dtype=torch.float32),
                "future_video_align_embs": torch.zeros((cfg.num_task_tokens, cfg.vlm_width), dtype=torch.float32),
                "future_depth_align_embs": torch.zeros((cfg.num_task_tokens, cfg.vlm_width), dtype=torch.float32),
                "future_shared_task_proj.weight": torch.zeros((cfg.vlm_width, 2 * cfg.vlm_width), dtype=torch.float32),
                "future_shared_task_proj.bias": torch.zeros((cfg.vlm_width,), dtype=torch.float32),
            }
            if is_first_stage and cfg.use_depth_align and cfg.num_task_tokens > 0
            else {}
        )
        self._checkpoint_dir: Optional[Path] = None
        self._tokenizer: Any = None
        self.requires_grad_(False)

    def _configured_task_query_keys(self) -> List[str]:
        tq_keys: List[str] = ["depth_align_embs"]
        if self.cfg.use_future_video and self.cfg.use_current_shared_task_proj:
            tq_keys.extend(
                (
                    "current_video_align_embs",
                    "current_shared_task_proj.weight",
                    "current_shared_task_proj.bias",
                )
            )
        if self.cfg.use_future_video and not self.cfg.share_future_depth_query:
            tq_keys.append("future_video_align_embs")
        if self.cfg.use_future_depth:
            tq_keys.append("future_depth_align_embs")
            if (
                self.cfg.use_future_video
                and self.cfg.share_future_depth_query
                and self.cfg.use_shared_future_task_proj
            ):
                tq_keys.extend(
                    (
                        "future_video_align_embs",
                        "future_shared_task_proj.weight",
                        "future_shared_task_proj.bias",
                    )
                )
        return list(dict.fromkeys(tq_keys))

    @torch.no_grad()
    def _update_vision_boundary_embs(self) -> None:
        if not self.is_first_stage or self._embed_weight_cpu is None:
            return
        dev = self.vstart_emb.device
        self.vstart_emb.copy_(self._embed_weight_cpu[_QWEN_VISION_START_ID].view(1, 1, -1).to(device=dev))
        self.vend_emb.copy_(self._embed_weight_cpu[_QWEN_VISION_END_ID].view(1, 1, -1).to(device=dev))

    @torch.no_grad()
    def _recompute_task_queries(self) -> None:
        """Recomputes static perceptual query embeddings from ``_task_query_raw_cpu``."""
        if not self.is_first_stage or not self.cfg.use_depth_align or self.cfg.num_task_tokens <= 0:
            return
        raw = self._task_query_raw_cpu
        cur_depth = raw["depth_align_embs"]
        if self.cfg.use_future_video and self.cfg.use_current_shared_task_proj:
            cur_task = F.linear(
                torch.cat([cur_depth, raw["current_video_align_embs"]], dim=-1),
                raw["current_shared_task_proj.weight"],
                raw["current_shared_task_proj.bias"],
            )
        else:
            cur_task = cur_depth

        segs: List[torch.Tensor] = [cur_task]
        if self.cfg.use_future_video and not self.cfg.share_future_depth_query:
            segs.append(raw["future_video_align_embs"])

        if self.cfg.use_future_depth:
            fut_depth = raw["future_depth_align_embs"]
            if (
                self.cfg.use_future_video
                and self.cfg.share_future_depth_query
                and self.cfg.use_shared_future_task_proj
            ):
                fut_task = F.linear(
                    torch.cat([fut_depth, raw["future_video_align_embs"]], dim=-1),
                    raw["future_shared_task_proj.weight"],
                    raw["future_shared_task_proj.bias"],
                )
            else:
                fut_task = fut_depth
            segs.append(fut_task)

        task_q = torch.cat(segs, dim=0).to(dtype=torch.bfloat16).contiguous()
        self._task_query_cpu = task_q
        if self.task_query_embs.numel() > 0:
            self.task_query_embs.copy_(task_q.to(device=self.task_query_embs.device))

    def bind_weights(self, binder: WeightBinder) -> None:
        q_root = "qwenvl_with_expert.qwenvl.model"
        if self.is_first_stage:
            assert self.vision_tower is not None
            emb_slot = binder.cpu_tensor(
                f"{q_root}.language_model.embed_tokens.weight",
                lambda w: setattr(self, "_embed_weight_cpu", w),
                dtype=torch.bfloat16,
                expected_dim1=self.cfg.vlm_width,
            )
            binder.post_load(self._update_vision_boundary_embs, slots=(emb_slot,))
            binder.sub(f"{q_root}.visual", self.vision_tower)

            if self.cfg.use_depth_align and self.cfg.num_task_tokens > 0:
                n_task = self.cfg.num_task_tokens
                w_dim = self.cfg.vlm_width
                tq_slots: List[int] = []
                for sk in self._configured_task_query_keys():
                    if sk.endswith(".weight"):
                        slot = binder.cpu_tensor(
                            sk,
                            lambda w, k=sk: self._task_query_raw_cpu.__setitem__(k, w),
                            dtype=torch.float32,
                            expected_shape=(w_dim, 2 * w_dim),
                        )
                    elif sk.endswith(".bias"):
                        slot = binder.cpu_tensor(
                            sk,
                            lambda w, k=sk: self._task_query_raw_cpu.__setitem__(k, w),
                            dtype=torch.float32,
                            expected_shape=(w_dim,),
                        )
                    else:
                        slot = binder.cpu_tensor(
                            sk,
                            lambda w, k=sk: self._task_query_raw_cpu.__setitem__(k, w),
                            dtype=torch.float32,
                            expected_shape=(n_task, w_dim),
                            transform=lambda t, n=n_task: _pool_align_tokens(t, n),
                        )
                    tq_slots.append(slot)
                binder.post_load(self._recompute_task_queries, slots=tq_slots)

        for local_i, layer in enumerate(self.layers):
            binder.sub(f"{q_root}.language_model.layers.{self.layer_start + local_i}", layer)

        if self.is_last_stage and self.final_norm is not None:
            binder.sub(f"{q_root}.language_model.norm", self.final_norm)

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
                    stg._task_query_raw_cpu = {k: v.clone() for k, v in self._task_query_raw_cpu.items()}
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

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.param("weight", self.weight)
        if self.bias is not None:
            binder.param("bias", self.bias)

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

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.param("weight", self.weight)
        binder.sub("gamma", self.gamma)
        binder.sub("beta", self.beta)

    def project_modulation(self, cond_f32: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.gamma(cond_f32), self.beta(cond_f32)], dim=-1)

    def forward(self, x: torch.Tensor, mod_f32: torch.Tensor) -> torch.Tensor:
        return apply_ada_rmsnorm_modulation(x, mod_f32, eps=self.eps, weight=self.weight)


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

    with torch.cuda.device(top_idx.device):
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

    with torch.cuda.device(h_flat.device):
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

    with torch.cuda.device(h_flat.device):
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

    @staticmethod
    def _quantize_routed_proj(w_f32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scale = (w_f32.abs().amax(dim=-1) / 448.0).clamp_min(1e-12)
        q_fp8 = (w_f32 / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return q_fp8, scale

    @torch.no_grad()
    def _set_routed_proj(self, kind: str, w_f32: torch.Tensor) -> None:
        I = self.moe_inter
        q_fp8, scale = self._quantize_routed_proj(w_f32)
        if kind == "gate":
            self.gate_up_fp8[:, :I, :].copy_(q_fp8)
            self.w_gate_scale.copy_(scale)
        elif kind == "up":
            self.gate_up_fp8[:, I:, :].copy_(q_fp8)
            self.w_up_scale.copy_(scale)
        else:
            self.down_fp8.copy_(q_fp8)
            self.w_down_scale.copy_(scale)

    @torch.no_grad()
    def _init_random_fp8(self) -> None:
        dev = self.gate_up_fp8.device
        E, D, I = self.num_experts, self.hidden_size, self.moe_inter
        gu = torch.randn((E, 2 * I, D), dtype=torch.float32, device=dev) * 0.02
        dn = torch.randn((E, D, I), dtype=torch.float32, device=dev) * 0.02
        self._set_routed_proj("gate", gu[:, :I])
        self._set_routed_proj("up", gu[:, I:])
        self._set_routed_proj("down", dn)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("gate", self.gate)
        binder.param("e_score_correction_bias", self.e_score_correction_bias)
        E, D, I = self.num_experts, self.hidden_size, self.moe_inter
        if self.use_fp8:
            dev = self.gate_up_fp8.device
            for key_name, shape, kind in (
                ("experts.gate_proj", (E, I, D), "gate"),
                ("experts.up_proj", (E, I, D), "up"),
                ("experts.down_proj", (E, D, I), "down"),
            ):
                binder.fused_group(
                    (key_name,),
                    shapes=(shape,),
                    dtype=torch.float32,
                    device=dev,
                    apply_fn=lambda parts, k=kind: self._set_routed_proj(k, parts[0]),
                )
        else:
            assert self.gate_up_weight is not None and self.down_weight is not None
            binder.param("experts.gate_proj", self.gate_up_weight[:, :I, :])
            binder.param("experts.up_proj", self.gate_up_weight[:, I:, :])
            binder.param("experts.down_proj", self.down_weight)

        binder.fused_linear(
            ("shared_expert.gate_proj", "shared_expert.up_proj"),
            self.shared_gate_up,
            (self.shared_inter, self.shared_inter),
        )
        binder.sub("shared_expert.down_proj", self.shared_down)
        if self.shared_expert_gate is not None:
            binder.sub("shared_expert_gate", self.shared_expert_gate)

    @torch.no_grad()
    def begin_calibration(self) -> None:
        if self.use_fp8:
            require_fp8_device(self.gate_up_fp8.device)
            self._calibrating = True
            self._obs_up_amax = 0.0
            self._obs_down_amax = 0.0
            self.up_act_scale.fill_(8.0 / 448.0)
            self.inv_up_act_scale.fill_(448.0 / 8.0)
            self.down_act_scale.fill_(8.0 / 448.0)
            self.inv_down_act_scale.fill_(448.0 / 8.0)

    @torch.no_grad()
    def finish_calibration(self) -> None:
        if self.use_fp8 and self._calibrating:
            self._calibrating = False
            su = max(self._obs_up_amax * 1.6 / 448.0, 1e-4)
            sd = max(self._obs_down_amax * 1.6 / 448.0, 1e-4)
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
        self.mlp_dim = cfg.expert_mlp_dim
        self.gate_up = FP8Linear(cfg.expert_width, 2 * cfg.expert_mlp_dim, use_fp8=use_fp8, device=device)
        self.down = FP8Linear(cfg.expert_mlp_dim, cfg.expert_width, use_fp8=use_fp8, device=device)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.fused_linear(("gate_proj", "up_proj"), self.gate_up, (self.mlp_dim, self.mlp_dim))
        binder.sub("down_proj", self.down)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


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

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("input_layernorm", self.input_layernorm)
        binder.sub("post_attention_layernorm", self.post_attention_layernorm)
        binder.fused_linear(
            ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
            self.qkv_proj,
            (self.q_dim, self.kv_dim, self.kv_dim),
        )
        binder.sub("self_attn.o_proj", self.o_proj)
        binder.sub("mlp", self.mlp)

    def forward(
        self,
        x: torch.Tensor,
        mod_in: Optional[torch.Tensor],
        mod_post: Optional[torch.Tensor],
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        state: SemanticStateView,
        layer_idx: int,
    ) -> torch.Tensor:
        B, Q_len, _ = x.shape
        if self.adanorm_time:
            assert mod_in is not None
            h = self.input_layernorm(x, mod_in)
        else:
            h = self.input_layernorm(x)
        qkv = self.qkv_proj(h)
        q, k_suf, v_suf = qkv.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = apply_rope_cos_sin(q.view(B, Q_len, self.num_heads, self.head_dim), rope_cos, rope_sin)
        k_suf = apply_rope_cos_sin(k_suf.view(B, Q_len, self.num_kv_heads, self.head_dim), rope_cos, rope_sin)
        v_suf = v_suf.view(B, Q_len, self.num_kv_heads, self.head_dim)

        out_pre, lse_pre = state.cross_attend(q, layer_idx, return_lse=True)  # type: ignore[misc]
        attn_out = merge_suffix_self_attention(q, k_suf, v_suf, out_pre, lse_pre, state_token_prefix=True)

        x = x + self.o_proj(attn_out.reshape(B, Q_len, self.q_dim))
        if self.adanorm_time:
            assert mod_post is not None
            h2 = self.post_attention_layernorm(x, mod_post)
        else:
            h2 = self.post_attention_layernorm(x)
        return x + self.mlp(h2)


class LingBotFastHead(FlowFastHead):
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
        self.num_flow_steps = cfg.num_inference_steps
        self.flow_noise_at_one = True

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

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("state_proj", self.state_proj)
        binder.sub("action_in_proj", self.action_in_proj)
        binder.sub("action_time_mlp_in", self.action_time_mlp_in)
        binder.sub("action_time_mlp_out", self.action_time_mlp_out)
        binder.sub("action_out_proj", self.action_out_proj)
        e_root = "qwenvl_with_expert.qwen_expert.model"
        for idx, layer in enumerate(self.layers):
            binder.sub(f"{e_root}.layers.{idx}", layer)
        binder.sub(f"{e_root}.norm", self.final_norm)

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
        pt_rows = [list(range(b * num_p, (b + 1) * num_p)) for b in range(B)]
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
        p_len = min(10, max(0, self.chunk_size - 1)) if self.rtc_conditioning_supported else 0

        def _cal_pass() -> None:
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
            dummy_obs = torch.randn((B, self.cfg.max_state_dim), dtype=torch.bfloat16, device=device) * 0.5
            empty_pref = torch.zeros((B, 0, self.action_dim), dtype=torch.bfloat16, device=device)
            self.forward(dummy_obs, view, empty_pref)
            if p_len > 0:
                rtc_pref = torch.randn((B, p_len, self.action_dim), dtype=torch.bfloat16, device=device) * 0.3
                self.forward(dummy_obs, view, rtc_pref)

        moe_mods = [m for m in self.modules() if isinstance(m, LingBotSparseMoE) and m.use_fp8]
        for m in moe_mods:
            m.begin_calibration()
        try:
            calibrate_fp8_submodules(self, _cal_pass)
        finally:
            for m in moe_mods:
                m.finish_calibration()

    def _compute_step_modulations(
        self,
    ) -> Tuple[List[List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]], List[Optional[torch.Tensor]]]:
        num_steps = int(self.num_flow_steps)
        sin_all = self.step_sin_embs[:num_steps]
        layer_mods_by_step: List[List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]] = [
            [] for _ in range(num_steps)
        ]
        for layer in self.layers:
            assert isinstance(layer, LingBotExpertLayer)
            if layer.adanorm_time:
                assert isinstance(layer.input_layernorm, LingBotAdaRMSNorm)
                assert isinstance(layer.post_attention_layernorm, LingBotAdaRMSNorm)
                m_in = layer.input_layernorm.project_modulation(sin_all)
                m_post = layer.post_attention_layernorm.project_modulation(sin_all)
                for s_i in range(num_steps):
                    layer_mods_by_step[s_i].append((m_in[s_i : s_i + 1], m_post[s_i : s_i + 1]))
            else:
                for s_i in range(num_steps):
                    layer_mods_by_step[s_i].append((None, None))
        if self.cfg.final_norm_adanorm:
            assert isinstance(self.final_norm, LingBotAdaRMSNorm)
            f_all = self.final_norm.project_modulation(sin_all)
            final_mods: List[Optional[torch.Tensor]] = [f_all[s_i : s_i + 1] for s_i in range(num_steps)]
        else:
            final_mods = [None for _ in range(num_steps)]
        return layer_mods_by_step, final_mods

    def _step_velocity(
        self,
        state_emb_f32: torch.Tensor,
        x_t_f32: torch.Tensor,
        step_idx: int,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        layer_mods_by_step: List[List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]],
        final_mods: List[Optional[torch.Tensor]],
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
        step_mods = layer_mods_by_step[step_idx]
        for idx, layer in enumerate(self.layers):
            mod_in, mod_post = step_mods[idx]
            h = layer(h, mod_in, mod_post, rope_cos, rope_sin, state, idx)
        if self.cfg.final_norm_adanorm:
            f_mod = final_mods[step_idx]
            assert f_mod is not None
            h_out = self.final_norm(h, f_mod)
        else:
            h_out = self.final_norm(h)
        return self.action_out_proj(h_out[:, -self.chunk_size :, :].float())

    def prepare_flow_velocity(
        self,
        fast_obs: torch.Tensor,
        state: SemanticStateView,
    ) -> Callable[[torch.Tensor, int], torch.Tensor]:
        state_emb_f32 = self.state_proj(fast_obs.float()).unsqueeze(1)
        prefix_offsets = (state.seq_lens.to(torch.int64) + self.cfg.mrope_delta).clamp_min(0)
        pos_ids = prefix_offsets.unsqueeze(1) + self.suffix_offsets.unsqueeze(0)
        rope_cos, rope_sin = build_rope_1d_cos_sin(
            pos_ids, self.cfg.action_head_dim, rope_theta=self.cfg.rope_theta
        )
        layer_mods_by_step, final_mods = self._compute_step_modulations()
        return lambda x_t, step: self._step_velocity(
            state_emb_f32, x_t, step, rope_cos, rope_sin, layer_mods_by_step, final_mods, state
        )


def _infer_lingbot_align_kwargs(
    config: Dict[str, Any],
    model_kwargs: Dict[str, Any],
    weight_keys: Set[str],
) -> None:
    if "align_params" in config:
        return
    m_prefix = "model." if any(k.startswith("model.") for k in weight_keys) else ""
    has_key = weight_keys.__contains__
    if "use_depth_align" not in config and "use_depth_align" not in model_kwargs:
        model_kwargs["use_depth_align"] = has_key(f"{m_prefix}depth_align_embs")
    eff_depth_align = bool(model_kwargs.get("use_depth_align", config.get("use_depth_align", True)))
    if not eff_depth_align:
        return
    if "use_future_depth" not in config and "use_future_depth" not in model_kwargs:
        model_kwargs["use_future_depth"] = has_key(f"{m_prefix}future_depth_align_embs")
    if "use_future_video" not in config and "use_future_video" not in model_kwargs:
        model_kwargs["use_future_video"] = has_key(
            f"{m_prefix}current_video_align_embs"
        ) or has_key(f"{m_prefix}future_video_align_embs")
    if "use_current_shared_task_proj" not in config and "use_current_shared_task_proj" not in model_kwargs:
        model_kwargs["use_current_shared_task_proj"] = has_key(
            f"{m_prefix}current_shared_task_proj.weight"
        )
    if "use_shared_future_task_proj" not in config and "use_shared_future_task_proj" not in model_kwargs:
        model_kwargs["use_shared_future_task_proj"] = has_key(
            f"{m_prefix}future_shared_task_proj.weight"
        )
    if "share_future_depth_query" not in config and "share_future_depth_query" not in model_kwargs:
        eff_fut_depth = bool(model_kwargs.get("use_future_depth", config.get("use_future_depth", True)))
        eff_shared_fut_proj = bool(
            model_kwargs.get("use_shared_future_task_proj", config.get("use_shared_future_task_proj", True))
        )
        has_fut_vid_embs = has_key(f"{m_prefix}future_video_align_embs")
        model_kwargs["share_future_depth_query"] = not (
            has_fut_vid_embs and (not eff_fut_depth or not eff_shared_fut_proj)
        )


def build_lingbot(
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

    ckpt_keys = peek_checkpoint_keys(checkpoint_dir, weights=weights, strict=strict_weights)
    if ckpt_keys is not None:
        _infer_lingbot_align_kwargs(config, model_kwargs, ckpt_keys)
    cfg = LingBotConfig.from_dict(config, fast_precision=fast_precision, **model_kwargs)

    return build_dual_system(
        num_slow_layers=cfg.num_layers,
        make_slow_stage=lambda lo, hi, is_first, is_last, dev: LingBotSlowStage(
            cfg,
            layer_start=lo,
            layer_end=hi,
            is_first_stage=is_first,
            is_last_stage=is_last,
            device=dev,
        ),
        make_fast_head=lambda dev, init_w: LingBotFastHead(cfg, device=dev, init_weights=init_w),
        checkpoint_dir=checkpoint_dir,
        weights=weights,
        strict_weights=strict_weights,
        slow_devices=slow_devices,
        fast_devices=fast_devices,
        fast_precision=fast_precision,
        prompt=prompt,
        calibration_obs=calibration_obs,
        model_name="LingBot Qwen3-VL",
        ignore_weight_keys=_OPTIONAL_LM_HEAD_KEYS,
        ignore_weight_prefixes=_AUX_ALIGN_PROJECTOR_PREFIXES,
    )
