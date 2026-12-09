from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...channel import SemanticStateView, SlowCaptureContext, TemporalChannel, mark_sliceable
from ..base import DualSystemDeployment, FlowFastHead, SlowBackbone, build_dual_system, validate_fast_precision
from ..hub import WeightBinder, load_hf_tokenizer
from ..layers import (
    FP8Linear,
    RMSNorm,
    SigLIPVisionTower,
    apply_rope_cos_sin,
    build_rope_1d_cos_sin,
    calibrate_fp8_submodules,
    merge_suffix_self_attention,
    sinusoidal_time_embedding,
)
from .config import SmolVLAConfig, _SMOLVLM_TOKENIZER_REPO
from .processor import SmolVLAProcessor


class SmolVLMSlowLayer(nn.Module):
    def __init__(self, cfg: SmolVLAConfig, *, has_expert_kv_proj: bool, device: torch.device) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        self.input_layernorm = RMSNorm(cfg.vlm_width, eps=1e-5, device=device)
        self.q_proj = nn.Linear(cfg.vlm_width, q_dim, bias=False, device=device, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(cfg.vlm_width, kv_dim, bias=False, device=device, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(cfg.vlm_width, kv_dim, bias=False, device=device, dtype=torch.bfloat16)
        self.o_proj = mark_sliceable(
            nn.Linear(q_dim, cfg.vlm_width, bias=False, device=device, dtype=torch.bfloat16)
        )

        self.post_attention_layernorm = RMSNorm(cfg.vlm_width, eps=1e-5, device=device)
        self.gate_proj = mark_sliceable(
            nn.Linear(cfg.vlm_width, cfg.vlm_mlp_dim, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.up_proj = mark_sliceable(
            nn.Linear(cfg.vlm_width, cfg.vlm_mlp_dim, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.down_proj = mark_sliceable(
            nn.Linear(cfg.vlm_mlp_dim, cfg.vlm_width, bias=False, device=device, dtype=torch.bfloat16)
        )

        if has_expert_kv_proj:
            self.expert_k_proj = nn.Linear(kv_dim, kv_dim, bias=False, device=device, dtype=torch.bfloat16)
            self.expert_v_proj = nn.Linear(kv_dim, kv_dim, bias=False, device=device, dtype=torch.bfloat16)
        else:
            self.expert_k_proj = None
            self.expert_v_proj = None
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("input_layernorm", self.input_layernorm)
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
        pos_ids: torch.Tensor,
        pos_cos: torch.Tensor,
        pos_sin: torch.Tensor,
        seq_lens: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_proj(h).view(B, S, self.num_heads, self.head_dim)
        k = self.k_proj(h).view(B, S, self.num_kv_heads, self.head_dim)
        v = self.v_proj(h).view(B, S, self.num_kv_heads, self.head_dim)
        q = apply_rope_cos_sin(q, pos_cos, pos_sin)
        k = apply_rope_cos_sin(k, pos_cos, pos_sin)

        groups = self.num_heads // self.num_kv_heads
        k_exp = k.transpose(1, 2).repeat_interleave(groups, dim=1)
        v_exp = v.transpose(1, 2).repeat_interleave(groups, dim=1)
        q_pos = pos_ids.view(1, 1, S, 1)
        k_pos = pos_ids.view(1, 1, 1, S)
        sl = (
            seq_lens.to(torch.int64).clamp(2, S).view(B, 1, 1, 1)
            if seq_lens is not None
            else torch.full((B, 1, 1, 1), S, dtype=torch.int64, device=x.device)
        )
        attn_mask = k_pos < torch.where(q_pos < sl - 1, sl - 1, sl)
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k_exp, v_exp, attn_mask=attn_mask).transpose(
            1, 2
        )
        x = x + self.o_proj(attn.reshape(B, S, self.num_heads * self.head_dim))
        h2 = self.post_attention_layernorm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))

        if self.expert_k_proj is not None and self.expert_v_proj is not None:
            kv_dim = self.num_kv_heads * self.head_dim
            k_tsc = self.expert_k_proj(k.reshape(B, S, kv_dim)).view(B, S, self.num_kv_heads, self.head_dim)
            v_tsc = self.expert_v_proj(v.reshape(B, S, kv_dim)).view(B, S, self.num_kv_heads, self.head_dim)
        else:
            k_tsc, v_tsc = k, v
        return x, k_tsc, v_tsc


class SmolVLASlowStage(SlowBackbone):
    """Pipeline-capable System-2 SmolVLM2 Backbone for SmolVLA (head_dim=64)."""

    def __init__(
        self,
        cfg: SmolVLAConfig,
        *,
        preproject_expert_kv: bool = True,
        layer_start: int = 0,
        layer_end: Optional[int] = None,
        is_first_stage: bool = True,
        is_last_stage: bool = True,
        device: Union[str, torch.device] = "cuda:0",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.cfg = cfg
        self.preproject_expert_kv = preproject_expert_kv
        self.layer_start = layer_start
        self.layer_end = cfg.num_layers if layer_end is None else layer_end
        self.is_first_stage = is_first_stage
        self.is_last_stage = is_last_stage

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
            self.vision_tower = SigLIPVisionTower(
                hidden_size=cfg.vision_width,
                intermediate_size=cfg.vision_mlp_dim,
                num_layers=cfg.vision_layers,
                num_heads=cfg.vision_heads,
                image_size=cfg.image_size,
                patch_size=cfg.patch_size,
                device=dev,
            )
            in_conn = cfg.vision_width * (cfg.scale_factor ** 2)
            self.connector_proj = mark_sliceable(
                nn.Linear(in_conn, cfg.vlm_width, bias=False, device=dev, dtype=torch.bfloat16)
            )
            self.state_proj = nn.Linear(
                cfg.max_state_dim, cfg.vlm_width, bias=True, device=dev, dtype=torch.bfloat16
            )
            self.register_buffer(
                "img_start_emb", torch.zeros((1, 2, cfg.vlm_width), dtype=torch.bfloat16, device=dev)
            )
            self.register_buffer(
                "img_end_emb", torch.zeros((1, 1, cfg.vlm_width), dtype=torch.bfloat16, device=dev)
            )
            self._init_prompt_ring(
                cfg.prompt_len,
                cfg.vlm_width,
                cfg.prefix_seq_len,
                dev,
                state_dim=cfg.max_state_dim,
            )
        else:
            self.vision_tower = None
            self.connector_proj = None
            self.state_proj = None

        S = cfg.prefix_seq_len
        self.register_buffer("pos_ids", torch.arange(S, dtype=torch.int64, device=dev))

        self.layers = nn.ModuleList(
            [
                mark_sliceable(
                    SmolVLMSlowLayer(
                        cfg,
                        has_expert_kv_proj=(preproject_expert_kv and (g_idx % 2 == 1)),
                        device=dev,
                    )
                )
                for g_idx in range(self.layer_start, self.layer_end)
            ]
        )
        self.final_norm = RMSNorm(cfg.vlm_width, eps=1e-5, device=dev) if is_last_stage else None
        self._embed_weight_cpu: Optional[torch.Tensor] = None
        self._checkpoint_dir: Optional[Path] = None
        self._tokenizer: Any = None
        self.requires_grad_(False)

    @torch.no_grad()
    def _update_image_boundary_embs(self) -> None:
        if not self.is_first_stage or self._embed_weight_cpu is None:
            return
        dev = self.img_start_emb.device
        # Upstream lerobot modeling_smolvla.py:618-664 scales img_emb and lang_emb by
        # sqrt(vlm_width) while keeping SmolVLM2 image boundary tokens (49189, 49152) unscaled.
        start_ids = torch.tensor([49189, 49152], dtype=torch.long)
        end_ids = torch.tensor([49189], dtype=torch.long)
        self.img_start_emb.copy_(F.embedding(start_ids, self._embed_weight_cpu).unsqueeze(0).to(dev))
        self.img_end_emb.copy_(F.embedding(end_ids, self._embed_weight_cpu).unsqueeze(0).to(dev))

    def bind_weights(self, binder: WeightBinder) -> None:
        v_root = "model.vlm_with_expert.vlm.model"
        e_root = "model.vlm_with_expert.lm_expert"
        if self.is_first_stage:
            assert self.vision_tower is not None and self.connector_proj is not None and self.state_proj is not None
            emb_slot = binder.cpu_tensor(
                f"{v_root}.text_model.embed_tokens.weight",
                lambda w: setattr(self, "_embed_weight_cpu", w),
                dtype=torch.bfloat16,
                expected_dim1=self.cfg.vlm_width,
            )
            binder.post_load(self._update_image_boundary_embs, slots=(emb_slot,))
            binder.sub(f"{v_root}.vision_model", self.vision_tower)
            binder.sub(f"{v_root}.connector.modality_projection.proj", self.connector_proj)
            binder.sub("model.state_proj", self.state_proj)

        for local_i, layer in enumerate(self.layers):
            g_idx = self.layer_start + local_i
            binder.sub(f"{v_root}.text_model.layers.{g_idx}", layer)
            if layer.expert_k_proj is not None and layer.expert_v_proj is not None:
                binder.sub(f"{e_root}.layers.{g_idx}.self_attn.k_proj", layer.expert_k_proj)
                binder.sub(f"{e_root}.layers.{g_idx}.self_attn.v_proj", layer.expert_v_proj)

        if self.is_last_stage and self.final_norm is not None:
            binder.sub(f"{v_root}.text_model.norm", self.final_norm)

    def _get_tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = load_hf_tokenizer(self.cfg.tokenizer_repo, checkpoint_dir=self._checkpoint_dir)
        return self._tokenizer

    def _format_state_vec(self, state: Union[Sequence[float], torch.Tensor]) -> torch.Tensor:
        st = state if isinstance(state, torch.Tensor) else torch.tensor(list(state), dtype=torch.float32)
        st = st.squeeze(0) if st.ndim == 2 and st.size(0) == 1 else st
        if st.ndim != 1:
            raise ValueError(f"SmolVLASlowBackbone state must be 1D, got shape {tuple(st.shape)}")
        if st.numel() > self.cfg.max_state_dim:
            st = st[: self.cfg.max_state_dim]
        elif st.numel() < self.cfg.max_state_dim:
            st = F.pad(st, (0, self.cfg.max_state_dim - st.numel()), value=0.0)
        return st

    @torch.no_grad()
    def set_state(self, state: torch.Tensor) -> None:
        if not self.is_first_stage or self.slot_states is None:
            return
        if state.ndim == 2 and state.size(0) > 1 or state.ndim != 1 and not (state.ndim == 2 and state.size(0) == 1):
            raise ValueError(
                f"SmolVLASlowBackbone state must be 1D with <= {self.cfg.max_state_dim} elements, "
                f"got {tuple(state.shape)}"
            )
        if state.numel() > self.cfg.max_state_dim:
            raise ValueError(
                f"SmolVLASlowBackbone state must have <= {self.cfg.max_state_dim} elements, got {state.numel()}"
            )
        st_dev = self._format_state_vec(state).to(device=self.slot_states.device, dtype=torch.bfloat16)
        self.slot_states.copy_(st_dev.unsqueeze(0).expand_as(self.slot_states))

    @torch.no_grad()
    def set_prompt(
        self,
        prompt: Union[str, Sequence[int], torch.Tensor],
        *,
        state: Optional[Union[Sequence[float], torch.Tensor]] = None,
        stream_id: Optional[int] = None,
        busy_rows: Tuple[int, int] = (-1, -1),
    ) -> None:
        if not self.is_first_stage:
            return
        st_vec = self._format_state_vec(state) if state is not None else None
        if isinstance(prompt, torch.Tensor) and prompt.is_floating_point():
            emb_in = prompt.squeeze(0) if prompt.ndim == 3 and prompt.size(0) == 1 else prompt
            if emb_in.ndim != 2 or emb_in.size(1) != self.cfg.vlm_width:
                raise ValueError(
                    f"Floating-point prompt embedding must have shape [L, {self.cfg.vlm_width}], "
                    f"got {tuple(prompt.shape)}"
                )
            emb = emb_in.to(dtype=torch.bfloat16)
            valid_prompt_len = min(int(emb.size(0)), self.cfg.prompt_len)
            if emb.size(0) >= self.cfg.prompt_len:
                emb = emb[: self.cfg.prompt_len]
            else:
                emb = F.pad(emb, (0, 0, 0, self.cfg.prompt_len - emb.size(0)), value=0.0)
            valid_seq_len = self.cfg.num_cameras * self.cfg.camera_prefix_tokens + valid_prompt_len + 1
            self._write_prompt_slot(emb, valid_seq_len, stream_id, busy_rows, state=st_vec)
            return

        if self._embed_weight_cpu is None:
            raise RuntimeError(
                "SmolVLASlowBackbone cannot embed text or token IDs without loaded vocabulary weights; "
                "load a checkpoint or pass 2D floating-point prompt embeddings [L, vlm_width]"
            )

        if isinstance(prompt, str):
            tok = self._get_tokenizer()
            ids = tok.encode(prompt).ids
        elif isinstance(prompt, torch.Tensor):
            ids = [int(v) for v in prompt.flatten().tolist()]
        else:
            ids = [int(v) for v in prompt]

        valid_prompt_len = min(len(ids), self.cfg.prompt_len)
        pad_id = 2
        if len(ids) >= self.cfg.prompt_len:
            ids = ids[: self.cfg.prompt_len]
        else:
            ids = ids + [pad_id] * (self.cfg.prompt_len - len(ids))

        idx_t = torch.tensor(ids, dtype=torch.long)
        emb_cpu = F.embedding(idx_t, self._embed_weight_cpu) * math.sqrt(self.cfg.vlm_width)
        valid_seq_len = self.cfg.num_cameras * self.cfg.camera_prefix_tokens + valid_prompt_len + 1
        self._write_prompt_slot(emb_cpu, valid_seq_len, stream_id, busy_rows, state=st_vec)

    def _pixel_shuffle_and_project(self, vis: torch.Tensor) -> torch.Tensor:
        # vis: [B, Cams, 1024, 768] -> [B, Cams, 64, 960]
        assert self.connector_proj is not None
        B, Cams, _P, D = vis.shape
        g = self.cfg.image_size // self.cfg.patch_size
        sf = self.cfg.scale_factor
        x = vis.view(B * Cams, g // sf, sf, g // sf, sf, D).permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(B, Cams, (g // sf) ** 2, D * sf * sf)
        return self.connector_proj(x) * math.sqrt(self.cfg.vlm_width)

    def encode_prefix(
        self,
        obs: torch.Tensor,
        prompt_slot_ids: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert self.is_first_stage and self.vision_tower is not None and self.state_proj is not None
        B = obs.size(0)
        if prompt_slot_ids is None:
            prompt_slot_ids = self._resolve_prompt_slot_ids(B, obs.device)
        if seq_lens is None:
            seq_lens = self.stream_seq_lens_gpu.index_select(0, prompt_slot_ids.to(torch.int64))
        lang = self.lang_embeds.index_select(0, prompt_slot_ids.to(torch.int64))
        vis = self._pixel_shuffle_and_project(self.vision_tower(obs))
        cam_chunks = []
        if self.cfg.add_image_special_tokens:
            s_tok = self.img_start_emb.expand(B, -1, -1)
            e_tok = self.img_end_emb.expand(B, -1, -1)
            for c in range(self.cfg.num_cameras):
                cam_chunks.extend([s_tok, vis[:, c], e_tok])
        else:
            for c in range(self.cfg.num_cameras):
                cam_chunks.append(vis[:, c])
        assert self.slot_states is not None
        st_vec = self.slot_states.index_select(0, prompt_slot_ids.to(torch.int64))
        st_tok = self.state_proj(st_vec).unsqueeze(1)
        x = torch.cat([*cam_chunks, lang, st_tok], dim=1)
        S = x.size(1)
        st_idx = (seq_lens.to(torch.int64) - 1).clamp(0, S - 1).view(B, 1, 1).expand_as(st_tok)
        return x.scatter(1, st_idx, st_tok)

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
        if self.is_first_stage:
            x = self.encode_prefix(obs_or_hidden, prompt_slot_ids=slot_ids, seq_lens=seq_lens)
        else:
            x = obs_or_hidden
        pos_cos, pos_sin = build_rope_1d_cos_sin(self.pos_ids, self.cfg.head_dim)
        for local_i, layer in enumerate(self.layers):
            x, k_tsc, v_tsc = layer(x, self.pos_ids, pos_cos, pos_sin, seq_lens)
            ctx.write_layer_kv(self.layer_start + local_i, k_tsc, v_tsc)
        if self.is_last_stage and self.final_norm is not None:
            x = self.final_norm(x)
        return x

    def split_pipeline(self, stage_devices: Sequence[int]) -> List[nn.Module]:
        P = len(stage_devices)
        if P == 1:
            return [self.to(device=f"cuda:{int(stage_devices[0])}", dtype=torch.bfloat16)]
        if not (self.is_first_stage and self.is_last_stage):
            raise RuntimeError("split_pipeline requires a full unsplit SmolVLASlowBackbone")
        L = len(self.layers)
        if P > L:
            raise ValueError(f"Cannot split {L} SmolVLA layers across {P} pipeline stages")

        stages: List[nn.Module] = []
        for p in range(P):
            lo = (p * L) // P
            hi = ((p + 1) * L) // P
            dev = torch.device(f"cuda:{int(stage_devices[p])}")
            stg = SmolVLASlowStage(
                self.cfg,
                preproject_expert_kv=self.preproject_expert_kv,
                layer_start=lo,
                layer_end=hi,
                is_first_stage=(p == 0),
                is_last_stage=(p == P - 1),
                device=dev,
            )
            with torch.no_grad():
                if p == 0:
                    assert stg.vision_tower is not None and self.vision_tower is not None
                    assert stg.connector_proj is not None and self.connector_proj is not None
                    assert stg.state_proj is not None and self.state_proj is not None
                    stg._copy_prompt_ring_from(self, dev)
                    stg.vision_tower.load_state_dict(self.vision_tower.state_dict())
                    stg.connector_proj.load_state_dict(self.connector_proj.state_dict())
                    stg.state_proj.load_state_dict(self.state_proj.state_dict())
                    stg.img_start_emb.copy_(self.img_start_emb.to(dev))
                    stg.img_end_emb.copy_(self.img_end_emb.to(dev))
                    stg._embed_weight_cpu = self._embed_weight_cpu
                    stg._checkpoint_dir = self._checkpoint_dir
                    stg._tokenizer = self._tokenizer
                for idx_local in range(hi - lo):
                    stg.layers[idx_local].load_state_dict(self.layers[lo + idx_local].state_dict())
                if p == P - 1 and stg.final_norm is not None and self.final_norm is not None:
                    stg.final_norm.load_state_dict(self.final_norm.state_dict())
            stages.append(stg)
        return stages


SmolVLASlowBackbone = SmolVLASlowStage


class SmolVLAExpertLayer(nn.Module):
    def __init__(
        self,
        cfg: SmolVLAConfig,
        *,
        is_joint_attn: bool,
        use_fp8: bool,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.is_joint_attn = is_joint_attn
        self.q_dim = self.num_heads * self.head_dim
        self.kv_dim = self.num_kv_heads * self.head_dim

        self.input_layernorm = RMSNorm(cfg.expert_width, eps=1e-5, device=device)
        if is_joint_attn:
            self.qkv_proj = FP8Linear(
                cfg.expert_width, self.q_dim + 2 * self.kv_dim, use_fp8=use_fp8, device=device
            )
            self.q_proj = None
        else:
            self.qkv_proj = None
            self.q_proj = FP8Linear(cfg.expert_width, self.q_dim, use_fp8=use_fp8, device=device)
        self.o_proj = FP8Linear(self.q_dim, cfg.expert_width, use_fp8=use_fp8, device=device)

        self.post_attention_layernorm = RMSNorm(cfg.expert_width, eps=1e-5, device=device)
        self.gate_up_proj = FP8Linear(
            cfg.expert_width, 2 * cfg.expert_mlp_dim, use_fp8=use_fp8, device=device
        )
        self.down_proj = FP8Linear(cfg.expert_mlp_dim, cfg.expert_width, use_fp8=use_fp8, device=device)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("input_layernorm", self.input_layernorm)
        binder.sub("post_attention_layernorm", self.post_attention_layernorm)
        if self.is_joint_attn:
            assert self.qkv_proj is not None
            binder.fused_linear(
                ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
                self.qkv_proj,
                (self.q_dim, self.kv_dim, self.kv_dim),
            )
        else:
            assert self.q_proj is not None
            binder.sub("self_attn.q_proj", self.q_proj)
        binder.sub("self_attn.o_proj", self.o_proj)
        mlp_dim = self.down_proj.in_features
        binder.fused_linear(("mlp.gate_proj", "mlp.up_proj"), self.gate_up_proj, (mlp_dim, mlp_dim))
        binder.sub("mlp.down_proj", self.down_proj)

    def forward(
        self,
        x: torch.Tensor,
        joint_cos: torch.Tensor,
        joint_sin: torch.Tensor,
        zero_cos: torch.Tensor,
        zero_sin: torch.Tensor,
        state: SemanticStateView,
        layer_idx: int,
    ) -> torch.Tensor:
        B, Q_len, _ = x.shape
        h = self.input_layernorm(x)

        if self.is_joint_attn:
            assert self.qkv_proj is not None
            qkv = self.qkv_proj(h)
            q, k_suf, v_suf = qkv.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
            q = apply_rope_cos_sin(q.view(B, Q_len, self.num_heads, self.head_dim), joint_cos, joint_sin)
            k_suf = apply_rope_cos_sin(k_suf.view(B, Q_len, self.num_kv_heads, self.head_dim), joint_cos, joint_sin)
            v_suf = v_suf.view(B, Q_len, self.num_kv_heads, self.head_dim)
            out_pre, lse_pre = state.cross_attend(q, layer_idx, return_lse=True)  # type: ignore[misc]
            attn_out = merge_suffix_self_attention(q, k_suf, v_suf, out_pre, lse_pre, causal=True)
        else:
            assert self.q_proj is not None
            q = apply_rope_cos_sin(self.q_proj(h).view(B, Q_len, self.num_heads, self.head_dim), zero_cos, zero_sin)
            attn_out = state.cross_attend(q, layer_idx)  # type: ignore[assignment]

        x = x + self.o_proj(attn_out.reshape(B, Q_len, self.q_dim))
        h2 = self.post_attention_layernorm(x)
        gate, up = self.gate_up_proj(h2).chunk(2, dim=-1)
        return x + self.down_proj(F.silu(gate) * up)


class SmolVLAFastHead(FlowFastHead):
    """System-1 SmolLM2 flow-matching action head for SmolVLA.

    Robot state is projected into the System-2 prefix via ``set_state()``;
    ``fast_obs`` has shape ``(chunk_size, max_action_dim)`` supplying the initial flow noise.
    """

    fast_obs_is_noise: bool = True

    def __init__(
        self,
        cfg: SmolVLAConfig,
        *,
        device: Union[str, torch.device] = "cuda:0",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.cfg = cfg
        self.action_dim = cfg.action_dim
        self.chunk_size = cfg.chunk_size
        self.obs_shape = (cfg.chunk_size, cfg.max_action_dim)
        self.max_q_len = max(64, cfg.chunk_size)
        self.max_q_heads = cfg.num_heads
        self.rtc_conditioning_supported = bool(cfg.rtc_conditioning_supported)
        self.num_flow_steps = cfg.num_inference_steps
        self.flow_noise_at_one = True

        validate_fast_precision(cfg.fast_precision)
        use_fp8 = cfg.fast_precision == "fp8"
        self.action_in_proj = nn.Linear(
            cfg.max_action_dim, cfg.expert_width, bias=True, device=dev, dtype=torch.bfloat16
        )
        self.action_time_mlp_in = nn.Linear(
            cfg.expert_width * 2, cfg.expert_width, bias=True, device=dev, dtype=torch.bfloat16
        )
        self.action_time_mlp_out = nn.Linear(
            cfg.expert_width, cfg.expert_width, bias=True, device=dev, dtype=torch.bfloat16
        )
        self.layers = nn.ModuleList(
            [
                SmolVLAExpertLayer(cfg, is_joint_attn=(idx % 2 == 0), use_fp8=use_fp8, device=dev)
                for idx in range(cfg.num_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.expert_width, eps=1e-5, device=dev)
        self.action_out_proj = nn.Linear(
            cfg.expert_width, cfg.max_action_dim, bias=True, device=dev, dtype=torch.bfloat16
        )

        self.register_buffer("suffix_offsets", torch.arange(cfg.chunk_size, dtype=torch.int64, device=dev))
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
        ).to(torch.bfloat16)
        self.register_buffer("step_sin_embs", sin_embs)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("model.action_in_proj", self.action_in_proj)
        binder.sub("model.action_time_mlp_in", self.action_time_mlp_in)
        binder.sub("model.action_time_mlp_out", self.action_time_mlp_out)
        binder.sub("model.action_out_proj", self.action_out_proj)
        e_root = "model.vlm_with_expert.lm_expert"
        for idx, layer in enumerate(self.layers):
            binder.sub(f"{e_root}.layers.{idx}", layer)
        binder.sub(f"{e_root}.norm", self.final_norm)

    def validate_channel(self, channel: TemporalChannel) -> None:
        if channel.mode != "kv":
            raise ValueError(f"SmolVLAFastHead requires TemporalChannel(mode='kv'), got '{channel.mode}'")
        if (
            channel.layers != self.cfg.num_layers
            or channel.num_kv_heads != self.cfg.num_kv_heads
            or channel.head_dim != self.cfg.head_dim
        ):
            raise ValueError(
                f"SmolVLAFastHead expects KV channel (layers={self.cfg.num_layers}, "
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
        eff_seq = (
            max(1, min(int(sample_seq_len), channel.max_seq_len))
            if sample_seq_len is not None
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
            k_pool=tsc.k_pool, v_pool=tsc.v_pool, page_timestamps=tsc.page_timestamps,
            splitk_partial_out=tsc.splitk_partial_out(0), splitk_partial_lse=tsc.splitk_partial_lse(0),
            page_table=torch.tensor(pt_rows, dtype=torch.int32, device=device),
            seq_lens=torch.full((B,), eff_seq, dtype=torch.int32, device=device),
            t_now_ns=torch.full((B,), 100_000_000, dtype=torch.int64, device=device),
            relative_time_rope=channel.relative_time_rope, max_seq_len=channel.max_seq_len, mode="kv",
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
                        dtype=torch.bfloat16, device=device,
                    ) * 0.5
                    v = torch.randn_like(k)
                tsc.write_single_stream_kv(b, k, v, 100_000_000, False)
            dummy_obs = torch.randn(
                (B, self.chunk_size, self.cfg.max_action_dim), dtype=torch.bfloat16, device=device
            )
            empty_pref = torch.zeros((B, 0, self.action_dim), dtype=torch.bfloat16, device=device)
            self.forward(dummy_obs, view, empty_pref)
            if p_len > 0:
                rtc_pref = torch.randn((B, p_len, self.action_dim), dtype=torch.bfloat16, device=device) * 0.3
                self.forward(dummy_obs, view, rtc_pref)

        calibrate_fp8_submodules(self, _cal_pass)

    def _step_velocity(
        self,
        x_t: torch.Tensor,
        step_idx: int,
        joint_cos: torch.Tensor,
        joint_sin: torch.Tensor,
        zero_cos: torch.Tensor,
        zero_sin: torch.Tensor,
        state: SemanticStateView,
    ) -> torch.Tensor:
        act_emb = self.action_in_proj(x_t.to(torch.bfloat16))
        t_exp = self.step_sin_embs[step_idx].view(1, 1, -1).expand_as(act_emb)
        h = self.action_time_mlp_out(F.silu(self.action_time_mlp_in(torch.cat([act_emb, t_exp], dim=-1))))

        for idx, layer in enumerate(self.layers):
            h = layer(h, joint_cos, joint_sin, zero_cos, zero_sin, state, idx)
        h = self.final_norm(h)
        return self.action_out_proj(h).float()

    def prepare_flow_velocity(
        self,
        fast_obs: torch.Tensor,
        state: SemanticStateView,
    ) -> Callable[[torch.Tensor, int], torch.Tensor]:
        del fast_obs
        joint_pos_ids = state.seq_lens.to(torch.int64).unsqueeze(1) + self.suffix_offsets.unsqueeze(0)
        joint_cos, joint_sin = build_rope_1d_cos_sin(joint_pos_ids, self.cfg.head_dim)
        zero_cos, zero_sin = build_rope_1d_cos_sin(self.suffix_offsets, self.cfg.head_dim)
        return lambda x_t, step: self._step_velocity(
            x_t, step, joint_cos, joint_sin, zero_cos, zero_sin, state
        )


def build_smolvla(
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
        proc = SmolVLAProcessor.from_checkpoint(config, checkpoint_dir, embodiment_tag=str(embodiment_tag))
        if "action_dim" not in model_kwargs and proc.out_action_dim is not None:
            model_kwargs["action_dim"] = proc.out_action_dim
    tok_repo = str(model_kwargs.get("tokenizer_repo", _SMOLVLM_TOKENIZER_REPO))
    if prompt is not None and "prompt_len" not in model_kwargs:
        if isinstance(prompt, str):
            tok = load_hf_tokenizer(tok_repo, checkpoint_dir=checkpoint_dir)
            req_len = len(tok.encode(prompt).ids)
        elif isinstance(prompt, torch.Tensor) and prompt.is_floating_point():
            req_len = int(prompt.size(-2))
        else:
            seq = prompt.flatten().tolist() if isinstance(prompt, torch.Tensor) else list(prompt)
            req_len = len(seq)
        model_kwargs["prompt_len"] = max(SmolVLAConfig.prompt_len, req_len)

    cfg = SmolVLAConfig.from_dict(config, fast_precision=fast_precision, **model_kwargs)
    return build_dual_system(
        num_slow_layers=cfg.num_layers,
        make_slow_stage=lambda lo, hi, is_first, is_last, dev: SmolVLASlowStage(
            cfg,
            preproject_expert_kv=True,
            layer_start=lo,
            layer_end=hi,
            is_first_stage=is_first,
            is_last_stage=is_last,
            device=dev,
        ),
        make_fast_head=lambda dev, _init_w: SmolVLAFastHead(cfg, device=dev),
        checkpoint_dir=checkpoint_dir,
        weights=weights,
        strict_weights=strict_weights,
        slow_devices=slow_devices,
        fast_devices=fast_devices,
        fast_precision=fast_precision,
        prompt=prompt,
        calibration_obs=calibration_obs,
        model_name="SmolVLA",
        ignore_weight_keys=("model.vlm_with_expert.vlm.lm_head.weight",),
    )
