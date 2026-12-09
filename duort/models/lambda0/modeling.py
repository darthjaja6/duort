"""Native DuoRT dual-system implementation for OpenLambda Lambda0 (Qwen3.5 + LayerwiseActionExpert)."""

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
from ..hub import WeightBinder, load_hf_tokenizer
from ..layers import (
    FP8Linear,
    GemmaRMSNorm,
    Qwen3VLVisionTower,
    Qwen3_5DecoderLayer,
    build_qwen3_5_mrope_cos_sin,
    calibrate_fp8_submodules,
)
from .config import Lambda0Config, Lambda0DatasetNormalizer, discretize_lambda0_state_text

_BASE128 = 128


def _compute_qwen3_5_prompt_mrope(
    token_ids: Sequence[int],
    *,
    image_token_id: int,
    image_grids_hw: Sequence[Tuple[int, int]],
    padded_len: int,
) -> Tuple[torch.Tensor, int]:
    """Computes Qwen3.5 3D MRoPE ``[3, padded_len]`` and ``natural_next_pos`` for right-padded IDs."""
    pos = torch.zeros((3, padded_len), dtype=torch.long)
    valid_len = len(token_ids)
    i = 0
    st_idx = 0
    img_idx = 0
    while i < valid_len:
        if token_ids[i] == image_token_id and img_idx < len(image_grids_hw):
            mh, mw = image_grids_hw[img_idx]
            n_vis = mh * mw
            end_i = min(i + n_vis, valid_len)
            actual = end_i - i
            h_grid = torch.arange(mh, dtype=torch.long).unsqueeze(1).expand(mh, mw).reshape(-1)[:actual]
            w_grid = torch.arange(mw, dtype=torch.long).unsqueeze(0).expand(mh, mw).reshape(-1)[:actual]
            pos[0, i:end_i] = st_idx
            pos[1, i:end_i] = st_idx + h_grid
            pos[2, i:end_i] = st_idx + w_grid
            st_idx += max(1, mh, mw)
            img_idx += 1
            i = end_i
        else:
            start_i = i
            while i < valid_len and not (token_ids[i] == image_token_id and img_idx < len(image_grids_hw)):
                i += 1
            span = i - start_i
            arange_span = torch.arange(span, dtype=torch.long) + st_idx
            pos[:, start_i:i] = arange_span.unsqueeze(0)
            st_idx += span
    if valid_len < padded_len:
        tail = torch.arange(padded_len - valid_len, dtype=torch.long) + st_idx
        pos[:, valid_len:] = tail.unsqueeze(0)
    return pos, int(st_idx)


def _pack_base128_pos_rows(pos_3d: torch.Tensor, hidden_dim: int) -> torch.Tensor:
    """Packs ``[3, B, M]`` non-negative integers (< 16384) losslessly into ``[B, 6, hidden_dim]`` bf16."""
    _, bsz, seq_m = pos_3d.shape
    if seq_m > hidden_dim:
        raise ValueError(f"Sequence length {seq_m} exceeds hidden_dim ({hidden_dim}) row capacity")
    rows = torch.zeros((bsz, 6, hidden_dim), dtype=torch.bfloat16, device=pos_3d.device)
    hi = torch.div(pos_3d, _BASE128, rounding_mode="floor").to(dtype=torch.bfloat16)
    lo = (pos_3d % _BASE128).to(dtype=torch.bfloat16)
    for axis in range(3):
        rows[:, 2 * axis, :seq_m] = hi[axis]
        rows[:, 2 * axis + 1, :seq_m] = lo[axis]
    return rows


def _unpack_base128_pos_rows(rows: torch.Tensor, seq_m: int) -> torch.Tensor:
    """Unpacks ``[B, 6, hidden_dim]`` bf16 metadata rows back to exact ``[3, B, M]`` int64 positions."""
    pos_axes = []
    for axis in range(3):
        hi = rows[:, 2 * axis, :seq_m].to(dtype=torch.long)
        lo = rows[:, 2 * axis + 1, :seq_m].to(dtype=torch.long)
        pos_axes.append(hi * _BASE128 + lo)
    return torch.stack(pos_axes, dim=0)


def _pack_lambda0_prompt_slot(
    emb: torch.Tensor,
    valid_mask: torch.Tensor,
    img_pos: torch.Tensor,
    pos_3d_1sample: torch.Tensor,
    hidden_dim: int,
) -> torch.Tensor:
    """Packs ``[M, D]`` prompt embeddings and metadata into a single ``[M + 9, D]`` bf16 slot tensor."""
    seq_m = emb.size(0)
    n_vis = img_pos.numel()
    meta = torch.zeros((9, hidden_dim), dtype=torch.bfloat16, device=emb.device)
    meta[0, :seq_m] = valid_mask.to(dtype=torch.bfloat16)
    meta[1, :n_vis] = torch.div(img_pos, _BASE128, rounding_mode="floor").to(dtype=torch.bfloat16)
    meta[2, :n_vis] = (img_pos % _BASE128).to(dtype=torch.bfloat16)
    meta[3:9] = _pack_base128_pos_rows(pos_3d_1sample.unsqueeze(1), hidden_dim).squeeze(0)
    return torch.cat([emb.to(dtype=torch.bfloat16), meta], dim=0)


def _load_qwen3_5_tokenizer(checkpoint_dir: Optional[Path], fallback_repo: str) -> Any:
    tok_dir = (
        checkpoint_dir
        if (checkpoint_dir is not None and (checkpoint_dir / "tokenizer.json").is_file())
        else None
    )
    tok = load_hf_tokenizer(fallback_repo, checkpoint_dir=tok_dir)
    if hasattr(tok, "no_padding"):
        tok.no_padding()
    return tok


class Lambda0SlowStage(SlowBackbone):
    """System-2 Qwen3.5 VLM backbone publishing all 24 layer states + auxiliary camera tokens."""

    def __init__(
        self,
        cfg: Lambda0Config,
        *,
        checkpoint_dir: Optional[Path] = None,
        layer_start: int = 0,
        layer_end: Optional[int] = None,
        is_first_stage: bool = True,
        is_last_stage: bool = True,
        device: Union[str, torch.device] = "cuda:0",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.cfg = cfg
        self.checkpoint_dir = checkpoint_dir
        self.layer_start = int(layer_start)
        self.layer_end = cfg.num_layers if layer_end is None else int(layer_end)
        self.is_first_stage = bool(is_first_stage)
        self.is_last_stage = bool(is_last_stage)

        self.channel = TemporalChannel(
            hidden_dim=cfg.vlm_hidden_size,
            seq_len=cfg.channel_seq_len,
            mode="hidden",
            spatial_rope=False,
            relative_time_rope=False,
        )
        self.obs_shape = (cfg.num_cameras, 3, cfg.image_size[0], cfg.image_size[1])

        if self.is_first_stage:
            self.vision_tower: Optional[Qwen3VLVisionTower] = Qwen3VLVisionTower(
                hidden_size=cfg.vision_width,
                out_hidden_size=cfg.vlm_hidden_size,
                intermediate_size=cfg.vision_mlp_dim,
                num_layers=cfg.vision_layers,
                num_heads=cfg.vision_heads,
                image_size=cfg.image_size,
                patch_size=cfg.patch_size,
                spatial_merge_size=cfg.spatial_merge_size,
                temporal_patch_size=cfg.temporal_patch_size,
                num_position_embeddings=cfg.num_vision_pos_embeds,
                deepstack_visual_indexes=(),
                device=dev,
            )
            self._init_prompt_ring(
                cfg.main_seq_len + 9,
                cfg.vlm_hidden_size,
                cfg.channel_seq_len,
                dev,
                state_dim=max(1, cfg.proprio_dim),
            )
            init_emb = torch.zeros((cfg.main_seq_len, cfg.vlm_hidden_size), dtype=torch.bfloat16, device=dev)
            init_valid = torch.ones((cfg.main_seq_len,), dtype=torch.bool, device=dev)
            init_img = torch.arange(4, 4 + cfg.tokens_per_camera, dtype=torch.long, device=dev)
            init_pos = torch.arange(cfg.main_seq_len, dtype=torch.long, device=dev).unsqueeze(0).expand(3, -1)
            default_slot = _pack_lambda0_prompt_slot(init_emb, init_valid, init_img, init_pos, cfg.vlm_hidden_size)
            self.lang_embeds.copy_(default_slot.unsqueeze(0).expand_as(self.lang_embeds))
        else:
            self.vision_tower = None

        self.layers = nn.ModuleList(
            [
                mark_sliceable(
                    Qwen3_5DecoderLayer(
                        layer_type=cfg.layer_types[idx],
                        hidden_size=cfg.vlm_hidden_size,
                        intermediate_size=cfg.vlm_intermediate_size,
                        num_heads=cfg.vlm_num_heads,
                        num_kv_heads=cfg.vlm_num_kv_heads,
                        head_dim=cfg.vlm_head_dim,
                        linear_num_k_heads=cfg.linear_num_k_heads,
                        linear_num_v_heads=cfg.linear_num_v_heads,
                        linear_head_k_dim=cfg.linear_head_k_dim,
                        linear_head_v_dim=cfg.linear_head_v_dim,
                        linear_conv_kernel_dim=cfg.linear_conv_kernel_dim,
                        rms_norm_eps=cfg.rms_norm_eps,
                        attention_bias=False,
                        device=dev,
                    )
                )
                for idx in range(self.layer_start, self.layer_end)
            ]
        )
        self.final_norm: Optional[GemmaRMSNorm] = (
            GemmaRMSNorm(cfg.vlm_hidden_size, eps=cfg.rms_norm_eps, device=dev)
            if self.is_last_stage
            else None
        )
        self._embed_weight_cpu: Optional[torch.Tensor] = None
        self._tokenizer: Any = None
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        if self.is_first_stage:
            assert self.vision_tower is not None
            binder.cpu_tensor(
                "vlm.language_model.embed_tokens.weight",
                lambda w: setattr(self, "_embed_weight_cpu", w),
                dtype=torch.bfloat16,
                expected_dim1=self.cfg.vlm_hidden_size,
                aliases=("model.language_model.embed_tokens.weight", "vlm.lm_head.weight"),
            )
            binder.sub("vlm.visual", self.vision_tower)
        for local_i, layer in enumerate(self.layers):
            idx = self.layer_start + local_i
            binder.sub(f"vlm.language_model.layers.{idx}", layer)
        if self.is_last_stage:
            assert self.final_norm is not None
            binder.sub("vlm.language_model.norm", self.final_norm)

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
            raise RuntimeError("split_pipeline requires an unsplit Lambda0SlowStage")
        total_layers = len(self.layers)
        if p_count > total_layers:
            raise ValueError(f"Cannot split {total_layers} Qwen3.5 layers across {p_count} stages")

        stages: List[nn.Module] = []
        for p in range(p_count):
            lo = (p * total_layers) // p_count
            hi = ((p + 1) * total_layers) // p_count
            dp = stage_devices[p]
            dev = torch.device(f"cuda:{dp}") if isinstance(dp, int) else torch.device(dp)
            stg = Lambda0SlowStage(
                self.cfg,
                checkpoint_dir=self.checkpoint_dir,
                layer_start=lo,
                layer_end=hi,
                is_first_stage=(p == 0),
                is_last_stage=(p == p_count - 1),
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

    def _encode_prompt_tokens(
        self,
        prompt: Union[str, Sequence[int], torch.Tensor],
        *,
        state: Optional[torch.Tensor],
    ) -> Tuple[List[int], torch.Tensor]:
        if state is not None:
            st_f32 = state.detach().to(dtype=torch.float32, device="cpu").flatten()
            if st_f32.numel() < self.cfg.proprio_dim:
                st_f32 = F.pad(st_f32, (0, self.cfg.proprio_dim - st_f32.numel()), value=0.0)
            elif self.cfg.proprio_dim > 0:
                st_f32 = st_f32[: self.cfg.proprio_dim].clone()
            else:
                st_f32 = torch.zeros((1,), dtype=torch.float32)
        else:
            st_f32 = torch.zeros((max(1, self.cfg.proprio_dim),), dtype=torch.float32)

        if isinstance(prompt, torch.Tensor):
            return [int(v) for v in prompt.flatten().tolist()], st_f32
        if not isinstance(prompt, str):
            return [int(v) for v in prompt], st_f32

        text_body = prompt
        if self.cfg.state_conditioning_mode == "discrete_vlm":
            text_body = discretize_lambda0_state_text(
                prompt,
                st_f32[: self.cfg.proprio_dim],
                num_bins=self.cfg.state_discrete_bins,
            )

        if self._tokenizer is None:
            self._tokenizer = _load_qwen3_5_tokenizer(
                self.checkpoint_dir, self.cfg.base_model_name_or_path
            )

        n_vis = self.cfg.tokens_per_camera
        img_pads = "<|image_pad|>" * n_vis
        chat = f"<|im_start|>user\n<|vision_start|>{img_pads}<|vision_end|>{text_body}<|im_end|>\n"
        ids = [int(t) for t in self._tokenizer.encode(chat, add_special_tokens=False).ids]
        return ids, st_f32

    @torch.no_grad()
    def set_prompt(
        self,
        prompt: Union[str, Sequence[int], torch.Tensor],
        *,
        stream_id: Optional[int] = None,
        busy_rows: Tuple[int, int] = (-1, -1),
        state: Optional[torch.Tensor] = None,
    ) -> None:
        if not self.is_first_stage:
            return
        main_cap = self.cfg.main_seq_len
        n_vis = self.cfg.tokens_per_camera
        hid_d = self.cfg.vlm_hidden_size

        if isinstance(prompt, torch.Tensor) and prompt.is_floating_point():
            emb_in = prompt.detach().cpu()
            emb_in = emb_in.squeeze(0) if emb_in.ndim == 3 and emb_in.size(0) == 1 else emb_in
            if emb_in.ndim != 2 or emb_in.size(1) != hid_d:
                raise ValueError(
                    f"Floating-point Lambda0 prompt must have shape [L, {hid_d}], "
                    f"got {tuple(prompt.shape)}"
                )
            valid_len = int(emb_in.size(0))
            if valid_len < 4 + n_vis or valid_len > main_cap:
                raise ValueError(
                    f"Floating-point Lambda0 prompt length ({valid_len}) must lie in [{4 + n_vis}, {main_cap}]"
                )
            emb = emb_in.to(dtype=torch.bfloat16)
            if valid_len < main_cap:
                emb = F.pad(emb, (0, 0, 0, main_cap - valid_len), value=0.0)
            img_pos = torch.arange(4, 4 + n_vis, dtype=torch.long)
            valid_mask = torch.arange(main_cap) < valid_len
            synth_ids = [1] * 4 + [self.cfg.image_token_id] * n_vis + [1] * (valid_len - 4 - n_vis)
            pos_3d, _ = _compute_qwen3_5_prompt_mrope(
                synth_ids,
                image_token_id=self.cfg.image_token_id,
                image_grids_hw=[self.cfg.merged_grid_hw],
                padded_len=main_cap,
            )
            packed_slot = _pack_lambda0_prompt_slot(emb, valid_mask, img_pos, pos_3d, hid_d)
            self._write_prompt_slot(packed_slot, self.cfg.channel_seq_len, stream_id, busy_rows)
            return

        if self._embed_weight_cpu is None:
            raise RuntimeError("Cannot encode Lambda0 prompts before loading VLM token embeddings")

        eff_state = state
        if eff_state is None and stream_id is not None and self.slot_states is not None:
            _prev_len, prev_row = self.get_stream_prompt_meta(int(stream_id))
            eff_state = self.slot_states[prev_row].detach().to(dtype=torch.float32, device="cpu")

        ids, st_cpu = self._encode_prompt_tokens(prompt, state=eff_state)
        if len(ids) < 1:
            raise ValueError("Lambda0 prompt token sequence must be non-empty")
        if len(ids) > main_cap:
            raise ValueError(
                f"Lambda0 prompt token length ({len(ids)}) exceeds main_seq_len ({main_cap}); "
                "increase prompt_len or shorten instruction"
            )

        valid_len = len(ids)
        vocab_n = int(self._embed_weight_cpu.size(0))
        bad_tok = next((tid for tid in ids if tid < 0 or tid >= vocab_n), None)
        if bad_tok is not None:
            raise ValueError(f"Lambda0 prompt token ID {bad_tok} out of vocabulary range [0, {vocab_n})")
        pad_id = int(self.cfg.pad_token_id)
        if not (0 <= pad_id < vocab_n):
            raise ValueError(f"Lambda0 pad_token_id {pad_id} out of vocabulary range [0, {vocab_n})")

        found_img = [idx for idx, tid in enumerate(ids) if tid == self.cfg.image_token_id]
        if len(found_img) >= n_vis:
            img_pos = torch.tensor(found_img[:n_vis], dtype=torch.long)
            pos_3d, _ = _compute_qwen3_5_prompt_mrope(
                ids,
                image_token_id=self.cfg.image_token_id,
                image_grids_hw=[self.cfg.merged_grid_hw],
                padded_len=main_cap,
            )
        else:
            if valid_len < n_vis:
                raise ValueError(
                    f"Custom Lambda0 token prompt length ({valid_len}) must be >= tokens_per_camera ({n_vis})"
                )
            img_pos = torch.arange(0, n_vis, dtype=torch.long)
            pos_3d = torch.arange(main_cap, dtype=torch.long).unsqueeze(0).expand(3, -1).clone()

        padded_ids = ids + [pad_id] * (main_cap - valid_len)
        emb_cpu = F.embedding(torch.tensor(padded_ids, dtype=torch.long), self._embed_weight_cpu)
        valid_mask = torch.arange(main_cap) < valid_len
        packed_slot = _pack_lambda0_prompt_slot(emb_cpu, valid_mask, img_pos, pos_3d, hid_d)

        self._write_prompt_slot(
            packed_slot,
            self.cfg.channel_seq_len,
            stream_id,
            busy_rows,
            state=st_cpu if state is not None else None,
        )

    def forward(self, obs_or_packed: torch.Tensor, ctx: SlowCaptureContext) -> torch.Tensor:
        bsz = obs_or_packed.size(0)
        dev = obs_or_packed.device
        probe_mode = bool(ctx._probe_mode)
        seq_m = self.cfg.main_seq_len
        aux_m = self.cfg.aux_seq_len
        hid_d = self.cfg.vlm_hidden_size

        if self.is_first_stage:
            assert self.vision_tower is not None
            slot_ids = self._resolve_prompt_slot_ids(bsz, dev, ctx)
            if ctx.seq_lens is None and not probe_mode:
                ctx.seq_lens = self.stream_seq_lens_gpu.index_select(0, slot_ids)

            obs_f = (
                obs_or_packed.to(dtype=torch.bfloat16) * (1.0 / 255.0)
                if obs_or_packed.dtype == torch.uint8
                else obs_or_packed.to(dtype=torch.bfloat16)
            )
            vis_feats, _ = self.vision_tower(obs_f.clamp(0.0, 1.0))

            slot_data = self.lang_embeds.index_select(0, slot_ids)
            x = slot_data[:, :seq_m].clone()
            slot_meta = slot_data[:, seq_m : seq_m + 9]
            main_valid = slot_meta[:, 0, :seq_m] > 0.5
            n_vis = self.cfg.tokens_per_camera
            img_pos = (
                slot_meta[:, 1, :n_vis].to(dtype=torch.long) * _BASE128
                + slot_meta[:, 2, :n_vis].to(dtype=torch.long)
            )
            img_idx = img_pos.unsqueeze(-1).expand(-1, -1, hid_d)
            x.scatter_(1, img_idx, vis_feats[:, 0].to(dtype=x.dtype))
            pos_3d = _unpack_base128_pos_rows(slot_meta[:, 3:9], seq_m)

            if aux_m > 0:
                aux_feats = vis_feats[:, 1:].reshape(bsz, aux_m, hid_d).to(dtype=torch.bfloat16)
                if obs_or_packed.dtype == torch.uint8:
                    cam_valid = torch.ones((bsz, self.cfg.num_cameras - 1), dtype=torch.bool, device=dev)
                else:
                    cam_valid = obs_or_packed[:, 1:, 0, 0, 0] >= -0.5
                aux_valid = cam_valid.repeat_interleave(self.cfg.tokens_per_camera, dim=1)
            else:
                aux_feats = x.new_zeros((bsz, 0, hid_d))
                aux_valid = torch.zeros((bsz, 0), dtype=torch.bool, device=dev)

            mask_row = x.new_zeros((bsz, 1, hid_d))
            mask_row[:, 0, :seq_m] = main_valid.to(dtype=torch.bfloat16)
            if aux_m > 0:
                mask_row[:, 0, seq_m : seq_m + aux_m] = aux_valid.to(dtype=torch.bfloat16)
            prev_layers = x.new_zeros((bsz, 0, hid_d))
            pos_rows = _pack_base128_pos_rows(pos_3d, hid_d) if not self.is_last_stage else None
        else:
            pre_len = self.layer_start * seq_m
            prev_layers = obs_or_packed[:, :pre_len]
            x = obs_or_packed[:, (self.layer_start - 1) * seq_m : pre_len]
            aux_feats = obs_or_packed[:, pre_len : pre_len + aux_m]
            mask_row = obs_or_packed[:, pre_len + aux_m : pre_len + aux_m + 1]
            pos_rows = obs_or_packed[:, pre_len + aux_m + 1 : pre_len + aux_m + 7]
            main_valid = mask_row[:, 0, :seq_m] > 0.5
            pos_3d = _unpack_base128_pos_rows(pos_rows, seq_m)

        rope_cos, rope_sin = build_qwen3_5_mrope_cos_sin(
            pos_3d,
            head_dim=self.cfg.vlm_head_dim,
            rope_theta=self.cfg.rope_theta,
            partial_rotary_factor=self.cfg.partial_rotary_factor,
            mrope_section=self.cfg.mrope_section,
        )

        collected: List[torch.Tensor] = [prev_layers] if prev_layers.size(1) > 0 else []
        for local_i, layer in enumerate(self.layers):
            abs_idx = self.layer_start + local_i
            x = layer(x, rope_cos, rope_sin, valid_mask=main_valid)
            layer_out = self.final_norm(x) if (self.is_last_stage and abs_idx == self.cfg.num_layers - 1 and self.final_norm is not None) else x
            collected.append(layer_out)

        if self.is_last_stage:
            packed = torch.cat([*collected, aux_feats, mask_row], dim=1)
            ctx.write_hidden_state(packed)
            return collected[-1]

        assert pos_rows is not None
        return torch.cat([*collected, aux_feats, mask_row, pos_rows], dim=1)


Lambda0SlowBackbone = Lambda0SlowStage


def _lambda0_timestep_embedding(timestep: torch.Tensor, dim: int) -> torch.Tensor:
    """Matches ``openlambda.models.heterogeneous_action_space.timestep_embedding``."""
    flat = timestep.reshape(-1).float()
    half = dim // 2
    if half == 0:
        return flat.new_zeros((flat.size(0), dim))
    exponent = -math.log(10000.0) * torch.arange(half, device=flat.device, dtype=torch.float32) / float(max(half - 1, 1))
    vals = flat.unsqueeze(1) * torch.exp(exponent).unsqueeze(0)
    emb = torch.cat((vals.cos(), vals.sin()), dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


class _Lambda0ExpertBlock(nn.Module):
    """Single LayerwiseExpertBlock running only on ``[soft_prompt || action]`` suffix tokens."""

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
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        mlp_hidden = int(hidden_size * mlp_ratio)

        self.attention_norm = nn.LayerNorm(hidden_size, device=device, dtype=torch.bfloat16)
        self.qkv = FP8Linear(hidden_size, hidden_size * 3, bias=True, use_fp8=use_fp8, device=device)
        self.output = FP8Linear(hidden_size, hidden_size, bias=True, use_fp8=use_fp8, device=device)
        self.mlp_norm = nn.LayerNorm(hidden_size, device=device, dtype=torch.bfloat16)
        self.mlp_fc1 = FP8Linear(hidden_size, mlp_hidden, bias=True, use_fp8=use_fp8, device=device)
        self.mlp_fc2 = FP8Linear(mlp_hidden, hidden_size, bias=True, use_fp8=use_fp8, device=device)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("attention_norm", self.attention_norm)
        binder.sub("attention.qkv", self.qkv)
        binder.sub("attention.output", self.output)
        binder.sub("mlp_norm", self.mlp_norm)
        binder.sub("mlp.0", self.mlp_fc1)
        binder.sub("mlp.2", self.mlp_fc2)

    def project_prefix_kv(self, prefix_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, pref_len, _ = prefix_tokens.shape
        qkv = self.qkv(self.attention_norm(prefix_tokens)).view(bsz, pref_len, 3, self.num_heads, self.head_dim)
        k = qkv[:, :, 1].transpose(1, 2).contiguous()
        v = qkv[:, :, 2].transpose(1, 2).contiguous()
        return k, v

    def forward_suffix(
        self,
        suffix_tokens: torch.Tensor,
        k_prefix: torch.Tensor,
        v_prefix: torch.Tensor,
        allowed_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, suf_len, _ = suffix_tokens.shape
        qkv = self.qkv(self.attention_norm(suffix_tokens)).view(bsz, suf_len, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = torch.cat([k_prefix, qkv[:, :, 1].transpose(1, 2)], dim=2)
        v = torch.cat([v_prefix, qkv[:, :, 2].transpose(1, 2)], dim=2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed_mask)
        attn_flat = attn.transpose(1, 2).reshape(bsz, suf_len, self.hidden_size)
        x = suffix_tokens + self.output(attn_flat)
        h = F.gelu(self.mlp_fc1(self.mlp_norm(x)), approximate="tanh")
        return x + self.mlp_fc2(h)


class Lambda0FastHead(FlowFastHead):
    """System-1 LayerwiseActionExpert + HeterogeneousActionSpace head with precomputed prefix KV."""

    def __init__(
        self,
        cfg: Lambda0Config,
        *,
        fast_precision: str = "bf16",
        init_random_weights: bool = False,
        device: Union[str, torch.device] = "cuda:0",
    ) -> None:
        del init_random_weights
        super().__init__()
        validate_fast_precision(fast_precision)
        dev = torch.device(device)
        self.cfg = cfg
        self.fast_precision = fast_precision
        use_fp8 = fast_precision == "fp8"

        self.model_num_actions = cfg.num_actions
        self.chunk_size = cfg.chunk_size
        self.action_dim = cfg.action_dim
        self.fast_obs_dim = max(1, cfg.proprio_dim)
        self.obs_shape = (self.fast_obs_dim,)
        self.fast_obs_is_noise = False
        self.num_flow_steps = cfg.num_inference_steps
        self.flow_noise_at_one = True
        self.flow_step_dtype = torch.float32
        self.rtc_conditioning_supported = bool(cfg.rtc_conditioning_supported)
        self.max_q_len = cfg.soft_prompt_length + cfg.num_actions
        self.max_q_heads = cfg.expert_num_heads

        hid = cfg.expert_hidden_size
        vlm_hid = cfg.vlm_hidden_size

        self.action_encoders = nn.ModuleDict(
            {
                str(spec.id): nn.Linear(
                    spec.action_dim + 2 * spec.proprio_dim + cfg.dim_time,
                    hid,
                    bias=True,
                    device=dev,
                    dtype=torch.bfloat16,
                )
                for spec in cfg.action_space_specs
            }
        )
        self.action_decoders = nn.ModuleDict(
            {
                str(spec.id): nn.Linear(
                    hid,
                    spec.action_dim,
                    bias=True,
                    device=dev,
                    dtype=torch.bfloat16,
                )
                for spec in cfg.action_space_specs
            }
        )

        self.context_norms = nn.ModuleList(
            [nn.LayerNorm(vlm_hid, device=dev, dtype=torch.bfloat16) for _ in range(cfg.num_layers)]
        )
        self.context_projection = FP8Linear(vlm_hid, hid, bias=True, use_fp8=use_fp8, device=dev)
        self.context_scales = nn.Parameter(
            torch.ones((cfg.num_layers,), dtype=torch.bfloat16, device=dev), requires_grad=False
        )
        self.auxiliary_norm = nn.LayerNorm(vlm_hid, device=dev, dtype=torch.bfloat16)
        self.auxiliary_projection = FP8Linear(vlm_hid, hid, bias=True, use_fp8=use_fp8, device=dev)

        self.embodiment_bias = nn.Embedding(cfg.num_domains, hid, device=dev, dtype=torch.bfloat16)
        if cfg.soft_prompt_length > 0:
            self.soft_prompt_hub: Optional[nn.Embedding] = nn.Embedding(
                cfg.num_domains,
                cfg.soft_prompt_length * hid,
                device=dev,
                dtype=torch.bfloat16,
            )
            self.prompt_position: Optional[nn.Parameter] = nn.Parameter(
                torch.zeros((1, cfg.soft_prompt_length, hid), dtype=torch.bfloat16, device=dev),
                requires_grad=False,
            )
        else:
            self.soft_prompt_hub = None
            self.register_parameter("prompt_position", None)

        self.action_position = nn.Parameter(
            torch.zeros((1, cfg.num_actions, hid), dtype=torch.bfloat16, device=dev),
            requires_grad=False,
        )
        self.token_type_embedding = nn.Embedding(4, hid, device=dev, dtype=torch.bfloat16)
        self.blocks = nn.ModuleList(
            [
                _Lambda0ExpertBlock(
                    hid,
                    cfg.expert_num_heads,
                    cfg.expert_mlp_ratio,
                    use_fp8=use_fp8,
                    device=dev,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.output_norm = nn.LayerNorm(hid, device=dev, dtype=torch.bfloat16)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(0)
        base_noise = torch.randn(
            (1, self.model_num_actions, self.action_dim), generator=gen, dtype=torch.float32
        ).to(dev)
        self.register_buffer("base_noise", base_noise, persistent=False)
        self.register_buffer(
            "active_embodiment_id",
            torch.tensor([cfg.embodiment_id], dtype=torch.long, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "rtc_ext_prefix",
            torch.zeros((1, self.model_num_actions, self.action_dim), dtype=torch.float32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "rtc_ext_len",
            torch.zeros((1,), dtype=torch.int32, device=dev),
            persistent=False,
        )
        self.requires_grad_(False)

    def validate_channel(self, channel: TemporalChannel) -> None:
        if channel.mode != "hidden":
            raise ValueError(f"Lambda0FastHead requires TemporalChannel(mode='hidden'), got {channel.mode!r}")
        if channel.feature_dim != self.cfg.vlm_hidden_size:
            raise ValueError(
                f"Lambda0FastHead expects hidden_dim={self.cfg.vlm_hidden_size}, got {channel.feature_dim}"
            )
        if channel.max_seq_len != self.cfg.channel_seq_len:
            raise ValueError(
                f"Lambda0FastHead expects seq_len={self.cfg.channel_seq_len}, got {channel.max_seq_len}"
            )

    def bind_weights(self, binder: WeightBinder) -> None:
        for sid, enc in self.action_encoders.items():
            binder.sub(f"action_space.action_encoders.{sid}", enc)
        for sid, dec in self.action_decoders.items():
            binder.sub(f"action_space.action_decoders.{sid}", dec)
        for idx, cnorm in enumerate(self.context_norms):
            binder.sub(f"action_expert.context_norms.{idx}", cnorm)
        binder.sub("action_expert.context_projection", self.context_projection)
        binder.param("action_expert.context_scales", self.context_scales)
        binder.sub("action_expert.auxiliary_norm", self.auxiliary_norm)
        binder.sub("action_expert.auxiliary_projection", self.auxiliary_projection)
        binder.sub("action_expert.embodiment_bias", self.embodiment_bias)
        if self.soft_prompt_hub is not None and self.prompt_position is not None:
            binder.sub("action_expert.soft_prompt_hub", self.soft_prompt_hub)
            binder.param("action_expert.prompt_position", self.prompt_position)
        binder.param("action_expert.action_position", self.action_position)
        binder.sub("action_expert.token_type_embedding", self.token_type_embedding)
        for idx, blk in enumerate(self.blocks):
            binder.sub(f"action_expert.blocks.{idx}", blk)
        binder.sub("action_expert.output_norm", self.output_norm)

    def _prepare_expert_context(
        self,
        fast_obs: torch.Tensor,
        packed_hidden: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        List[Tuple[torch.Tensor, torch.Tensor]],
        torch.Tensor,
    ]:
        bsz = fast_obs.size(0)
        dev = fast_obs.device
        seq_m = self.cfg.main_seq_len
        aux_m = self.cfg.aux_seq_len
        n_layers = self.cfg.num_layers
        p_soft = self.cfg.soft_prompt_length
        t_act = self.cfg.num_actions
        hid = self.cfg.expert_hidden_size

        layer_span = n_layers * seq_m
        vlm_layers = packed_hidden[:, :layer_span].view(bsz, n_layers, seq_m, self.cfg.vlm_hidden_size)
        aux_feats = packed_hidden[:, layer_span : layer_span + aux_m]
        mask_row = packed_hidden[:, layer_span + aux_m]

        ctx_mask = mask_row[:, :seq_m] > 0.5
        aux_mask = (
            mask_row[:, seq_m : seq_m + aux_m] > 0.5
            if aux_m > 0
            else torch.zeros((bsz, 0), dtype=torch.bool, device=dev)
        )

        tt_w = self.token_type_embedding.weight
        type_0 = tt_w[0].view(1, 1, hid)
        type_1 = tt_w[1].view(1, 1, hid)
        type_2 = tt_w[2].view(1, 1, hid)
        type_3 = tt_w[3].view(1, 1, hid)

        emb_bias = self.embodiment_bias(self.active_embodiment_id).view(1, 1, hid).expand(bsz, -1, -1)
        if self.soft_prompt_hub is not None and self.prompt_position is not None and p_soft > 0:
            init_prompt = (
                self.soft_prompt_hub(self.active_embodiment_id).view(1, p_soft, hid)
                + self.prompt_position
                + emb_bias
                + type_2
            ).expand(bsz, -1, -1)
        else:
            init_prompt = packed_hidden.new_zeros((bsz, 0, hid))

        if aux_m > 0:
            aux_tokens = self.auxiliary_projection(self.auxiliary_norm(aux_feats)) + type_1
        else:
            aux_tokens = packed_hidden.new_zeros((bsz, 0, hid))

        prefix_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for idx, blk in enumerate(self.blocks):
            ctx_tok = (
                self.context_projection(self.context_norms[idx](vlm_layers[:, idx]))
                * self.context_scales[idx]
                + type_0
            )
            pref = torch.cat([ctx_tok, aux_tokens], dim=1) if aux_m > 0 else ctx_tok
            prefix_kvs.append(blk.project_prefix_kv(pref))

        pref_len = seq_m + aux_m
        suf_len = p_soft + t_act
        tot_len = pref_len + suf_len
        structural_suf = torch.ones((suf_len, tot_len), dtype=torch.bool, device=dev)
        if p_soft > 0:
            structural_suf[:p_soft, pref_len + p_soft :] = False

        key_valid = torch.cat(
            [
                ctx_mask,
                aux_mask,
                torch.ones((bsz, suf_len), dtype=torch.bool, device=dev),
            ],
            dim=1,
        )
        allowed_suf = (structural_suf.unsqueeze(0) & key_valid.unsqueeze(1)).unsqueeze(1)

        prop_dim = self.cfg.proprio_dim
        if prop_dim > 0 and self.cfg.use_proprio and self.cfg.state_conditioning_mode == "continuous_action_expert":
            prop_vec = fast_obs[:, :prop_dim].to(dtype=torch.bfloat16)
            prop_mask_vec = torch.ones((bsz, prop_dim), dtype=torch.bfloat16, device=dev)
        else:
            prop_vec = torch.zeros((bsz, prop_dim), dtype=torch.bfloat16, device=dev)
            prop_mask_vec = torch.zeros((bsz, prop_dim), dtype=torch.bfloat16, device=dev)

        action_bias = self.action_position + emb_bias + type_3
        return prop_vec, prop_mask_vec, init_prompt, action_bias, prefix_kvs, allowed_suf

    def _step_velocity(
        self,
        x_t: torch.Tensor,
        step: int,
        prop_vec: torch.Tensor,
        prop_mask_vec: torch.Tensor,
        init_prompt: torch.Tensor,
        action_bias: torch.Tensor,
        prefix_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
        allowed_suf: torch.Tensor,
        *,
        prefix_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, horizon, _ = x_t.shape
        t_scalar = float(self.num_flow_steps - step) / float(self.num_flow_steps)
        t_mat = torch.full((bsz, horizon), t_scalar, dtype=torch.float32, device=x_t.device)
        if prefix_mask is not None:
            t_mat = t_mat.masked_fill(prefix_mask, 0.0)
        t_emb = _lambda0_timestep_embedding(t_mat, self.cfg.dim_time).view(
            bsz, horizon, self.cfg.dim_time
        ).to(dtype=torch.bfloat16)

        enc_parts = [x_t.to(dtype=torch.bfloat16)]
        if self.cfg.proprio_dim > 0:
            enc_parts.append(prop_vec.unsqueeze(1).expand(-1, horizon, -1))
            enc_parts.append(prop_mask_vec.unsqueeze(1).expand(-1, horizon, -1))
        enc_parts.append(t_emb)
        enc_in = torch.cat(enc_parts, dim=-1)

        sid_key = str(self.cfg.action_space_id)
        action_tokens = self.action_encoders[sid_key](enc_in) + action_bias
        p_soft = self.cfg.soft_prompt_length
        suffix = torch.cat([init_prompt, action_tokens], dim=1) if p_soft > 0 else action_tokens
        for idx, blk in enumerate(self.blocks):
            kp, vp = prefix_kvs[idx]
            suffix = blk.forward_suffix(suffix, kp, vp, allowed_suf)
        action_out = self.output_norm(suffix[:, p_soft:])
        return self.action_decoders[sid_key](action_out).to(dtype=torch.float32)

    def prepare_flow_velocity(
        self,
        fast_obs: torch.Tensor,
        state: SemanticStateView,
    ) -> Callable[[torch.Tensor, int], torch.Tensor]:
        packed_hidden, _ = state.read_hidden()
        prop_vec, prop_mask_vec, init_prompt, action_bias, prefix_kvs, allowed_suf = self._prepare_expert_context(
            fast_obs, packed_hidden
        )
        return lambda x_t, step: self._step_velocity(
            x_t,
            step,
            prop_vec,
            prop_mask_vec,
            init_prompt,
            action_bias,
            prefix_kvs,
            allowed_suf,
        )

    def integrate_flow(
        self,
        step_fn: Callable[[torch.Tensor, int], torch.Tensor],
        noise: torch.Tensor,
        state: Optional[SemanticStateView] = None,
        *,
        frozen_prefix: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        full_out = super().integrate_flow(step_fn, noise, state, frozen_prefix=frozen_prefix)
        return full_out[:, : self.chunk_size, : self.action_dim]

    def forward(
        self,
        fast_obs: torch.Tensor,
        state: SemanticStateView,
        frozen_prefix: torch.Tensor,
    ) -> torch.Tensor:
        if fast_obs.ndim < 1 or fast_obs.shape != (fast_obs.size(0), *self.obs_shape):
            raise ValueError(
                f"Lambda0FastHead expects fast_obs of shape {(fast_obs.size(0), *self.obs_shape)}, "
                f"got {tuple(fast_obs.shape)}"
            )
        bsz = fast_obs.size(0)
        packed_hidden, _ = state.read_hidden()
        prop_vec, prop_mask_vec, init_prompt, action_bias, prefix_kvs, allowed_suf = self._prepare_expert_context(
            fast_obs, packed_hidden
        )

        p_len = min(frozen_prefix.size(1), self.model_num_actions) if frozen_prefix is not None else 0
        steps_ar = torch.arange(self.model_num_actions, device=fast_obs.device).unsqueeze(0)
        ext_mask = steps_ar < self.rtc_ext_len.view(1, 1)
        ext_target = self.rtc_ext_prefix.expand(bsz, -1, -1)

        if p_len > 0:
            pref_f32 = frozen_prefix[:, :p_len, : self.action_dim].float()
            active_stream = (
                state.prefix_valid.view(bsz, 1)
                if state.prefix_valid is not None
                else torch.ones((bsz, 1), dtype=torch.bool, device=fast_obs.device)
            )
            ring_mask = active_stream & (steps_ar < p_len)
            padded_ring = (
                F.pad(pref_f32, (0, 0, 0, self.model_num_actions - p_len))
                if self.model_num_actions > p_len
                else pref_f32
            )
            prefix_mask = ring_mask | ext_mask
            prefix_target = torch.where(ring_mask.unsqueeze(-1), padded_ring, ext_target)
        else:
            prefix_mask = ext_mask.expand(bsz, -1)
            prefix_target = ext_target

        x_t = self.base_noise.expand(bsz, -1, -1).float().clone()
        x_t = torch.where(prefix_mask.unsqueeze(-1), prefix_target, x_t)

        dt = -1.0 / float(self.num_flow_steps)
        for step in range(self.num_flow_steps):
            v_t = self._step_velocity(
                x_t,
                step,
                prop_vec,
                prop_mask_vec,
                init_prompt,
                action_bias,
                prefix_kvs,
                allowed_suf,
                prefix_mask=prefix_mask,
            )
            x_t = x_t + dt * v_t
            x_t = torch.where(prefix_mask.unsqueeze(-1), prefix_target, x_t)

        return x_t[:, : self.chunk_size, : self.action_dim].to(dtype=torch.bfloat16)

    def calibrate_fp8(
        self,
        channel: TemporalChannel,
        device: torch.device,
        sample_hidden: Optional[torch.Tensor] = None,
        sample_seq_len: Optional[int] = None,
    ) -> None:
        del sample_seq_len
        if self.fast_precision != "fp8":
            return
        bsz = 2
        dummy_noise = self.base_noise.expand(bsz, -1, -1)
        p_len = min(8, max(0, self.chunk_size - 1)) if self.rtc_conditioning_supported else 0

        def _cal_pass() -> None:
            dummy_obs = torch.randn((bsz, self.fast_obs_dim), dtype=torch.bfloat16, device=device) * 0.2
            if sample_hidden is not None:
                reps = (bsz + sample_hidden.size(0) - 1) // sample_hidden.size(0)
                dummy_hid = sample_hidden.repeat(reps, 1, 1)[:bsz].to(device=device, dtype=torch.bfloat16).contiguous()
            else:
                dummy_hid = (
                    torch.randn((bsz, channel.max_seq_len, channel.feature_dim), dtype=torch.bfloat16, device=device)
                    * 0.5
                )
                dummy_hid[:, -1, :] = 1.0
            prop_vec, prop_mask_vec, init_prompt, action_bias, prefix_kvs, allowed_suf = self._prepare_expert_context(
                dummy_obs, dummy_hid
            )
            step_fn = lambda x_t, step: self._step_velocity(
                x_t,
                step,
                prop_vec,
                prop_mask_vec,
                init_prompt,
                action_bias,
                prefix_kvs,
                allowed_suf,
            )
            self.integrate_flow(step_fn, dummy_noise)
            if p_len > 0:
                rtc_pref = torch.randn((bsz, p_len, self.action_dim), dtype=torch.bfloat16, device=device) * 0.3
                self.integrate_flow(step_fn, dummy_noise, frozen_prefix=rtc_pref)

        calibrate_fp8_submodules(self, _cal_pass)


def build_lambda0(
    config: Dict[str, Any],
    checkpoint_dir: Optional[Path] = None,
    *,
    slow_devices: Sequence[Sequence[int]] = ((0,),),
    fast_devices: Sequence[int] = (0,),
    fast_precision: str = "bf16",
    prompt: Optional[Union[str, Sequence[int], torch.Tensor]] = None,
    calibration_obs: Optional[torch.Tensor] = None,
    weights: Optional[Mapping[str, torch.Tensor]] = None,
    strict_weights: bool = True,
    embodiment_tag: Optional[str] = None,
    embodiment_id: Optional[int] = None,
    action_space_id: Optional[int] = None,
    normalization_path: Optional[Union[str, Path]] = None,
    chunk_size: Optional[int] = None,
    num_cameras: Optional[int] = None,
    num_inference_steps: Optional[int] = None,
    image_size: Optional[Union[int, Sequence[int]]] = None,
    prompt_len: Optional[int] = None,
    rtc_conditioning_supported: Optional[bool] = None,
) -> DualSystemDeployment:
    validate_fast_precision(fast_precision)
    ckpt_path = Path(checkpoint_dir) if checkpoint_dir is not None else None
    norm_obj: Optional[Lambda0DatasetNormalizer] = None
    if normalization_path is not None:
        norm_obj = Lambda0DatasetNormalizer(normalization_path)
    elif ckpt_path is not None and (ckpt_path / "normalization.json").is_file():
        norm_obj = Lambda0DatasetNormalizer(ckpt_path / "normalization.json")

    if isinstance(prompt, str) and prompt_len is None:
        base_cfg = Lambda0Config.from_dict(
            config,
            checkpoint_dir=ckpt_path,
            embodiment_tag=embodiment_tag,
            embodiment_id=embodiment_id,
            action_space_id=action_space_id,
            normalizer=norm_obj,
            num_cameras=num_cameras,
            image_size=image_size,
        )
        tok = _load_qwen3_5_tokenizer(ckpt_path, base_cfg.base_model_name_or_path)
        text_body = (
            discretize_lambda0_state_text(
                prompt,
                torch.full((base_cfg.proprio_dim,), 1.0, dtype=torch.float32),
                num_bins=base_cfg.state_discrete_bins,
            )
            if base_cfg.state_conditioning_mode == "discrete_vlm"
            else prompt
        )
        needed = len(tok.encode(text_body, add_special_tokens=False).ids) + 16
        if needed > base_cfg.text_slot_capacity:
            prompt_len = needed

    cfg = Lambda0Config.from_dict(
        config,
        checkpoint_dir=ckpt_path,
        embodiment_tag=embodiment_tag,
        embodiment_id=embodiment_id,
        action_space_id=action_space_id,
        normalizer=norm_obj,
        chunk_size=chunk_size,
        num_cameras=num_cameras,
        num_inference_steps=num_inference_steps,
        image_size=image_size,
        prompt_len=prompt_len,
        rtc_conditioning_supported=rtc_conditioning_supported,
    )

    return build_dual_system(
        num_slow_layers=cfg.num_layers,
        make_slow_stage=lambda lo, hi, is_first, is_last, dev: Lambda0SlowStage(
            cfg,
            checkpoint_dir=ckpt_path,
            layer_start=lo,
            layer_end=hi,
            is_first_stage=is_first,
            is_last_stage=is_last,
            device=dev,
        ),
        make_fast_head=lambda dev, init_rnd: Lambda0FastHead(
            cfg,
            fast_precision=fast_precision,
            init_random_weights=init_rnd,
            device=dev,
        ),
        checkpoint_dir=ckpt_path,
        weights=weights,
        strict_weights=strict_weights,
        slow_devices=slow_devices,
        fast_devices=fast_devices,
        fast_precision=fast_precision,
        prompt=prompt,
        calibration_obs=calibration_obs,
        model_name="lambda0",
    )
