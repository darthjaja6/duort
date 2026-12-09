"""Native DuoRT dual-system implementation for Kyutai Reki (Qwen3.5 + Register-Memory ActionExpert)."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...channel import SemanticStateView, SlowCaptureContext, TemporalChannel, mark_sliceable
from ..base import (
    PROMPT_SLOTS_PER_STREAM,
    DualSystemDeployment,
    FlowFastHead,
    SlowBackbone,
    build_dual_system,
    validate_fast_precision,
)
from ..hub import WeightBinder, load_hf_tokenizer, peek_checkpoint_keys
from ..layers import (
    FP8Linear,
    GemmaRMSNorm,
    Qwen3VLVisionBlock,
    Qwen3VLVisionPatchMerger,
    Qwen3_5DecoderLayer,
    apply_partial_rope_cos_sin,
    build_qwen3_5_mrope_cos_sin,
    calibrate_fp8_submodules,
)
from .config import (
    RekiConfig,
    RekiInferenceSpec,
    format_reki_prompt_text,
    role_token_id_for_camera_index,
)

_BASE128 = 128


def _compute_reki_mrope_positions(
    token_ids: Sequence[int],
    *,
    image_token_id: int,
    image_grids_hw: Sequence[Tuple[int, int]],
    padded_len: int,
) -> Tuple[torch.Tensor, int]:
    """Computes Qwen3.5 3D MRoPE ``[3, padded_len]`` and ``expert_start`` (= max_pos + 1)."""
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


def _pack_reki_prompt_slot(
    emb: torch.Tensor,
    valid_mask: torch.Tensor,
    img_pos: torch.Tensor,
    pos_3d_1sample: torch.Tensor,
    expert_start: int,
    prompt_epoch: int,
    hidden_dim: int,
) -> torch.Tensor:
    """Packs ``[M, D]`` prompt embeddings + metadata into ``[M + 9, D]`` bf16 ring slot."""
    seq_m = emb.size(0)
    n_vis = img_pos.numel()
    meta = torch.zeros((9, hidden_dim), dtype=torch.bfloat16, device=emb.device)
    meta[0, :seq_m] = valid_mask.to(dtype=torch.bfloat16)
    meta[1, :n_vis] = torch.div(img_pos, _BASE128, rounding_mode="floor").to(dtype=torch.bfloat16)
    meta[2, :n_vis] = (img_pos % _BASE128).to(dtype=torch.bfloat16)
    meta[2, -4] = float(int(prompt_epoch) // _BASE128)
    meta[2, -3] = float(int(prompt_epoch) % _BASE128)
    meta[2, -2] = float(int(expert_start) // _BASE128)
    meta[2, -1] = float(int(expert_start) % _BASE128)
    meta[3:9] = _pack_base128_pos_rows(pos_3d_1sample.unsqueeze(1), hidden_dim).squeeze(0)
    return torch.cat([emb.to(dtype=torch.bfloat16), meta], dim=0)


class _RekiVisionTower(nn.Module):
    """Multi-resolution Qwen3.5 vision encoder supporting folded ``temporal_patch_size=1``."""

    def __init__(self, cfg: RekiConfig, *, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.hidden_size = cfg.vision_width
        self.out_hidden_size = cfg.vlm_hidden_size
        self.patch_size = cfg.patch_size
        self.spatial_merge_size = cfg.spatial_merge_size
        self.temporal_patch_size = cfg.temporal_patch_size

        side = int(math.isqrt(cfg.num_vision_pos_embeds))
        if side * side != cfg.num_vision_pos_embeds:
            raise ValueError(f"num_vision_pos_embeds ({cfg.num_vision_pos_embeds}) must be a perfect square")

        in_patch_dim = 3 * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size
        self.patch_embed = mark_sliceable(
            nn.Linear(in_patch_dim, cfg.vision_width, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.pos_embed = nn.Embedding(
            cfg.num_vision_pos_embeds, cfg.vision_width, device=device, dtype=torch.bfloat16
        )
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
                out_hidden_size=cfg.vlm_hidden_size,
                spatial_merge_size=cfg.spatial_merge_size,
                use_postshuffle_norm=False,
                eps=1e-6,
                device=device,
            )
        )

        def _bilinear_axis(idx: torch.Tensor, length: int) -> Tuple[torch.Tensor, torch.Tensor]:
            src = idx.float() * float(side - 1) / float(max(length - 1, 1))
            fl = torch.floor(src)
            offs = torch.tensor([0, 1], dtype=torch.long)
            taps = (fl.long().unsqueeze(1) + offs.unsqueeze(0)).clamp(0, side - 1)
            wts = (1.0 - (src.unsqueeze(1) - fl.unsqueeze(1) - offs.float().unsqueeze(0)).abs()).clamp(min=0.0)
            return taps, wts

        head_dim = cfg.vision_width // cfg.vision_heads
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / float(spatial_dim)))

        res_groups: Dict[Tuple[int, int], List[int]] = {}
        for cam_i, hw in enumerate(cfg.camera_resolutions):
            res_groups.setdefault(hw, []).append(cam_i)

        self._res_groups: List[Tuple[Tuple[int, int], Tuple[int, ...], int]] = []
        m = cfg.spatial_merge_size
        p = cfg.patch_size
        for g_idx, (hw, cam_indices) in enumerate(res_groups.items()):
            gh, gw = hw[0] // p, hw[1] // p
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

    def _reshape_patch_weight(self, w: torch.Tensor) -> torch.Tensor:
        if w.ndim <= 2:
            if w.size(1) == self.patch_embed.in_features:
                return w
            # Fold temporal_patch_size=2 Conv3d [D, 3*2*p*p] -> temporal_patch_size=1 [D, 3*p*p] by summing frames
            if self.temporal_patch_size == 1 and w.size(1) == 2 * self.patch_embed.in_features:
                p = self.patch_size
                return w.view(self.hidden_size, 3, 2, p, p).sum(dim=2).reshape(self.hidden_size, -1)
            return w
        if self.temporal_patch_size == 1 and w.ndim == 5 and w.size(2) == 2:
            return w.sum(dim=2).reshape(self.hidden_size, -1)
        return w.reshape(self.hidden_size, -1)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.param(
            "patch_embed.proj.weight",
            self.patch_embed.weight,
            transform=self._reshape_patch_weight,
        )
        binder.param("patch_embed.proj.bias", self.patch_embed.bias)
        binder.sub("pos_embed", self.pos_embed)
        for idx, blk in enumerate(self.blocks):
            binder.sub(f"blocks.{idx}", blk)
        binder.sub("merger", self.merger)

    def forward(self, canvas: torch.Tensor) -> torch.Tensor:
        if canvas.dtype == torch.uint8:
            canvas_bf16 = canvas.to(dtype=torch.bfloat16) * (1.0 / 255.0)
        else:
            canvas_bf16 = canvas.to(dtype=torch.bfloat16)
        bsz = canvas_bf16.size(0)
        p = self.patch_size
        m = self.spatial_merge_size
        t_p = self.temporal_patch_size

        per_cam: List[Optional[torch.Tensor]] = [None] * self.cfg.num_cameras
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
            for blk in self.blocks:
                x = blk(x, rot_cos, rot_sin)
            m_out = self.merger(x).view(bsz, n_c, merged_tokens, self.out_hidden_size)
            for local_c, ci in enumerate(cam_indices):
                per_cam[ci] = m_out[:, local_c]

        return torch.cat([t for t in per_cam if t is not None], dim=1)


class RekiSlowStage(SlowBackbone):
    """System-2 Qwen3.5 VLM publishing final-layer user-turn hidden states + 3D MRoPE positions."""

    def __init__(
        self,
        cfg: RekiConfig,
        *,
        checkpoint_dir: Optional[Path] = None,
        layer_start: int = 0,
        layer_end: Optional[int] = None,
        is_first_stage: bool = True,
        is_last_stage: bool = True,
        native_weight_keys: bool = False,
        device: Union[str, torch.device] = "cuda:0",
    ) -> None:
        super().__init__()
        dev = torch.device(device)
        self.cfg = cfg
        self.checkpoint_dir = checkpoint_dir
        self._native_weight_keys = bool(native_weight_keys)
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
        max_h, max_w = cfg.max_camera_hw
        self.obs_shape = (cfg.num_cameras, 3, max_h, max_w)

        if self.is_first_stage:
            self.vision_tower: Optional[_RekiVisionTower] = _RekiVisionTower(cfg, device=dev)
            self._init_prompt_ring(
                cfg.main_seq_len + 9,
                cfg.vlm_hidden_size,
                cfg.channel_seq_len,
                dev,
            )
            n_vis = cfg.total_vision_tokens
            init_emb = torch.zeros((cfg.main_seq_len, cfg.vlm_hidden_size), dtype=torch.bfloat16, device=dev)
            init_valid = torch.ones((cfg.main_seq_len,), dtype=torch.bool, device=dev)
            init_img = torch.arange(4, 4 + n_vis, dtype=torch.long, device=dev)
            init_pos = torch.arange(cfg.main_seq_len, dtype=torch.long, device=dev).unsqueeze(0).expand(3, -1)
            default_slot = _pack_reki_prompt_slot(
                init_emb,
                init_valid,
                init_img,
                init_pos,
                cfg.main_seq_len,
                1,
                cfg.vlm_hidden_size,
            )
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
        if self.is_last_stage:
            self.register_buffer(
                "_slow_frame_seq",
                torch.zeros((1,), dtype=torch.long, device=dev),
                persistent=False,
            )
        self._embed_weight_cpu: Optional[torch.Tensor] = None
        self._tokenizer: Any = None
        self._next_prompt_epoch: int = 2
        self._stream_prompt_keys: List[Any] = [None]
        self._stream_epochs: List[int] = [1]
        self._linked_fast_heads: List["weakref.ReferenceType[RekiFastHead]"] = []
        self.requires_grad_(False)

    @torch.no_grad()
    def ensure_stream_capacity(self, num_streams: int) -> None:
        if num_streams > _BASE128 * _BASE128:
            raise ValueError(f"num_streams ({num_streams}) exceeds base-128 stream ID limit ({_BASE128 * _BASE128})")
        if not self._linked_fast_heads and num_streams > self.cfg.max_streams:
            raise ValueError(
                f"num_streams ({num_streams}) exceeds RekiConfig.max_streams ({self.cfg.max_streams})"
            )
        super().ensure_stream_capacity(num_streams)
        if len(self._stream_epochs) < num_streams:
            base_key = self._stream_prompt_keys[0] if self._stream_prompt_keys else None
            base_ep = self._stream_epochs[0] if self._stream_epochs else 1
            while len(self._stream_epochs) < num_streams:
                self._stream_prompt_keys.append(base_key)
                self._stream_epochs.append(base_ep)
        for fh_ref in self._linked_fast_heads:
            fh = fh_ref()
            if fh is not None:
                fh.ensure_stream_capacity(num_streams)

    def bind_weights(self, binder: WeightBinder) -> None:
        vlm_model_root = "vlm" if self._native_weight_keys else "model.vlm_with_expert.vlm.model"
        if self.is_first_stage:
            assert self.vision_tower is not None
            binder.cpu_tensor(
                "model.vlm_with_expert.vlm.lm_head.weight",
                lambda w: setattr(self, "_embed_weight_cpu", w),
                dtype=torch.bfloat16,
                expected_dim1=self.cfg.vlm_hidden_size,
                aliases=(
                    "model.vlm_with_expert.vlm.model.language_model.embed_tokens.weight",
                    "vlm_with_expert.vlm.lm_head.weight",
                    "vlm_with_expert.vlm.model.language_model.embed_tokens.weight",
                    "vlm.language_model.embed_tokens.weight",
                    "vlm.lm_head.weight",
                ),
            )
            binder.sub(f"{vlm_model_root}.visual", self.vision_tower)
        for local_i, layer in enumerate(self.layers):
            idx = self.layer_start + local_i
            binder.sub(f"{vlm_model_root}.language_model.layers.{idx}", layer)
        if self.is_last_stage:
            assert self.final_norm is not None
            binder.sub(f"{vlm_model_root}.language_model.norm", self.final_norm)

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
            raise RuntimeError("split_pipeline requires an unsplit RekiSlowStage")
        total_layers = len(self.layers)
        if p_count > total_layers:
            raise ValueError(f"Cannot split {total_layers} Qwen3.5 layers across {p_count} stages")

        stages: List[nn.Module] = []
        for p in range(p_count):
            lo = (p * total_layers) // p_count
            hi = ((p + 1) * total_layers) // p_count
            dp = stage_devices[p]
            dev = torch.device(f"cuda:{dp}") if isinstance(dp, int) else torch.device(dp)
            stg = RekiSlowStage(
                self.cfg,
                checkpoint_dir=self.checkpoint_dir,
                layer_start=lo,
                layer_end=hi,
                is_first_stage=(p == 0),
                is_last_stage=(p == p_count - 1),
                native_weight_keys=self._native_weight_keys,
                device=dev,
            )
            with torch.no_grad():
                if p == 0:
                    assert stg.vision_tower is not None and self.vision_tower is not None
                    stg.vision_tower.load_state_dict(self.vision_tower.state_dict())
                    stg._embed_weight_cpu = self._embed_weight_cpu
                    stg._tokenizer = self._tokenizer
                    stg._next_prompt_epoch = self._next_prompt_epoch
                    stg._stream_prompt_keys = list(self._stream_prompt_keys)
                    stg._stream_epochs = list(self._stream_epochs)
                    stg._linked_fast_heads = list(self._linked_fast_heads)
                    stg._copy_prompt_ring_from(self, dev)
                for local_i, layer in enumerate(stg.layers):
                    layer.load_state_dict(self.layers[lo + local_i].state_dict())
                if p == p_count - 1:
                    assert stg.final_norm is not None and self.final_norm is not None
                    stg.final_norm.load_state_dict(self.final_norm.state_dict())
            stages.append(stg)
        return stages

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            tok_dir = (
                self.checkpoint_dir
                if (self.checkpoint_dir is not None and (self.checkpoint_dir / "tokenizer.json").is_file())
                else None
            )
            tok = load_hf_tokenizer(self.cfg.vlm_model_id, checkpoint_dir=tok_dir)
            tok.no_padding()
            self._tokenizer = tok
        return self._tokenizer

    def _encode_prompt_tokens(self, prompt: Union[str, Sequence[int], torch.Tensor]) -> List[int]:
        if isinstance(prompt, torch.Tensor):
            return [int(v) for v in prompt.flatten().tolist()]
        if not isinstance(prompt, str):
            return [int(v) for v in prompt]

        formatted = format_reki_prompt_text(
            prompt,
            prompt_verbosity=self.cfg.prompt_verbosity,
            robot_type=self.cfg.robot_type,
            fps=self.cfg.prompt_fps,
            control_mode=self.cfg.control_mode,
        )
        tok = self._get_tokenizer()
        img_blocks = "".join(
            f"<|vision_start|>{'<|image_pad|>' * self.cfg.camera_merged_tokens(i)}<|vision_end|>"
            for i in range(self.cfg.num_cameras)
        )
        chat = f"<|im_start|>user\n{img_blocks}{formatted}<|im_end|>\n"
        ids = [int(t) for t in tok.encode(chat, add_special_tokens=False).ids]

        if self.cfg.use_camera_role_tokens:
            vs_positions = [idx for idx, tid in enumerate(ids) if tid == self.cfg.vision_start_token_id]
            if len(vs_positions) != self.cfg.num_cameras:
                raise RuntimeError(
                    f"Expected {self.cfg.num_cameras} <|vision_start|> tokens, found {len(vs_positions)}"
                )
            for cam_i in range(self.cfg.num_cameras - 1, -1, -1):
                role_tid = role_token_id_for_camera_index(self.cfg.camera_indices[cam_i])
                if role_tid is not None:
                    ids.insert(vs_positions[cam_i], role_tid)
        return ids

    def _alloc_prompt_epoch(self) -> int:
        epoch = self._next_prompt_epoch
        self._next_prompt_epoch = 1 + (self._next_prompt_epoch % (_BASE128 * _BASE128 - 1))
        return epoch

    @staticmethod
    def _same_prompt_key(a: Any, b: Any) -> bool:
        if a is None or b is None or type(a) is not type(b):
            return False
        if isinstance(a, torch.Tensor):
            return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(a, b))
        return bool(a == b)

    def _resolve_prompt_epoch(
        self,
        prompt_key: Any,
        stream_id: Optional[int],
        *,
        reset_episode: bool,
    ) -> int:
        cap = max(1, len(self._stream_prompt_meta))
        while len(self._stream_epochs) < cap:
            self._stream_prompt_keys.append(None)
            self._stream_epochs.append(1)

        if stream_id is not None:
            sid = int(stream_id)
            if 0 <= sid < cap:
                if not reset_episode and self._same_prompt_key(self._stream_prompt_keys[sid], prompt_key):
                    return self._stream_epochs[sid]
                ep = self._alloc_prompt_epoch()
                self._stream_prompt_keys[sid] = prompt_key
                self._stream_epochs[sid] = ep
                return ep
            return self._alloc_prompt_epoch()

        if (
            not reset_episode
            and all(self._same_prompt_key(self._stream_prompt_keys[s], prompt_key) for s in range(cap))
            and len(set(self._stream_epochs[:cap])) == 1
        ):
            return self._stream_epochs[0]
        ep = self._alloc_prompt_epoch()
        for s in range(cap):
            self._stream_prompt_keys[s] = prompt_key
            self._stream_epochs[s] = ep
        return ep

    @torch.no_grad()
    def set_prompt(
        self,
        prompt: Union[str, Sequence[int], torch.Tensor],
        *,
        stream_id: Optional[int] = None,
        busy_rows: Tuple[int, int] = (-1, -1),
        reset_episode: bool = False,
    ) -> None:
        if not self.is_first_stage:
            return
        main_cap = self.cfg.main_seq_len
        n_vis = self.cfg.total_vision_tokens
        hid_d = self.cfg.vlm_hidden_size
        grids_hw = [self.cfg.camera_grid_hw(i) for i in range(self.cfg.num_cameras)]

        if isinstance(prompt, torch.Tensor) and prompt.is_floating_point():
            emb_in = prompt.detach().cpu()
            emb_in = emb_in.squeeze(0) if emb_in.ndim == 3 and emb_in.size(0) == 1 else emb_in
            if emb_in.ndim != 2 or emb_in.size(1) != hid_d:
                raise ValueError(
                    f"Floating-point Reki prompt must have shape [L, {hid_d}], got {tuple(prompt.shape)}"
                )
            valid_len = int(emb_in.size(0))
            if valid_len < 4 + n_vis or valid_len > main_cap:
                raise ValueError(f"Floating-point Reki prompt length ({valid_len}) must lie in [{4 + n_vis}, {main_cap}]")
            emb = emb_in.to(dtype=torch.bfloat16)
            epoch = self._resolve_prompt_epoch(emb.clone(), stream_id, reset_episode=reset_episode)
            if valid_len < main_cap:
                emb = F.pad(emb, (0, 0, 0, main_cap - valid_len), value=0.0)
            img_pos = torch.arange(4, 4 + n_vis, dtype=torch.long)
            valid_mask = torch.arange(main_cap) < valid_len
            synth_ids: List[int] = [1] * 4
            for i in range(self.cfg.num_cameras):
                synth_ids.extend([self.cfg.image_token_id] * self.cfg.camera_merged_tokens(i))
            synth_ids.extend([1] * (valid_len - len(synth_ids)))
            pos_3d, exp_start = _compute_reki_mrope_positions(
                synth_ids,
                image_token_id=self.cfg.image_token_id,
                image_grids_hw=grids_hw,
                padded_len=main_cap,
            )
            packed = _pack_reki_prompt_slot(emb, valid_mask, img_pos, pos_3d, exp_start, epoch, hid_d)
            self._write_prompt_slot(packed, self.cfg.channel_seq_len, stream_id, busy_rows)
            return

        if self._embed_weight_cpu is None:
            raise RuntimeError("Cannot encode Reki prompts before loading VLM token embeddings")

        ids = self._encode_prompt_tokens(prompt)
        if len(ids) < 1:
            raise ValueError("Reki prompt token sequence must be non-empty")
        if len(ids) > main_cap:
            raise ValueError(
                f"Reki prompt token length ({len(ids)}) exceeds main_seq_len ({main_cap}); "
                "increase prompt_len or shorten task text"
            )

        valid_len = len(ids)
        vocab_n = int(self._embed_weight_cpu.size(0))
        if not (0 <= self.cfg.pad_token_id < vocab_n):
            raise ValueError(f"pad_token_id ({self.cfg.pad_token_id}) out of vocabulary range [0, {vocab_n})")
        bad_tids = [tid for tid in ids if tid < 0 or tid >= vocab_n]
        if bad_tids:
            raise ValueError(
                f"Prompt token ID {bad_tids[0]} out of vocabulary range [0, {vocab_n})"
            )
        found_img = [idx for idx, tid in enumerate(ids) if tid == self.cfg.image_token_id]
        if len(found_img) >= n_vis:
            img_pos = torch.tensor(found_img[:n_vis], dtype=torch.long)
            pos_3d, exp_start = _compute_reki_mrope_positions(
                ids,
                image_token_id=self.cfg.image_token_id,
                image_grids_hw=grids_hw,
                padded_len=main_cap,
            )
        else:
            if valid_len < n_vis:
                raise ValueError(
                    f"Custom Reki token prompt length ({valid_len}) must be >= total_vision_tokens ({n_vis})"
                )
            img_pos = torch.arange(0, n_vis, dtype=torch.long)
            pos_3d = torch.arange(main_cap, dtype=torch.long).unsqueeze(0).expand(3, -1).clone()
            exp_start = valid_len

        padded_ids = list(ids) + [self.cfg.pad_token_id] * (main_cap - valid_len)
        emb_cpu = F.embedding(torch.tensor(padded_ids, dtype=torch.long), self._embed_weight_cpu)
        valid_mask = torch.arange(main_cap) < valid_len
        epoch = self._resolve_prompt_epoch(tuple(ids), stream_id, reset_episode=reset_episode)
        packed = _pack_reki_prompt_slot(emb_cpu, valid_mask, img_pos, pos_3d, exp_start, epoch, hid_d)
        self._write_prompt_slot(packed, self.cfg.channel_seq_len, stream_id, busy_rows)

    def forward(self, obs_or_packed: torch.Tensor, ctx: SlowCaptureContext) -> torch.Tensor:
        bsz = obs_or_packed.size(0)
        dev = obs_or_packed.device
        probe_mode = bool(ctx._probe_mode)
        seq_m = self.cfg.main_seq_len
        hid_d = self.cfg.vlm_hidden_size
        n_vis = self.cfg.total_vision_tokens

        if self.is_first_stage:
            assert self.vision_tower is not None
            slot_ids = self._resolve_prompt_slot_ids(bsz, dev, ctx)
            if ctx.seq_lens is None and not probe_mode:
                ctx.seq_lens = self.stream_seq_lens_gpu.index_select(0, slot_ids).clone()

            slot_data = self.lang_embeds.index_select(0, slot_ids)
            x = slot_data[:, :seq_m].clone()
            slot_meta = slot_data[:, seq_m : seq_m + 9]
            main_valid = slot_meta[:, 0, :seq_m] > 0.5
            img_pos = (
                slot_meta[:, 1, :n_vis].to(dtype=torch.long) * _BASE128
                + slot_meta[:, 2, :n_vis].to(dtype=torch.long)
            )
            ep_hi = slot_meta[:, 2, -4]
            ep_lo = slot_meta[:, 2, -3]
            exp_hi = slot_meta[:, 2, -2]
            exp_lo = slot_meta[:, 2, -1]
            pos_rows = slot_meta[:, 3:9]
            pos_3d = _unpack_base128_pos_rows(pos_rows, seq_m)

            vis_feats = self.vision_tower(obs_or_packed)
            img_idx = img_pos.unsqueeze(-1).expand(-1, -1, hid_d)
            x.scatter_(1, img_idx, vis_feats.to(dtype=x.dtype))

            stream_ids = torch.div(slot_ids.to(dtype=torch.long), PROMPT_SLOTS_PER_STREAM, rounding_mode="floor").clamp_min(0)
            meta_row0 = x.new_zeros((bsz, 1, hid_d))
            meta_row0[:, 0, :seq_m] = main_valid.to(dtype=torch.bfloat16)
            meta_row0[:, 0, -8] = ep_hi
            meta_row0[:, 0, -7] = ep_lo
            meta_row0[:, 0, -4] = exp_hi
            meta_row0[:, 0, -3] = exp_lo
            meta_row0[:, 0, -2] = torch.div(stream_ids, _BASE128, rounding_mode="floor").to(dtype=torch.bfloat16)
            meta_row0[:, 0, -1] = (stream_ids % _BASE128).to(dtype=torch.bfloat16)
            meta_tail = torch.cat([meta_row0, pos_rows], dim=1)
        else:
            x = obs_or_packed[:, :seq_m]
            meta_tail = obs_or_packed[:, seq_m : seq_m + 7]
            main_valid = meta_tail[:, 0, :seq_m] > 0.5
            pos_3d = _unpack_base128_pos_rows(meta_tail[:, 1:7], seq_m)

        rope_cos, rope_sin = build_qwen3_5_mrope_cos_sin(
            pos_3d,
            head_dim=self.cfg.vlm_head_dim,
            rope_theta=self.cfg.rope_theta,
            partial_rotary_factor=self.cfg.partial_rotary_factor,
            mrope_section=self.cfg.mrope_section,
        )

        for layer in self.layers:
            x = layer(x, rope_cos, rope_sin, valid_mask=main_valid)

        if self.is_last_stage:
            assert self.final_norm is not None
            x_norm = self.final_norm(x)
            if not probe_mode:
                self._slow_frame_seq.copy_(1 + (self._slow_frame_seq % (_BASE128 * _BASE128 - 1)))
                fid_hi = torch.div(self._slow_frame_seq, _BASE128, rounding_mode="floor").to(dtype=torch.bfloat16)
                fid_lo = (self._slow_frame_seq % _BASE128).to(dtype=torch.bfloat16)
                meta_tail = meta_tail.clone()
                meta_tail[:, 0, -6] = fid_hi
                meta_tail[:, 0, -5] = fid_lo
            channel_buf = torch.cat([x_norm, meta_tail], dim=1)
            if ctx.seq_lens is not None and not probe_mode:
                ctx.seq_lens.fill_(int(self.cfg.channel_seq_len))
            ctx.write_hidden_state(channel_buf)
            return x_norm

        return torch.cat([x, meta_tail], dim=1)


RekiSlowBackbone = RekiSlowStage


def _reki_sinusoidal_pos_embedding(
    time: torch.Tensor,
    dimension: int,
    *,
    min_period: float,
    max_period: float,
) -> torch.Tensor:
    """Matches ``reki.policy.flow_utils.create_sinusoidal_pos_embedding`` (float64, ``[sin, cos]``)."""
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float64, device=time.device)
    period = min_period * ((max_period / min_period) ** fraction)
    scaling_factor = (1.0 / period) * (2.0 * math.pi)
    sin_input = scaling_factor.unsqueeze(0) * time.to(dtype=torch.float64).reshape(-1, 1)
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1).to(dtype=torch.float32)


class _RekiF32Linear(nn.Module):
    """Inference-only float32 Linear storing weights as buffers so deploy_modules() preserves FP32."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        device: Optional[Union[str, torch.device]] = None,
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

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> "_RekiF32Linear":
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


def _proj_fp32(linear: Union[_RekiF32Linear, nn.Linear], x: torch.Tensor) -> torch.Tensor:
    if isinstance(linear, _RekiF32Linear):
        return linear(x)
    bias = None if linear.bias is None else linear.bias.float()
    return F.linear(x.float(), linear.weight.float(), bias)


class _RegisterAdaRMSNorm(nn.Module):
    """Matches ``reki.vlm.adarms.RegisterAdaRMSNorm`` (action AdaRMS vs register plain norm)."""

    def __init__(self, dim: int, eps: float, cond_dim: int, *, device: torch.device) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.dense = nn.Linear(cond_dim, dim * 3, bias=True, device=device, dtype=torch.bfloat16)
        self.register_weight = nn.Parameter(
            torch.zeros((dim,), dtype=torch.bfloat16, device=device), requires_grad=False
        )
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("dense", self.dense)
        binder.param("register_weight", self.register_weight)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        var = torch.mean(torch.square(x.float()), dim=-1, keepdim=True)
        return x.float() * torch.rsqrt(var + self.eps)

    def forward_register(self, x: torch.Tensor) -> torch.Tensor:
        return (self._norm(x) * (1.0 + self.register_weight.float())).to(dtype=x.dtype)

    def forward_action(self, x: torch.Tensor, modulation: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if modulation.ndim == 2 and x.ndim == 3:
            modulation = modulation.unsqueeze(1)
        scale, shift, gate = modulation.chunk(3, dim=-1)
        normed = (self._norm(x) * (1.0 + scale.float()) + shift.float()).to(dtype=x.dtype)
        return normed, gate.to(dtype=x.dtype)


class _RekiExpertLayer(nn.Module):
    """Single Reki ActionExpertLayer (SA over register memory + CA to VLM final layer + SwiGLU)."""

    def __init__(self, cfg: RekiConfig, *, use_fp8: bool, device: torch.device) -> None:
        super().__init__()
        hid = cfg.expert_hidden_size
        vlm_hid = cfg.vlm_hidden_size
        inter = cfg.expert_intermediate_size
        eps = cfg.rms_norm_eps
        self.num_heads = cfg.expert_num_heads
        self.head_dim = cfg.expert_head_dim

        self.sa_q = FP8Linear(hid, hid, bias=False, use_fp8=use_fp8, device=device)
        self.sa_k = FP8Linear(hid, hid, bias=False, use_fp8=use_fp8, device=device)
        self.sa_v = FP8Linear(hid, hid, bias=False, use_fp8=use_fp8, device=device)
        self.sa_o = FP8Linear(hid, hid, bias=False, use_fp8=use_fp8, device=device)
        self.sa_q_norm = GemmaRMSNorm(self.head_dim, eps=eps, device=device)
        self.sa_k_norm = GemmaRMSNorm(self.head_dim, eps=eps, device=device)

        self.ca_q = FP8Linear(hid, hid, bias=False, use_fp8=use_fp8, device=device)
        self.ca_k = FP8Linear(vlm_hid, hid, bias=False, use_fp8=use_fp8, device=device)
        self.ca_v = FP8Linear(vlm_hid, hid, bias=False, use_fp8=use_fp8, device=device)
        self.ca_o = FP8Linear(hid, hid, bias=False, use_fp8=use_fp8, device=device)
        self.ca_q_norm = GemmaRMSNorm(self.head_dim, eps=eps, device=device)
        self.ca_k_norm = GemmaRMSNorm(self.head_dim, eps=eps, device=device)

        self.gate_proj = FP8Linear(hid, inter, bias=False, use_fp8=use_fp8, device=device)
        self.up_proj = FP8Linear(hid, inter, bias=False, use_fp8=use_fp8, device=device)
        self.down_proj = FP8Linear(inter, hid, bias=False, use_fp8=use_fp8, device=device)

        self.input_layernorm = _RegisterAdaRMSNorm(hid, eps=eps, cond_dim=hid, device=device)
        self.cross_attn_layernorm = _RegisterAdaRMSNorm(hid, eps=eps, cond_dim=hid, device=device)
        self.post_attention_layernorm = _RegisterAdaRMSNorm(hid, eps=eps, cond_dim=hid, device=device)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("self_attn.q_proj", self.sa_q)
        binder.sub("self_attn.k_proj", self.sa_k)
        binder.sub("self_attn.v_proj", self.sa_v)
        binder.sub("self_attn.o_proj", self.sa_o)
        binder.sub("self_attn.q_norm", self.sa_q_norm)
        binder.sub("self_attn.k_norm", self.sa_k_norm)

        binder.sub("cross_attn.q_proj", self.ca_q)
        binder.sub("cross_attn.k_proj", self.ca_k)
        binder.sub("cross_attn.v_proj", self.ca_v)
        binder.sub("cross_attn.o_proj", self.ca_o)
        binder.sub("cross_attn.q_norm", self.ca_q_norm)
        binder.sub("cross_attn.k_norm", self.ca_k_norm)

        binder.sub("mlp.gate_proj", self.gate_proj)
        binder.sub("mlp.up_proj", self.up_proj)
        binder.sub("mlp.down_proj", self.down_proj)

        binder.sub("input_layernorm", self.input_layernorm)
        binder.sub("cross_attn_layernorm", self.cross_attn_layernorm)
        binder.sub("post_attention_layernorm", self.post_attention_layernorm)

    def project_ca_kv(
        self,
        vlm_src: torch.Tensor,
        src_cos: torch.Tensor,
        src_sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_s, _ = vlm_src.shape
        k_ca = self.ca_k_norm(self.ca_k(vlm_src).view(bsz, seq_s, self.num_heads, self.head_dim))
        k_ca = apply_partial_rope_cos_sin(k_ca, src_cos, src_sin).transpose(1, 2).contiguous()
        v_ca = self.ca_v(vlm_src).view(bsz, seq_s, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        return k_ca, v_ca

    def forward_registers(
        self,
        reg_hidden: torch.Tensor,
        prev_k_rot: torch.Tensor,
        prev_v: torch.Tensor,
        reg_sa_cos: torch.Tensor,
        reg_sa_sin: torch.Tensor,
        reg_ca_cos: torch.Tensor,
        reg_ca_sin: torch.Tensor,
        k_ca: torch.Tensor,
        v_ca: torch.Tensor,
        mem_attn_mask: torch.Tensor,
        src_attn_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_reg, _ = reg_hidden.shape
        r_norm = self.input_layernorm.forward_register(reg_hidden)
        qr = self.sa_q_norm(self.sa_q(r_norm).view(bsz, n_reg, self.num_heads, self.head_dim))
        kr_pre = self.sa_k_norm(self.sa_k(r_norm).view(bsz, n_reg, self.num_heads, self.head_dim))
        vr = self.sa_v(r_norm).view(bsz, n_reg, self.num_heads, self.head_dim)

        qr_rot = apply_partial_rope_cos_sin(qr, reg_sa_cos, reg_sa_sin).transpose(1, 2)
        kr_rot = apply_partial_rope_cos_sin(kr_pre, reg_sa_cos, reg_sa_sin)
        mem_k = torch.cat([prev_k_rot, kr_rot], dim=1).transpose(1, 2).contiguous()
        mem_v = torch.cat([prev_v, vr], dim=1).transpose(1, 2).contiguous()

        y_sa = F.scaled_dot_product_attention(qr_rot, mem_k, mem_v, attn_mask=mem_attn_mask)
        h = reg_hidden + self.sa_o(y_sa.transpose(1, 2).reshape(bsz, n_reg, -1))

        ca_norm = self.cross_attn_layernorm.forward_register(h)
        q_ca = self.ca_q_norm(self.ca_q(ca_norm).view(bsz, n_reg, self.num_heads, self.head_dim))
        q_ca = apply_partial_rope_cos_sin(q_ca, reg_ca_cos, reg_ca_sin).transpose(1, 2)
        y_ca = F.scaled_dot_product_attention(q_ca, k_ca, v_ca, attn_mask=src_attn_mask)
        h = h + self.ca_o(y_ca.transpose(1, 2).reshape(bsz, n_reg, -1))

        mlp_norm = self.post_attention_layernorm.forward_register(h)
        out = h + self.down_proj(F.silu(self.gate_proj(mlp_norm)) * self.up_proj(mlp_norm))
        return out, kr_pre, vr, mem_k, mem_v

    def forward(
        self,
        action_hidden: torch.Tensor,
        mod_sa: torch.Tensor,
        mod_ca: torch.Tensor,
        mod_mlp: torch.Tensor,
        mem_k: torch.Tensor,
        mem_v: torch.Tensor,
        act_sa_cos: torch.Tensor,
        act_sa_sin: torch.Tensor,
        act_ca_cos: torch.Tensor,
        act_ca_sin: torch.Tensor,
        k_ca: torch.Tensor,
        v_ca: torch.Tensor,
        act_sa_mask: torch.Tensor,
        act_ca_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, cs, _ = action_hidden.shape
        a_norm, gate_sa = self.input_layernorm.forward_action(action_hidden, mod_sa)
        qa = self.sa_q_norm(self.sa_q(a_norm).view(bsz, cs, self.num_heads, self.head_dim))
        ka = self.sa_k_norm(self.sa_k(a_norm).view(bsz, cs, self.num_heads, self.head_dim))
        va = self.sa_v(a_norm).view(bsz, cs, self.num_heads, self.head_dim).transpose(1, 2)
        qa = apply_partial_rope_cos_sin(qa, act_sa_cos, act_sa_sin).transpose(1, 2)
        ka = apply_partial_rope_cos_sin(ka, act_sa_cos, act_sa_sin).transpose(1, 2)

        full_k = torch.cat([mem_k, ka], dim=2)
        full_v = torch.cat([mem_v, va], dim=2)
        y_sa = F.scaled_dot_product_attention(qa, full_k, full_v, attn_mask=act_sa_mask)
        h = action_hidden + self.sa_o(y_sa.transpose(1, 2).reshape(bsz, cs, -1)) * gate_sa

        ca_norm, gate_ca = self.cross_attn_layernorm.forward_action(h, mod_ca)
        q_ca = self.ca_q_norm(self.ca_q(ca_norm).view(bsz, cs, self.num_heads, self.head_dim))
        q_ca = apply_partial_rope_cos_sin(q_ca, act_ca_cos, act_ca_sin).transpose(1, 2)
        y_ca = F.scaled_dot_product_attention(q_ca, k_ca, v_ca, attn_mask=act_ca_mask)
        h = h + self.ca_o(y_ca.transpose(1, 2).reshape(bsz, cs, -1)) * gate_ca

        mlp_norm, gate_mlp = self.post_attention_layernorm.forward_action(h, mod_mlp)
        mlp_out = self.down_proj(F.silu(self.gate_proj(mlp_norm)) * self.up_proj(mlp_norm))
        return h + mlp_out * gate_mlp


class RekiFastHead(FlowFastHead):
    """System-1 Reki ActionExpert with pointer-preserving per-stream ``RegisterCache``."""

    def __init__(
        self,
        cfg: RekiConfig,
        *,
        fast_precision: str = "bf16",
        init_random_weights: bool = False,
        native_weight_keys: bool = False,
        device: Union[str, torch.device] = "cuda:0",
    ) -> None:
        del init_random_weights
        super().__init__()
        validate_fast_precision(fast_precision)
        dev = torch.device(device)
        self.cfg = cfg
        self._native_weight_keys = bool(native_weight_keys)
        self.fast_precision = fast_precision
        use_fp8 = fast_precision == "fp8"

        self.chunk_size = cfg.chunk_size
        self.action_dim = cfg.action_dim
        self.fast_obs_dim = max(1, cfg.model_state_dim)
        self.obs_shape = (self.fast_obs_dim,)
        self.fast_obs_is_noise = False
        self.num_flow_steps = cfg.num_inference_steps
        self.flow_noise_at_one = True
        self.flow_step_dtype = torch.float32
        self.rtc_conditioning_supported = bool(cfg.rtc_conditioning_supported)
        self.default_step_dt_ms = (1000.0 / float(cfg.prompt_fps)) if cfg.prompt_fps > 0.0 else None
        self.max_q_len = cfg.num_registers + cfg.chunk_size
        self.max_q_heads = cfg.expert_num_heads

        hid = cfg.expert_hidden_size
        self.registers = nn.Parameter(
            torch.zeros((cfg.num_registers, hid), dtype=torch.bfloat16, device=dev),
            requires_grad=False,
        )
        self.layers = nn.ModuleList(
            [_RekiExpertLayer(cfg, use_fp8=use_fp8, device=dev) for _ in range(cfg.expert_num_layers)]
        )
        self.final_norm = _RegisterAdaRMSNorm(hid, eps=cfg.rms_norm_eps, cond_dim=hid, device=dev)

        # Float32 flow heads & time MLP matching RekiFlowModel._proj_fp32
        self.action_in_proj = _RekiF32Linear(cfg.max_action_dim, hid, bias=True, device=dev)
        self.action_out_proj = _RekiF32Linear(hid, cfg.max_action_dim, bias=True, device=dev)
        self.time_mlp_in = _RekiF32Linear(hid, hid, bias=True, device=dev)
        self.time_mlp_out = _RekiF32Linear(hid, hid, bias=True, device=dev)

        if cfg.state_encoding == "adaln":
            self.state_mlps: Optional[nn.ModuleDict] = nn.ModuleDict(
                {
                    name: nn.Sequential(
                        nn.Linear(s_dim, hid, bias=True, device=dev, dtype=torch.bfloat16),
                        nn.GELU(),
                    )
                    for name, s_dim in cfg.state_mlp_embodiments
                }
            )
            self.state_adaln_proj: Optional[_RekiF32Linear] = _RekiF32Linear(
                hid, hid, bias=True, device=dev
            )
        else:
            self.state_mlps = None
            self.state_adaln_proj = None

        # Per-stream pointer-preserving pre-RoPE RegisterCache buffers (K full slots for idempotent async ticks)
        self.stream_capacity: int = int(cfg.max_streams)
        cap_rows = cfg.register_capacity * cfg.num_registers
        self.register_buffer(
            "reg_cache_k",
            torch.zeros(
                (self.stream_capacity, cfg.expert_num_layers, cap_rows, cfg.expert_num_heads, cfg.expert_head_dim),
                dtype=torch.bfloat16,
                device=dev,
            ),
            persistent=False,
        )
        self.register_buffer(
            "reg_cache_v",
            torch.zeros(
                (self.stream_capacity, cfg.expert_num_layers, cap_rows, cfg.expert_num_heads, cfg.expert_head_dim),
                dtype=torch.bfloat16,
                device=dev,
            ),
            persistent=False,
        )
        self.register_buffer(
            "reg_cache_n_valid",
            torch.zeros((self.stream_capacity,), dtype=torch.int32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "reg_cache_last_frame",
            torch.full((self.stream_capacity,), -1, dtype=torch.int32, device=dev),
            persistent=False,
        )
        self.register_buffer(
            "reg_cache_prompt_epoch",
            torch.zeros((self.stream_capacity,), dtype=torch.int32, device=dev),
            persistent=False,
        )

        gen = torch.Generator(device="cpu")
        gen.manual_seed(0)
        base_noise = torch.randn((1, self.chunk_size, self.action_dim), generator=gen, dtype=torch.float32).to(dev)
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

    @torch.no_grad()
    def ensure_stream_capacity(self, num_streams: int) -> None:
        if num_streams < 1:
            raise ValueError(f"num_streams must be >= 1, got {num_streams}")
        if num_streams <= self.stream_capacity:
            return
        extra = num_streams - self.stream_capacity
        dev = self.reg_cache_k.device
        cap_rows = self.cfg.register_capacity * self.cfg.num_registers
        extra_kv_shape = (extra, self.cfg.expert_num_layers, cap_rows, self.cfg.expert_num_heads, self.cfg.expert_head_dim)
        self.register_buffer(
            "reg_cache_k",
            torch.cat([self.reg_cache_k, torch.zeros(extra_kv_shape, dtype=torch.bfloat16, device=dev)], dim=0).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "reg_cache_v",
            torch.cat([self.reg_cache_v, torch.zeros(extra_kv_shape, dtype=torch.bfloat16, device=dev)], dim=0).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "reg_cache_n_valid",
            torch.cat([self.reg_cache_n_valid, torch.zeros((extra,), dtype=torch.int32, device=dev)], dim=0).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "reg_cache_last_frame",
            torch.cat([self.reg_cache_last_frame, torch.full((extra,), -1, dtype=torch.int32, device=dev)], dim=0).contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "reg_cache_prompt_epoch",
            torch.cat([self.reg_cache_prompt_epoch, torch.zeros((extra,), dtype=torch.int32, device=dev)], dim=0).contiguous(),
            persistent=False,
        )
        self.stream_capacity = int(num_streams)

    @torch.no_grad()
    def reset_episode(self, stream_id: Optional[int] = None) -> None:
        """Clears per-episode register memory in-place while preserving CUDA-Graph buffer addresses."""
        if stream_id is None:
            self.reg_cache_n_valid.zero_()
            self.reg_cache_last_frame.fill_(-1)
        else:
            sid = int(stream_id)
            if not (0 <= sid < self.stream_capacity):
                raise IndexError(f"stream_id {sid} out of range [0, {self.stream_capacity})")
            self.reg_cache_n_valid[sid] = 0
            self.reg_cache_last_frame[sid] = -1

    def validate_channel(self, channel: TemporalChannel) -> None:
        if channel.mode != "hidden":
            raise ValueError(f"RekiFastHead requires TemporalChannel(mode='hidden'), got {channel.mode!r}")
        if channel.feature_dim != self.cfg.vlm_hidden_size:
            raise ValueError(
                f"RekiFastHead expects hidden_dim={self.cfg.vlm_hidden_size}, got {channel.feature_dim}"
            )
        if channel.max_seq_len != self.cfg.channel_seq_len:
            raise ValueError(
                f"RekiFastHead expects seq_len={self.cfg.channel_seq_len}, got {channel.max_seq_len}"
            )

    def bind_weights(self, binder: WeightBinder) -> None:
        exp_root = "action_expert" if self._native_weight_keys else "model.vlm_with_expert.action_expert"
        mlp_root = "state_mlps" if self._native_weight_keys else "model.vlm_with_expert.state_mlps"
        binder.param(
            f"{exp_root}.registers",
            self.registers,
            aliases=("vlm_with_expert.action_expert.registers", "action_expert.registers"),
        )
        for idx, layer in enumerate(self.layers):
            binder.sub(f"{exp_root}.layers.{idx}", layer)
        binder.sub(f"{exp_root}.norm", self.final_norm)
        if self.state_mlps is not None and self.state_adaln_proj is not None:
            for name, mlp in self.state_mlps.items():
                binder.sub(f"{mlp_root}.{name}.0", mlp[0])
            binder.sub("model.state_adaln_proj", self.state_adaln_proj)
        binder.sub("model.action_in_proj", self.action_in_proj)
        binder.sub("model.action_out_proj", self.action_out_proj)
        binder.sub("model.time_mlp_in", self.time_mlp_in)
        binder.sub("model.time_mlp_out", self.time_mlp_out)

    def _mrope_cos_sin(self, pos_3d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return build_qwen3_5_mrope_cos_sin(
            pos_3d,
            head_dim=self.cfg.vlm_head_dim,
            rope_theta=self.cfg.rope_theta,
            partial_rotary_factor=self.cfg.partial_rotary_factor,
            mrope_section=self.cfg.mrope_section,
        )

    def _compute_step_modulations(
        self,
        fast_obs: torch.Tensor,
    ) -> Tuple[List[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]], List[torch.Tensor]]:
        bsz = fast_obs.size(0)
        dev = fast_obs.device
        dt = -1.0 / float(self.num_flow_steps)
        times = 1.0 + torch.arange(self.num_flow_steps, dtype=torch.float64, device=dev) * dt
        t_sin = _reki_sinusoidal_pos_embedding(
            times,
            self.cfg.expert_hidden_size,
            min_period=self.cfg.time_embedding_min_period,
            max_period=self.cfg.time_embedding_max_period,
        )
        t_cond = F.silu(_proj_fp32(self.time_mlp_out, F.silu(_proj_fp32(self.time_mlp_in, t_sin))))

        if self.state_mlps is not None and self.state_adaln_proj is not None:
            mlp = self.state_mlps[self.cfg.active_embodiment]
            st_in = fast_obs[:, : self.cfg.model_state_dim].to(dtype=torch.bfloat16)
            st_cond = _proj_fp32(self.state_adaln_proj, mlp(st_in).float())
            cond_bs = (t_cond.unsqueeze(0) + st_cond.unsqueeze(1)).to(dtype=torch.bfloat16)
        else:
            cond_bs = t_cond.unsqueeze(0).expand(bsz, -1, -1).to(dtype=torch.bfloat16)

        layer_mods_by_step: List[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = [
            [] for _ in range(self.num_flow_steps)
        ]
        for layer in self.layers:
            assert isinstance(layer, _RekiExpertLayer)
            m_sa = layer.input_layernorm.dense(cond_bs)
            m_ca = layer.cross_attn_layernorm.dense(cond_bs)
            m_mlp = layer.post_attention_layernorm.dense(cond_bs)
            for s_i in range(self.num_flow_steps):
                layer_mods_by_step[s_i].append((m_sa[:, s_i], m_ca[:, s_i], m_mlp[:, s_i]))

        f_all = self.final_norm.dense(cond_bs)
        final_mods = [f_all[:, s_i] for s_i in range(self.num_flow_steps)]
        return layer_mods_by_step, final_mods

    def _prepare_reki_context(
        self,
        fast_obs: torch.Tensor,
        packed_hidden: torch.Tensor,
        *,
        update_register_cache: bool = True,
    ) -> Tuple[
        List[Tuple[torch.Tensor, torch.Tensor]],
        List[Tuple[torch.Tensor, torch.Tensor]],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        List[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
        List[torch.Tensor],
    ]:
        bsz = fast_obs.size(0)
        dev = fast_obs.device
        seq_m = self.cfg.main_seq_len
        n_reg = self.cfg.num_registers
        cs = self.chunk_size
        cap = self.cfg.register_capacity
        prior_cap = max(0, cap - 1)
        p_rows = prior_cap * n_reg

        vlm_src = packed_hidden[:, :seq_m]
        meta_tail = packed_hidden[:, seq_m : seq_m + 7]
        meta_row0 = meta_tail[:, 0]
        src_valid = meta_row0[:, :seq_m] > 0.5
        has_real_slow = src_valid.any(dim=1)
        # Keep all-zero warmup rows attending position 0 so softmax never sees an all-False row
        safe_src_valid = src_valid.clone()
        safe_src_valid[:, 0] = True

        prompt_epochs = (
            meta_row0[:, -8].to(dtype=torch.long) * _BASE128 + meta_row0[:, -7].to(dtype=torch.long)
        ).to(dtype=torch.int32)
        slow_frame_ids = (
            meta_row0[:, -6].to(dtype=torch.long) * _BASE128 + meta_row0[:, -5].to(dtype=torch.long)
        ).to(dtype=torch.int32)
        expert_start = meta_row0[:, -4].to(dtype=torch.long) * _BASE128 + meta_row0[:, -3].to(dtype=torch.long)
        stream_ids = meta_row0[:, -2].to(dtype=torch.long) * _BASE128 + meta_row0[:, -1].to(dtype=torch.long)
        src_pos_3d = _unpack_base128_pos_rows(meta_tail[:, 1:7], seq_m)

        src_cos, src_sin = self._mrope_cos_sin(src_pos_3d)
        src_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            assert isinstance(layer, _RekiExpertLayer)
            src_kvs.append(layer.project_ca_kv(vlm_src, src_cos, src_sin))

        raw_n_valid = self.reg_cache_n_valid.index_select(0, stream_ids).to(dtype=torch.long)
        raw_last_frame = self.reg_cache_last_frame.index_select(0, stream_ids)
        prev_epochs = self.reg_cache_prompt_epoch.index_select(0, stream_ids)
        epoch_changed = has_real_slow & (prompt_epochs > 0) & (prompt_epochs != prev_epochs)

        eff_n_valid = torch.where(epoch_changed, torch.zeros_like(raw_n_valid), raw_n_valid)
        eff_last_frame = torch.where(epoch_changed, torch.full_like(raw_last_frame, -1), raw_last_frame)
        same_slow_frame = has_real_slow & (slow_frame_ids == eff_last_frame)

        prior_n = torch.where(
            same_slow_frame,
            (eff_n_valid - 1).clamp_min(0),
            eff_n_valid.clamp_max(prior_cap),
        )
        n_rows = n_reg + cs
        slot_arange = torch.arange(n_rows, dtype=torch.long, device=dev).unsqueeze(0).expand(bsz, -1)
        cur_frame = prior_n.unsqueeze(1).expand(bsz, n_rows)
        sa_pos_3d = torch.stack([cur_frame, slot_arange, slot_arange], dim=0)
        sa_cos, sa_sin = self._mrope_cos_sin(sa_pos_3d)
        reg_sa_cos, reg_sa_sin = sa_cos[:, :n_reg], sa_sin[:, :n_reg]
        act_sa_cos, act_sa_sin = sa_cos[:, n_reg:], sa_sin[:, n_reg:]

        ca_positions = expert_start.unsqueeze(1) + torch.arange(n_rows, dtype=torch.long, device=dev).unsqueeze(0)
        ca_cos, ca_sin = self._mrope_cos_sin(ca_positions.unsqueeze(0).expand(3, -1, -1))
        reg_ca_cos, reg_ca_sin = ca_cos[:, :n_reg], ca_sin[:, :n_reg]
        act_ca_cos, act_ca_sin = ca_cos[:, n_reg:], ca_sin[:, n_reg:]

        prev_k_full = self.reg_cache_k.index_select(0, stream_ids)
        prev_v_full = self.reg_cache_v.index_select(0, stream_ids)
        clean_prev_k = torch.where(epoch_changed.view(bsz, 1, 1, 1, 1), torch.zeros_like(prev_k_full), prev_k_full)
        clean_prev_v = torch.where(epoch_changed.view(bsz, 1, 1, 1, 1), torch.zeros_like(prev_v_full), prev_v_full)
        if p_rows > 0:
            prev_k_all = torch.where(
                same_slow_frame.view(bsz, 1, 1, 1, 1),
                clean_prev_k[:, :, :-n_reg],
                clean_prev_k[:, :, n_reg:],
            )
            prev_v_all = torch.where(
                same_slow_frame.view(bsz, 1, 1, 1, 1),
                clean_prev_v[:, :, :-n_reg],
                clean_prev_v[:, :, n_reg:],
            )
            buf_rows = torch.arange(p_rows, dtype=torch.long, device=dev).unsqueeze(0)
            prev_frames = (
                torch.div(buf_rows, n_reg, rounding_mode="floor") - (prior_cap - prior_n.unsqueeze(1))
            ).clamp_min(0)
            prev_slots = (buf_rows % n_reg).expand(bsz, -1)
            prev_cos, prev_sin = self._mrope_cos_sin(torch.stack([prev_frames, prev_slots, prev_slots], dim=0))
            prev_valid = buf_rows >= ((prior_cap - prior_n.unsqueeze(1)) * n_reg)
        else:
            prev_k_all = clean_prev_k[:, :, :0]
            prev_v_all = clean_prev_v[:, :, :0]
            prev_cos = sa_cos[:, :0]
            prev_sin = sa_sin[:, :0]
            prev_valid = torch.zeros((bsz, 0), dtype=torch.bool, device=dev)

        cur_reg_valid = torch.ones((bsz, n_reg), dtype=torch.bool, device=dev)
        mem_valid = torch.cat([prev_valid, cur_reg_valid], dim=1)
        reg_mem_mask = mem_valid.view(bsz, 1, 1, p_rows + n_reg).expand(-1, -1, n_reg, -1)
        reg_ca_mask = safe_src_valid.view(bsz, 1, 1, seq_m).expand(-1, -1, n_reg, -1)

        reg_hidden = self.registers.unsqueeze(0).expand(bsz, -1, -1)
        cur_k_layers: List[torch.Tensor] = []
        cur_v_layers: List[torch.Tensor] = []
        mem_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for l_idx, layer in enumerate(self.layers):
            assert isinstance(layer, _RekiExpertLayer)
            pk_l = prev_k_all[:, l_idx]
            pv_l = prev_v_all[:, l_idx]
            pk_rot = apply_partial_rope_cos_sin(pk_l, prev_cos, prev_sin) if p_rows > 0 else pk_l
            k_ca, v_ca = src_kvs[l_idx]
            reg_hidden, kr_pre, vr, mem_k, mem_v = layer.forward_registers(
                reg_hidden,
                pk_rot,
                pv_l,
                reg_sa_cos,
                reg_sa_sin,
                reg_ca_cos,
                reg_ca_sin,
                k_ca,
                v_ca,
                reg_mem_mask,
                reg_ca_mask,
            )
            cur_k_layers.append(kr_pre)
            cur_v_layers.append(vr)
            mem_kvs.append((mem_k, mem_v))

        if update_register_cache and cap > 0:
            cur_k_stack = torch.stack(cur_k_layers, dim=1)
            cur_v_stack = torch.stack(cur_v_layers, dim=1)
            shifted_k = torch.cat([clean_prev_k[:, :, n_reg:], cur_k_stack], dim=2)
            shifted_v = torch.cat([clean_prev_v[:, :, n_reg:], cur_v_stack], dim=2)
            shifted_n = (eff_n_valid.to(dtype=torch.int32) + 1).clamp_max(cap)
            next_epochs = torch.where(prompt_epochs > 0, prompt_epochs, prev_epochs)

            is_new_slow_frame = has_real_slow & (~same_slow_frame)
            match = stream_ids.unsqueeze(0) == torch.arange(self.stream_capacity, device=dev, dtype=torch.long).unsqueeze(1)
            match = match & is_new_slow_frame.unsqueeze(0)
            first_mask = match & (match.to(dtype=torch.int32).cumsum(dim=1) == 1)
            has_upd = first_mask.any(dim=1)
            w_f = first_mask.to(dtype=torch.float32)

            upd_k = torch.einsum("sb,blphd->slphd", w_f, shifted_k.float()).to(dtype=torch.bfloat16)
            upd_v = torch.einsum("sb,blphd->slphd", w_f, shifted_v.float()).to(dtype=torch.bfloat16)
            upd_n = torch.matmul(w_f, shifted_n.float()).round().to(dtype=torch.int32)
            upd_f = torch.matmul(w_f, slow_frame_ids.float()).round().to(dtype=torch.int32)
            upd_e = torch.matmul(w_f, next_epochs.float()).round().to(dtype=torch.int32)

            self.reg_cache_k.copy_(torch.where(has_upd.view(-1, 1, 1, 1, 1), upd_k, self.reg_cache_k))
            self.reg_cache_v.copy_(torch.where(has_upd.view(-1, 1, 1, 1, 1), upd_v, self.reg_cache_v))
            self.reg_cache_n_valid.copy_(torch.where(has_upd, upd_n, self.reg_cache_n_valid))
            self.reg_cache_last_frame.copy_(torch.where(has_upd, upd_f, self.reg_cache_last_frame))
            self.reg_cache_prompt_epoch.copy_(torch.where(has_upd, upd_e, self.reg_cache_prompt_epoch))

        act_valid = torch.ones((bsz, cs), dtype=torch.bool, device=dev)
        act_sa_mask = torch.cat([mem_valid, act_valid], dim=1).view(bsz, 1, 1, p_rows + n_reg + cs).expand(-1, -1, cs, -1)
        act_ca_mask = safe_src_valid.view(bsz, 1, 1, seq_m).expand(-1, -1, cs, -1)
        layer_mods_by_step, final_mods = self._compute_step_modulations(fast_obs)

        return (
            src_kvs,
            mem_kvs,
            act_sa_cos,
            act_sa_sin,
            act_ca_cos,
            act_ca_sin,
            act_sa_mask,
            act_ca_mask,
            layer_mods_by_step,
            final_mods,
        )

    def _step_velocity(
        self,
        x_t: torch.Tensor,
        step_idx: int,
        src_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
        mem_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
        act_sa_cos: torch.Tensor,
        act_sa_sin: torch.Tensor,
        act_ca_cos: torch.Tensor,
        act_ca_sin: torch.Tensor,
        act_sa_mask: torch.Tensor,
        act_ca_mask: torch.Tensor,
        layer_mods_by_step: List[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]],
        final_mods: List[torch.Tensor],
    ) -> torch.Tensor:
        bsz, horizon, act_d = x_t.shape
        if act_d < self.cfg.max_action_dim:
            x_padded = F.pad(x_t.float(), (0, self.cfg.max_action_dim - act_d), value=0.0)
        else:
            x_padded = x_t.float().clone()
            if self.action_dim < self.cfg.max_action_dim:
                x_padded[..., self.action_dim :] = 0.0

        action_hidden = _proj_fp32(self.action_in_proj, x_padded).to(dtype=torch.bfloat16)
        step_mods = layer_mods_by_step[step_idx]
        for l_idx, layer in enumerate(self.layers):
            assert isinstance(layer, _RekiExpertLayer)
            mod_sa, mod_ca, mod_mlp = step_mods[l_idx]
            mem_k, mem_v = mem_kvs[l_idx]
            k_ca, v_ca = src_kvs[l_idx]
            action_hidden = layer(
                action_hidden,
                mod_sa,
                mod_ca,
                mod_mlp,
                mem_k,
                mem_v,
                act_sa_cos,
                act_sa_sin,
                act_ca_cos,
                act_ca_sin,
                k_ca,
                v_ca,
                act_sa_mask,
                act_ca_mask,
            )
        normed_out, _ = self.final_norm.forward_action(action_hidden, final_mods[step_idx])
        vel_full = _proj_fp32(self.action_out_proj, normed_out).view(bsz, horizon, self.cfg.max_action_dim)
        return vel_full[..., : self.action_dim]

    def prepare_flow_velocity(
        self,
        fast_obs: torch.Tensor,
        state: SemanticStateView,
    ) -> Callable[[torch.Tensor, int], torch.Tensor]:
        packed_hidden, _ = state.read_hidden()
        ctx_tuple = self._prepare_reki_context(fast_obs, packed_hidden, update_register_cache=True)
        return lambda x_t, step: self._step_velocity(x_t, step, *ctx_tuple)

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
                dummy_hid[:, self.cfg.main_seq_len :, :] = 0.0
                dummy_hid[:, self.cfg.main_seq_len, : self.cfg.main_seq_len] = 1.0
            ctx_tuple = self._prepare_reki_context(dummy_obs, dummy_hid, update_register_cache=False)
            step_fn = lambda x_t, step: self._step_velocity(x_t, step, *ctx_tuple)
            self.integrate_flow(step_fn, dummy_noise)
            if p_len > 0:
                rtc_pref = torch.randn((bsz, p_len, self.action_dim), dtype=torch.bfloat16, device=device) * 0.3
                self.integrate_flow(step_fn, dummy_noise, frozen_prefix=rtc_pref)

        calibrate_fp8_submodules(self, _cal_pass)
        self.reset_episode()


def build_reki(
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
    chunk_size: Optional[int] = None,
    num_cameras: Optional[int] = None,
    camera_resolutions: Optional[Sequence[Tuple[int, int]]] = None,
    image_size: Optional[Union[int, Tuple[int, int]]] = None,
    num_inference_steps: Optional[int] = None,
    prompt_len: Optional[int] = None,
    rtc_conditioning_supported: Optional[bool] = None,
    **model_kwargs: Any,
) -> DualSystemDeployment:
    validate_fast_precision(fast_precision)
    ckpt_path = Path(checkpoint_dir) if checkpoint_dir is not None else None
    spec = RekiInferenceSpec.from_checkpoint(ckpt_path)

    if isinstance(prompt, str) and prompt_len is None:
        probe_cfg = RekiConfig.from_dict(
            config,
            checkpoint_dir=ckpt_path,
            spec=spec,
            embodiment_tag=embodiment_tag,
            num_cameras=num_cameras,
            camera_resolutions=camera_resolutions,
            image_size=image_size,
            fast_precision=fast_precision,
            **model_kwargs,
        )
        tok_dir = ckpt_path if (ckpt_path is not None and (ckpt_path / "tokenizer.json").is_file()) else None
        tok = load_hf_tokenizer(probe_cfg.vlm_model_id, checkpoint_dir=tok_dir)
        tok.no_padding()
        formatted = format_reki_prompt_text(
            prompt,
            prompt_verbosity=probe_cfg.prompt_verbosity,
            robot_type=probe_cfg.robot_type,
            fps=probe_cfg.prompt_fps,
            control_mode=probe_cfg.control_mode,
        )
        needed = len(tok.encode(formatted, add_special_tokens=False).ids) + 16
        if needed > probe_cfg.prompt_len:
            prompt_len = needed

    cfg = RekiConfig.from_dict(
        config,
        checkpoint_dir=ckpt_path,
        spec=spec,
        embodiment_tag=embodiment_tag,
        chunk_size=chunk_size,
        num_cameras=num_cameras,
        camera_resolutions=camera_resolutions,
        image_size=image_size,
        num_inference_steps=num_inference_steps,
        prompt_len=prompt_len,
        fast_precision=fast_precision,
        rtc_conditioning_supported=rtc_conditioning_supported,
        **model_kwargs,
    )

    ckpt_keys = (
        set(weights.keys())
        if weights is not None
        else (peek_checkpoint_keys(ckpt_path, strict=False) or set())
    )
    native_keys = any(k.startswith(("vlm.", "action_expert.")) for k in ckpt_keys)

    present_mlp_embs: set[str] = set()
    for k in ckpt_keys:
        marker = "state_mlps."
        pos = k.find(marker)
        if pos >= 0:
            rest = k[pos + len(marker) :]
            emb_name = rest.split(".", 1)[0]
            if emb_name:
                present_mlp_embs.add(emb_name)

    if ckpt_keys and cfg.state_encoding == "adaln" and present_mlp_embs:
        filtered_embs = tuple(
            (name, dim)
            for name, dim in cfg.state_mlp_embodiments
            if name == cfg.active_embodiment or name in present_mlp_embs
        )
        if filtered_embs != cfg.state_mlp_embodiments:
            cfg = replace(cfg, state_mlp_embodiments=filtered_embs)

    bound_embs = {name for name, _ in cfg.state_mlp_embodiments} if cfg.state_encoding == "adaln" else set()
    ignore_prefixes: List[str] = []
    for emb_name in sorted(present_mlp_embs):
        if emb_name not in bound_embs and emb_name != cfg.active_embodiment:
            ignore_prefixes.extend(
                (
                    f"model.vlm_with_expert.state_mlps.{emb_name}.",
                    f"vlm_with_expert.state_mlps.{emb_name}.",
                    f"state_mlps.{emb_name}.",
                )
            )
    if cfg.state_encoding == "none":
        ignore_prefixes.extend(
            (
                "model.vlm_with_expert.state_mlps.",
                "vlm_with_expert.state_mlps.",
                "state_mlps.",
                "model.state_adaln_proj.",
                "state_adaln_proj.",
            )
        )

    dep = build_dual_system(
        num_slow_layers=cfg.num_layers,
        make_slow_stage=lambda lo, hi, is_first, is_last, dev: RekiSlowStage(
            cfg,
            checkpoint_dir=ckpt_path,
            layer_start=lo,
            layer_end=hi,
            is_first_stage=is_first,
            is_last_stage=is_last,
            native_weight_keys=native_keys,
            device=dev,
        ),
        make_fast_head=lambda dev, init_rnd: RekiFastHead(
            cfg,
            fast_precision=fast_precision,
            init_random_weights=init_rnd,
            native_weight_keys=native_keys,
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
        model_name="reki",
        ignore_weight_prefixes=tuple(ignore_prefixes),
    )
    fast_refs = [weakref.ref(fh) for fh in dep.fast_shards if isinstance(fh, RekiFastHead)]
    for rep in dep.slow_replicas:
        for stg in rep:
            if isinstance(stg, RekiSlowStage) and stg.is_first_stage:
                stg._linked_fast_heads = list(fast_refs)
    return dep
