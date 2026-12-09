from __future__ import annotations

from contextlib import contextmanager, nullcontext
import itertools
import math
from typing import Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..channel import SemanticStateView, TemporalChannel, _ensure_custom_ops, _load_ext, mark_sliceable
from .base import FastHead, validate_fast_precision
from .hub import WeightBinder


def require_fp8_device(device: Union[str, torch.device]) -> None:
    dev = torch.device(device)
    if dev.type != "cuda":
        raise RuntimeError(f"fast_precision='fp8' requires a CUDA device, got {dev}")
    major, minor = torch.cuda.get_device_capability(dev)
    if (major, minor) < (8, 9):
        raise RuntimeError(
            f"fast_precision='fp8' requires Ada Lovelace (sm_89) or Hopper (sm_90+) Tensor Cores, "
            f"got sm_{major}{minor} on {dev}"
        )


class FP8Linear(nn.Module):
    """BF16 or per-channel-weight FP8 (float8_e4m3fn) Linear layer for CUDA Graph Fast heads."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        use_fp8: bool = False,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_fp8 = use_fp8 and (in_features % 16 == 0) and (out_features % 16 == 0)
        if use_fp8 and not self.use_fp8:
            raise ValueError(
                f"FP8Linear requires in_features ({in_features}) and out_features ({out_features}) "
                f"to be multiples of 16"
            )
        dev = torch.device(device) if device is not None else torch.device("cpu")
        if self.use_fp8 and dev.type == "cuda":
            require_fp8_device(dev)

        if self.use_fp8:
            self.register_parameter("weight", None)
            init_w = torch.empty((out_features, in_features), dtype=torch.float32, device=dev)
            nn.init.normal_(init_w, mean=0.0, std=0.02)
            ch_s = (init_w.abs().amax(dim=1, keepdim=True) * (1.0 / 448.0)).clamp_min(1e-12)
            qf = (init_w / ch_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            self.register_buffer("w_fp8", qf)
            self.register_buffer("unit_scale", torch.ones((1,), dtype=torch.float32, device=dev))
            self.register_buffer("w_chan_scale", ch_s.t().to(torch.bfloat16).contiguous())
            self.register_buffer("act_scale", torch.full((1,), 8.0 / 448.0, dtype=torch.float32, device=dev))
            self.register_buffer("inv_act_scale", torch.full((1,), 448.0 / 8.0, dtype=torch.float32, device=dev))
        else:
            self.weight = nn.Parameter(
                torch.empty((out_features, in_features), dtype=torch.bfloat16, device=dev),
                requires_grad=False,
            )
            nn.init.normal_(self.weight, mean=0.0, std=0.02)

        if bias:
            self.bias = nn.Parameter(
                torch.zeros((out_features,), dtype=torch.bfloat16, device=dev),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

        self._calibrating: bool = False
        self._obs_amax: float = 0.0

    @torch.no_grad()
    def set_weight(self, weight_bf16: torch.Tensor, bias_bf16: Optional[torch.Tensor] = None) -> None:
        dev = self.w_fp8.device if self.use_fp8 else self.weight.device
        w = weight_bf16.to(device=dev, dtype=torch.bfloat16)
        if w.shape != (self.out_features, self.in_features):
            raise ValueError(
                f"Expected weight shape {(self.out_features, self.in_features)}, got {tuple(w.shape)}"
            )
        if self.use_fp8:
            if dev.type == "cuda":
                require_fp8_device(dev)
            w_f32 = w.float()
            ch_s = (w_f32.abs().amax(dim=1, keepdim=True) * (1.0 / 448.0)).clamp_min(1e-12)
            qf = (w_f32 / ch_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            self.w_fp8.copy_(qf)
            self.unit_scale.fill_(1.0)
            self.w_chan_scale.copy_(ch_s.t().to(torch.bfloat16))
        else:
            self.weight.copy_(w)

        if bias_bf16 is not None:
            if self.bias is None:
                raise ValueError("Bias tensor provided to FP8Linear initialized with bias=False")
            if tuple(bias_bf16.shape) != tuple(self.bias.shape):
                raise ValueError(
                    f"Expected bias shape {tuple(self.bias.shape)}, got {tuple(bias_bf16.shape)}"
                )
            self.bias.copy_(bias_bf16.to(device=dev, dtype=torch.bfloat16))

    @torch.no_grad()
    def begin_calibration(self) -> None:
        if self.use_fp8:
            require_fp8_device(self.w_fp8.device)
            self._calibrating = True
            self._obs_amax = 0.0
            self.act_scale.fill_(8.0 / 448.0)
            self.inv_act_scale.fill_(448.0 / 8.0)

    @torch.no_grad()
    def finish_calibration(self) -> None:
        if self.use_fp8 and self._calibrating:
            self._calibrating = False
            # float8_e4m3fn is floating-point (4-bit exponent, 3-bit mantissa), so 1.6x range headroom
            # prevents outlier clipping on unseen observations without sacrificing mantissa precision.
            s = max(self._obs_amax * 1.6 / 448.0, 1e-4)
            self.act_scale.fill_(s)
            self.inv_act_scale.fill_(1.0 / s)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_fp8:
            return F.linear(x, self.weight, self.bias)
        if self._calibrating:
            cur = float(x.detach().abs().amax().item())
            if cur > self._obs_amax:
                self._obs_amax = cur
        orig_shape = x.shape[:-1]
        x_2d = x.reshape(-1, self.in_features)
        x_fp8 = (x_2d.float() * self.inv_act_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out_2d = torch._scaled_mm(
            x_fp8,
            self.w_fp8.t(),
            scale_a=self.act_scale,
            scale_b=self.unit_scale,
            out_dtype=torch.bfloat16,
        )
        out_2d = out_2d * self.w_chan_scale
        if self.bias is not None:
            out_2d = out_2d + self.bias
        return out_2d.view(*orig_shape, self.out_features)


@contextmanager
def deterministic_calibration_rng(devices: Sequence[Union[int, torch.device]] = ()) -> Iterator[None]:
    """Scopes CPU and CUDA RNGs to a fixed seed (0) so FP8 calibration scales are 100% reproducible."""
    cuda_devs = sorted(
        {
            int(d) if isinstance(d, int) else (d.index or 0)
            for d in devices
            if isinstance(d, int) or torch.device(d).type == "cuda"
        }
    )
    with torch.random.fork_rng(devices=cuda_devs), torch.no_grad():
        torch.manual_seed(0)
        for d in cuda_devs:
            torch.cuda.default_generators[d].manual_seed(0)
        yield


def calibrate_fp8_submodules(root: nn.Module, run_fn) -> None:
    fp8_mods = [m for m in root.modules() if isinstance(m, FP8Linear) and m.use_fp8]
    if not fp8_mods:
        return
    cuda_devs = sorted({m.w_fp8.device.index or 0 for m in fp8_mods if m.w_fp8.is_cuda})
    for m in fp8_mods:
        m.begin_calibration()
    try:
        with deterministic_calibration_rng(cuda_devs):
            run_fn()
    finally:
        for m in fp8_mods:
            m.finish_calibration()


class _SlowCalibrationCapture:
    """Collects 1-frame Slow KV or Hidden outputs across pipeline stages for realistic FP8 calibration."""

    def __init__(self, layers: int) -> None:
        self.k_layers: List[Optional[torch.Tensor]] = [None] * layers
        self.v_layers: List[Optional[torch.Tensor]] = [None] * layers
        self.hidden: Optional[torch.Tensor] = None
        self.prompt_slot_ids: Optional[torch.Tensor] = None
        self.seq_lens: Optional[torch.Tensor] = None
        self._probe_mode: bool = False

    def write_layer_kv(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> None:
        self.k_layers[layer_idx] = k.detach()
        self.v_layers[layer_idx] = v.detach()

    def write_hidden_state(self, hidden: torch.Tensor) -> None:
        self.hidden = hidden.detach()


def _make_structured_calibration_obs(
    batch_size: int,
    obs_shape: Tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    """Synthesizes deterministic multi-scale spatial scenes so ViT/SigLIP patch norms match real camera images."""
    gen = torch.Generator(device="cpu").manual_seed(0)
    if len(obs_shape) >= 3 and obs_shape[-3] == 3 and obs_shape[-2] >= 8 and obs_shape[-1] >= 8:
        H, W = int(obs_shape[-2]), int(obs_shape[-1])
        lead = (batch_size, *obs_shape[:-3])
        n_cams = int(obs_shape[0]) if len(obs_shape) == 4 else 1
        n_imgs = math.prod(lead)
        yy = torch.linspace(0.0, 1.0, H, dtype=torch.float32).view(1, H, 1)
        xx = torch.linspace(0.0, 1.0, W, dtype=torch.float32).view(1, 1, W)
        imgs = torch.empty((n_imgs, 3, H, W), dtype=torch.float32)
        for i in range(n_imgs):
            # Include an inactive zero-padded camera slot on multi-camera setups (common in LIBERO / ALOHA)
            if n_cams >= 3 and (i % n_cams) == (n_cams - 1) and ((i // n_cams) % 2 == 0):
                imgs[i].zero_()
                continue
            mode = (i // max(1, n_cams)) % 4
            c1 = torch.rand((3, 1, 1), generator=gen)
            c2 = torch.rand((3, 1, 1), generator=gen)
            if mode == 0:
                bg = 0.75 * yy + 0.20 * xx
                mask = (((xx - 0.45) ** 2 + (yy - 0.55) ** 2) < 0.04).float()
                im = bg * c1 + mask * (c2 - bg * c1)
            elif mode == 1:
                bg = 0.15 + 0.30 * (1.0 - yy)
                mask = ((xx > 0.25) & (xx < 0.75) & (yy > 0.30) & (yy < 0.80)).float()
                im = bg * c1 + mask * (0.9 * c2)
            elif mode == 2:
                gh, gw = max(2, min(6, H // 4)), max(2, min(6, W // 4))
                im = F.interpolate(
                    torch.rand((1, 3, gh, gw), generator=gen),
                    size=(H, W),
                    mode="bilinear",
                    align_corners=False,
                )[0]
            else:
                gh, gw = max(2, min(12, H // 2)), max(2, min(12, W // 2))
                coarse = F.interpolate(
                    torch.rand((1, 3, max(2, gh // 2), max(2, gw // 2)), generator=gen),
                    size=(H, W),
                    mode="bilinear",
                    align_corners=False,
                )[0]
                fine = F.interpolate(
                    torch.rand((1, 3, gh, gw), generator=gen),
                    size=(H, W),
                    mode="bilinear",
                    align_corners=False,
                )[0]
                im = 0.7 * coarse + 0.3 * fine
            imgs[i] = (im + 0.02 * torch.randn((3, H, W), generator=gen)).clamp(0.0, 1.0)
        return imgs.view(*lead, 3, H, W).to(device=device, dtype=torch.bfloat16).contiguous()
    return (
        torch.rand((batch_size, *obs_shape), generator=gen, dtype=torch.float32)
        .to(device=device, dtype=torch.bfloat16)
        .contiguous()
    )


@torch.no_grad()
def capture_slow_calibration_sample(
    slow_stages: Sequence[nn.Module],
    channel: TemporalChannel,
    obs_shape: Tuple[int, ...],
    batch_size: int = 4,
    *,
    calibration_obs: Optional[torch.Tensor] = None,
) -> Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor]]:
    """Runs real or structured synthetic observations through Slow stages to capture realistic KV/Hidden magnitudes."""
    first_t = next(itertools.chain(slow_stages[0].parameters(), slow_stages[0].buffers()))
    if calibration_obs is not None:
        if calibration_obs.ndim != len(obs_shape) + 1 or calibration_obs.shape[1:] != tuple(obs_shape):
            raise ValueError(
                f"Expected calibration_obs with shape [B, *{tuple(obs_shape)}], got {tuple(calibration_obs.shape)}"
            )
        if calibration_obs.dtype == torch.uint8:
            x = calibration_obs.to(device=first_t.device, dtype=torch.bfloat16).mul_(1.0 / 255.0).contiguous()
        elif calibration_obs.is_floating_point():
            x = calibration_obs.to(device=first_t.device, dtype=torch.bfloat16).contiguous()
        else:
            raise TypeError(f"calibration_obs must be uint8 or floating-point tensor, got {calibration_obs.dtype}")
        batch_size = int(x.size(0))
        if batch_size < 1:
            raise ValueError("calibration_obs batch dimension must be >= 1")
    else:
        x = _make_structured_calibration_obs(batch_size, obs_shape, first_t.device)

    s0 = slow_stages[0]
    if hasattr(s0, "get_stream_prompt_meta"):
        cal_seq_len, active_row = s0.get_stream_prompt_meta(0)  # type: ignore[operator]
    else:
        cal_seq_len, active_row = channel.max_seq_len, 0

    saved_lang_row: Optional[torch.Tensor] = None
    lang_buf = getattr(s0, "lang_embeds", None)
    emb_cpu = getattr(s0, "_embed_weight_cpu", None)
    if (
        isinstance(lang_buf, torch.Tensor)
        and lang_buf.ndim == 3
        and 0 <= int(active_row) < lang_buf.size(0)
        and isinstance(emb_cpu, torch.Tensor)
        and emb_cpu.ndim == 2
        and emb_cpu.size(0) > 1
        and emb_cpu.size(1) == lang_buf.size(2)
        and bool((lang_buf[int(active_row)].abs().amax() == 0).item())
    ):
        saved_lang_row = lang_buf[int(active_row)].clone()
        n_fill = min(int(lang_buf.size(1)), 24)
        tok_idx = (torch.arange(n_fill, dtype=torch.long) % (emb_cpu.size(0) - 1)) + 1
        lang_buf[int(active_row), :n_fill].copy_(
            emb_cpu.index_select(0, tok_idx).to(device=lang_buf.device, dtype=lang_buf.dtype)
        )

    try:
        cap = _SlowCalibrationCapture(channel.layers)
        cap.prompt_slot_ids = torch.full((batch_size,), int(active_row), dtype=torch.int64, device=first_t.device)
        cap.seq_lens = torch.full((batch_size,), int(cal_seq_len), dtype=torch.int32, device=first_t.device)
        for stg in slow_stages:
            stg_t = next(itertools.chain(stg.parameters(), stg.buffers()))
            if cap.prompt_slot_ids is not None and cap.prompt_slot_ids.device != stg_t.device:
                cap.prompt_slot_ids = cap.prompt_slot_ids.to(device=stg_t.device)
            if cap.seq_lens is not None and cap.seq_lens.device != stg_t.device:
                cap.seq_lens = cap.seq_lens.to(device=stg_t.device)
            with (torch.cuda.device(stg_t.device) if stg_t.is_cuda else nullcontext()):
                x = stg(x.to(device=stg_t.device, dtype=torch.bfloat16), cap)
        if channel.mode == "kv":
            if any(t is None for t in cap.k_layers) or any(t is None for t in cap.v_layers):
                return None, None
            k_all = torch.stack([t.cpu() for t in cap.k_layers if t is not None], dim=0)
            v_all = torch.stack([t.cpu() for t in cap.v_layers if t is not None], dim=0)
            return (k_all, v_all), None
        if cap.hidden is not None:
            return None, cap.hidden.cpu()
        return None, None
    finally:
        if saved_lang_row is not None and isinstance(lang_buf, torch.Tensor):
            lang_buf[int(active_row)].copy_(saved_lang_row)


def apply_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    unit_offset: bool = False,
) -> torch.Tensor:
    """Applies FP32-variance RMSNorm (or unit-offset GemmaRMSNorm when ``unit_offset=True``)."""
    if x.is_cuda and x.dtype == torch.bfloat16 and not torch.compiler.is_compiling():
        xc = x.contiguous()
        out = torch.empty_like(xc)
        _load_ext().fused_rmsnorm(xc, weight.contiguous(), out, eps, unit_offset)
        return out
    x_f = x.float()
    normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    w_f = (1.0 + weight.float()) if unit_offset else weight.float()
    return (normed * w_f).to(dtype=x.dtype)


class RMSNorm(nn.Module):
    """Standard float32-variance RMSNorm (Qwen3, SmolLM2, Llama)."""

    def __init__(self, dim: int, eps: float = 1e-6, device: Optional[Union[str, torch.device]] = None) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones((dim,), dtype=torch.bfloat16, device=device), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return apply_rmsnorm(x, self.weight, eps=self.eps, unit_offset=False)


class GemmaRMSNorm(nn.Module):
    """Gemma / PaliGemma unit-offset RMSNorm: normed * (1.0 + weight)."""

    def __init__(self, dim: int, eps: float = 1e-6, device: Optional[Union[str, torch.device]] = None) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros((dim,), dtype=torch.bfloat16, device=device), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return apply_rmsnorm(x, self.weight, eps=self.eps, unit_offset=True)


def apply_ada_rmsnorm_modulation(
    x: torch.Tensor,
    mod: torch.Tensor,
    *,
    eps: float = 1e-6,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Applies FP32-variance Adaptive RMSNorm ``(weight * normed) * (1 + scale) + shift`` from packed ``mod``."""
    dim = x.size(-1)
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and x.ndim == 3
        and mod.dtype in (torch.bfloat16, torch.float32)
        and (mod.ndim == 2 or (mod.ndim == 3 and mod.size(1) == 1))
        and not torch.compiler.is_compiling()
    ):
        xc = x.contiguous()
        out = torch.empty_like(xc)
        wc = weight.contiguous() if weight is not None else None
        _load_ext().fused_ada_rmsnorm(xc, mod.contiguous(), wc, out, eps, 0, dim)
        return out
    m3 = mod.unsqueeze(1) if mod.ndim == 2 else mod
    scale = m3[..., :dim].float()
    shift = m3[..., dim : 2 * dim].float()
    x_f = x.float()
    normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        normed = normed * weight.float()
    return (normed * (1.0 + scale) + shift).to(dtype=x.dtype)


class AdaRMSNorm(nn.Module):
    """Adaptive RMSNorm with gated residual modulation used in pi0.5 Gemma Action Expert."""

    def __init__(
        self,
        dim: int,
        cond_dim: int,
        eps: float = 1e-6,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.cond_dim = cond_dim
        self.eps = eps
        self.dense = nn.Linear(cond_dim, dim * 3, bias=True, device=device, dtype=torch.bfloat16)
        self.dense.requires_grad_(False)
        nn.init.zeros_(self.dense.weight)
        nn.init.zeros_(self.dense.bias)

    def project_modulation(self, cond: torch.Tensor) -> torch.Tensor:
        return self.dense(cond)

    def forward(self, x: torch.Tensor, mod: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        m3 = mod.unsqueeze(1) if mod.ndim == 2 else mod
        out = apply_ada_rmsnorm_modulation(x, m3, eps=self.eps)
        return out, m3[..., 2 * self.dim :]


def build_rope_1d_cos_sin(
    positions: torch.Tensor,
    dim: int,
    *,
    rope_theta: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precomputes half-split 1D RoPE ``(cos, sin)`` in float32 for ``positions`` ``[S]`` or ``[B, S]``."""
    d_half = dim // 2
    freq_seq = torch.arange(d_half, device=positions.device, dtype=torch.float32) / float(d_half)
    inv_freq = rope_theta ** (-freq_seq)
    if positions.ndim == 1:
        angles = positions.float().unsqueeze(0).unsqueeze(-1) * inv_freq.view(1, 1, -1)
    else:
        angles = positions.float().unsqueeze(-1) * inv_freq.view(1, 1, -1)
    angles_full = torch.cat([angles, angles], dim=-1)
    return torch.cos(angles_full), torch.sin(angles_full)


def apply_rope_cos_sin(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Applies full half-split RoPE to ``[B, S, H, D]`` using precomputed ``cos``/``sin`` ``[1|B, S, D]`` or ``[S, D]``."""
    if cos.size(-1) != x.size(-1) or sin.size(-1) != x.size(-1):
        raise ValueError(
            f"apply_rope_cos_sin expects cos/sin last dim == head_dim ({x.size(-1)}), "
            f"got cos={tuple(cos.shape)}, sin={tuple(sin.shape)}"
        )
    return apply_partial_rope_cos_sin(x, cos, sin)


def sinusoidal_time_embedding(
    timestep: torch.Tensor,
    dim: int,
    *,
    min_period: float = 0.004,
    max_period: float = 4.0,
) -> torch.Tensor:
    """Continuous sinusoidal flow-matching timestep embedding [B, dim] in float32."""
    half = dim // 2
    fraction = torch.linspace(0.0, 1.0, half, dtype=torch.float32, device=timestep.device)
    period = min_period * ((max_period / min_period) ** fraction)
    angles = timestep.float().unsqueeze(-1) * (2.0 * math.pi / period).unsqueeze(0)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


def merge_suffix_self_attention(
    q: torch.Tensor,
    k_suf: torch.Tensor,
    v_suf: torch.Tensor,
    out_pre: torch.Tensor,
    lse_pre: torch.Tensor,
    *,
    causal: bool = False,
    state_token_prefix: bool = False,
) -> torch.Tensor:
    """Computes GQA suffix self-attention and merges it with Paged TSC prefix attention via exact FP32 LSE."""
    if causal and state_token_prefix:
        raise ValueError("causal and state_token_prefix cannot both be True")
    B, Q_len, H_q, D = q.shape
    H_kv = k_suf.size(2)
    if (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and k_suf.dtype == torch.bfloat16
        and v_suf.dtype == torch.bfloat16
        and out_pre.dtype == torch.bfloat16
        and lse_pre.dtype == torch.float32
        and D in (64, 128, 256)
        and Q_len <= 128
        and H_kv >= 1
        and (H_q % H_kv) == 0
    ):
        _ensure_custom_ops()
        mask_mode = 2 if state_token_prefix else (1 if causal else 0)
        return torch.ops.duort.fused_suffix_attn_lse_merge(
            q.contiguous(),
            k_suf.contiguous(),
            v_suf.contiguous(),
            out_pre.contiguous(),
            lse_pre.contiguous(),
            mask_mode,
        )

    groups = H_q // H_kv
    scale = 1.0 / math.sqrt(D)
    if groups > 1:
        k_full = k_suf.unsqueeze(3).expand(B, Q_len, H_kv, groups, D).reshape(B, Q_len, H_q, D)
        v_full = v_suf.unsqueeze(3).expand(B, Q_len, H_kv, groups, D).reshape(B, Q_len, H_q, D)
    else:
        k_full = k_suf
        v_full = v_suf

    if state_token_prefix:
        out_st = v_full[:, :1]
        lse_st = (q[:, :1].float() * k_full[:, :1].float()).sum(dim=-1) * scale
        if Q_len == 1:
            out_suf, lse_suf = out_st, lse_st
        elif q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
            out_act_t, lse_act_t, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
                q[:, 1:].transpose(1, 2).contiguous(),
                k_full.transpose(1, 2).contiguous(),
                v_full.transpose(1, 2).contiguous(),
                0.0,
                False,
                False,
                scale=scale,
            )
            out_suf = torch.cat([out_st, out_act_t.transpose(1, 2)], dim=1)
            lse_suf = torch.cat([lse_st, lse_act_t.transpose(1, 2)], dim=1)
        else:
            scores = (
                torch.matmul(q[:, 1:].transpose(1, 2).float(), k_full.transpose(1, 2).float().transpose(-1, -2))
                * scale
            )
            lse_act = torch.logsumexp(scores, dim=-1).transpose(1, 2)
            probs = torch.softmax(scores, dim=-1)
            out_act = torch.matmul(probs, v_full.transpose(1, 2).float()).transpose(1, 2).to(dtype=v_full.dtype)
            out_suf = torch.cat([out_st, out_act], dim=1)
            lse_suf = torch.cat([lse_st, lse_act], dim=1)
    elif q.is_cuda and q.dtype in (torch.bfloat16, torch.float16):
        attn_out, lse_t, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q.transpose(1, 2).contiguous(),
            k_full.transpose(1, 2).contiguous(),
            v_full.transpose(1, 2).contiguous(),
            0.0,
            causal,
            False,
            scale=scale,
        )
        out_suf = attn_out.transpose(1, 2)
        lse_suf = lse_t.transpose(1, 2)
    else:
        scores = torch.matmul(q.transpose(1, 2).float(), k_full.transpose(1, 2).float().transpose(-1, -2)) * scale
        if causal and Q_len > 1:
            mask = torch.triu(torch.ones((Q_len, Q_len), dtype=torch.bool, device=q.device), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
        lse_suf = torch.logsumexp(scores, dim=-1).transpose(1, 2)
        probs = torch.softmax(scores, dim=-1)
        out_suf = torch.matmul(probs, v_full.transpose(1, 2).float()).transpose(1, 2).to(dtype=v_full.dtype)

    m = torch.maximum(lse_pre, lse_suf)
    wa = torch.exp(lse_pre - m).unsqueeze(-1)
    wb = torch.exp(lse_suf - m).unsqueeze(-1)
    merged = (wa * out_pre.float() + wb * out_suf.float()) / (wa + wb)
    return merged.to(dtype=q.dtype)


class SigLIPEncoderLayer(nn.Module):
    """Standard SigLIP / ViT bidirectional encoder block with micro-sliceable boundary."""

    def __init__(
        self,
        hidden_size: int = 1152,
        num_heads: int = 16,
        intermediate_size: int = 4304,
        eps: float = 1e-6,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.layer_norm1 = nn.LayerNorm(hidden_size, eps=eps, device=device, dtype=torch.bfloat16)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=True, device=device, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=True, device=device, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=True, device=device, dtype=torch.bfloat16)
        self.out_proj = mark_sliceable(
            nn.Linear(hidden_size, hidden_size, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.layer_norm2 = nn.LayerNorm(hidden_size, eps=eps, device=device, dtype=torch.bfloat16)
        self.fc1 = mark_sliceable(
            nn.Linear(hidden_size, intermediate_size, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.fc2 = mark_sliceable(
            nn.Linear(intermediate_size, hidden_size, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        h = self.layer_norm1(x)
        q = self.q_proj(h).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, S, self.hidden_size)
        x = x + self.out_proj(attn)
        h2 = F.gelu(self.fc1(self.layer_norm2(x)), approximate="tanh")
        return x + self.fc2(h2)


class SigLIPVisionTower(nn.Module):
    """Multi-camera SigLIP Vision Tower (used by PaliGemma, GR00T Eagle2, and SmolVLM2)."""

    def __init__(
        self,
        *,
        hidden_size: int = 1152,
        intermediate_size: int = 4304,
        num_layers: int = 27,
        num_heads: int = 16,
        image_size: int = 224,
        patch_size: int = 14,
        eps: float = 1e-6,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2

        in_patch_dim = 3 * patch_size * patch_size
        self.patch_embedding = mark_sliceable(
            nn.Linear(in_patch_dim, hidden_size, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.position_embedding = nn.Embedding(
            self.num_patches, hidden_size, device=device, dtype=torch.bfloat16
        )
        self.layers = nn.ModuleList(
            [
                mark_sliceable(
                    SigLIPEncoderLayer(
                        hidden_size=hidden_size,
                        num_heads=num_heads,
                        intermediate_size=intermediate_size,
                        eps=eps,
                        device=device,
                    )
                )
                for _ in range(num_layers)
            ]
        )
        self.post_layernorm = nn.LayerNorm(hidden_size, eps=eps, device=device, dtype=torch.bfloat16)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.param(
            "embeddings.patch_embedding.weight",
            self.patch_embedding.weight,
            transform=lambda w: w.reshape(self.hidden_size, -1) if w.ndim > 2 and w.size(0) == self.hidden_size else w,
        )
        binder.param("embeddings.patch_embedding.bias", self.patch_embedding.bias)
        binder.sub("embeddings.position_embedding", self.position_embedding)
        for idx, blk in enumerate(self.layers):
            lp = f"encoder.layers.{idx}"
            binder.sub(f"{lp}.layer_norm1", blk.layer_norm1)
            binder.sub(f"{lp}.layer_norm2", blk.layer_norm2)
            binder.sub(f"{lp}.self_attn.q_proj", blk.q_proj)
            binder.sub(f"{lp}.self_attn.k_proj", blk.k_proj)
            binder.sub(f"{lp}.self_attn.v_proj", blk.v_proj)
            binder.sub(f"{lp}.self_attn.out_proj", blk.out_proj)
            binder.sub(f"{lp}.mlp.fc1", blk.fc1)
            binder.sub(f"{lp}.mlp.fc2", blk.fc2)
        binder.sub("post_layernorm", self.post_layernorm)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encodes [B, num_cams, 3, H, W] in [0, 1] -> [B, num_cams, num_patches, hidden_size]."""
        images = images * 2.0 - 1.0
        B, Cams, C, H, W = images.shape
        p = self.patch_size
        gh, gw = H // p, W // p
        flat_patches = (
            images.reshape(B * Cams, C, gh, p, gw, p)
            .permute(0, 2, 4, 1, 3, 5)
            .reshape(B * Cams, gh * gw, C * p * p)
        )
        x = self.patch_embedding(flat_patches) + self.position_embedding.weight.unsqueeze(0)
        for blk in self.layers:
            x = blk(x)
        x = self.post_layernorm(x)
        return x.view(B, Cams, self.num_patches, self.hidden_size)


class Qwen3VLVisionPatchMerger(nn.Module):
    """Spatial 2x2 patch merger (and DeepStack intermediate merger) for Qwen3-VL vision encoders."""

    def __init__(
        self,
        hidden_size: int = 1024,
        out_hidden_size: int = 2048,
        spatial_merge_size: int = 2,
        *,
        use_postshuffle_norm: bool = False,
        eps: float = 1e-6,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.merged_dim = hidden_size * (spatial_merge_size ** 2)
        self.out_hidden_size = out_hidden_size
        self.use_postshuffle_norm = use_postshuffle_norm
        norm_dim = self.merged_dim if use_postshuffle_norm else hidden_size
        self.norm = nn.LayerNorm(norm_dim, eps=eps, device=device, dtype=torch.bfloat16)
        self.linear_fc1 = mark_sliceable(
            nn.Linear(self.merged_dim, self.merged_dim, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.linear_fc2 = mark_sliceable(
            nn.Linear(self.merged_dim, out_hidden_size, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_imgs = x.size(0)
        h = self.norm(x.reshape(-1, self.merged_dim)) if self.use_postshuffle_norm else self.norm(x).reshape(-1, self.merged_dim)
        return self.linear_fc2(F.gelu(self.linear_fc1(h))).view(n_imgs, -1, self.out_hidden_size)


class Qwen3VLVisionBlock(nn.Module):
    """Bidirectional Qwen3-VL ViT block with 2D axial RoPE and micro-sliceable boundary."""

    def __init__(
        self,
        hidden_size: int = 1024,
        num_heads: int = 16,
        intermediate_size: int = 4096,
        eps: float = 1e-6,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.norm1 = nn.LayerNorm(hidden_size, eps=eps, device=device, dtype=torch.bfloat16)
        self.qkv = mark_sliceable(
            nn.Linear(hidden_size, hidden_size * 3, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.proj = mark_sliceable(
            nn.Linear(hidden_size, hidden_size, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.norm2 = nn.LayerNorm(hidden_size, eps=eps, device=device, dtype=torch.bfloat16)
        self.linear_fc1 = mark_sliceable(
            nn.Linear(hidden_size, intermediate_size, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.linear_fc2 = mark_sliceable(
            nn.Linear(intermediate_size, hidden_size, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("norm1", self.norm1)
        binder.sub("norm2", self.norm2)
        binder.sub("attn.qkv", self.qkv)
        binder.sub("attn.proj", self.proj)
        binder.sub("mlp.linear_fc1", self.linear_fc1)
        binder.sub("mlp.linear_fc2", self.linear_fc2)

    def forward(self, x: torch.Tensor, rot_cos: torch.Tensor, rot_sin: torch.Tensor) -> torch.Tensor:
        N, S, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(N, S, 3, self.num_heads, self.head_dim).unbind(2)
        q = apply_rope_cos_sin(q, rot_cos, rot_sin)
        k = apply_rope_cos_sin(k, rot_cos, rot_sin)
        attn = (
            F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            .transpose(1, 2)
            .reshape(N, S, D)
        )
        x = x + self.proj(attn)
        return x + self.linear_fc2(F.gelu(self.linear_fc1(self.norm2(x)), approximate="tanh"))


class Qwen3VLVisionTower(nn.Module):
    """Multi-camera Qwen3-VL / Cosmos-Reason2 vision encoder with 2x2 merging and DeepStack features."""

    def __init__(
        self,
        *,
        hidden_size: int = 1024,
        out_hidden_size: int = 2048,
        intermediate_size: int = 4096,
        num_layers: int = 24,
        num_heads: int = 16,
        image_size: Union[int, Tuple[int, int]] = 256,
        patch_size: int = 16,
        spatial_merge_size: int = 2,
        temporal_patch_size: int = 2,
        num_position_embeddings: int = 2304,
        deepstack_visual_indexes: Sequence[int] = (5, 11, 17),
        rope_theta: float = 10000.0,
        eps: float = 1e-6,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        factor = patch_size * spatial_merge_size
        if isinstance(image_size, int):
            img_h, img_w = image_size, image_size
        else:
            if len(image_size) != 2:
                raise ValueError(f"Expected image_size int or (H, W), got {image_size!r}")
            img_h, img_w = int(image_size[0]), int(image_size[1])
        if img_h <= 0 or img_w <= 0 or img_h % factor != 0 or img_w % factor != 0:
            raise ValueError(
                f"image_size ({image_size}) must be positive and divisible by patch_size * spatial_merge_size ({factor})"
            )
        side = int(math.isqrt(num_position_embeddings))
        if side * side != num_position_embeddings:
            raise ValueError(f"num_position_embeddings ({num_position_embeddings}) must be a perfect square")

        self.hidden_size = hidden_size
        self.out_hidden_size = out_hidden_size
        self.image_size = image_size
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.temporal_patch_size = temporal_patch_size
        self.grid_h = img_h // patch_size
        self.grid_w = img_w // patch_size
        self.num_patches = self.grid_h * self.grid_w
        self.num_merged_patches = self.num_patches // (spatial_merge_size ** 2)
        self.deepstack_visual_indexes = tuple(int(i) for i in deepstack_visual_indexes)

        in_patch_dim = 3 * temporal_patch_size * patch_size * patch_size
        self.patch_embed = mark_sliceable(
            nn.Linear(in_patch_dim, hidden_size, bias=True, device=device, dtype=torch.bfloat16)
        )
        self.pos_embed = nn.Embedding(num_position_embeddings, hidden_size, device=device, dtype=torch.bfloat16)
        self.blocks = nn.ModuleList(
            [
                mark_sliceable(
                    Qwen3VLVisionBlock(
                        hidden_size=hidden_size,
                        num_heads=num_heads,
                        intermediate_size=intermediate_size,
                        eps=eps,
                        device=device,
                    )
                )
                for _ in range(num_layers)
            ]
        )
        self.merger = mark_sliceable(
            Qwen3VLVisionPatchMerger(
                hidden_size=hidden_size,
                out_hidden_size=out_hidden_size,
                spatial_merge_size=spatial_merge_size,
                use_postshuffle_norm=False,
                eps=eps,
                device=device,
            )
        )
        self.deepstack_mergers = nn.ModuleList(
            [
                mark_sliceable(
                    Qwen3VLVisionPatchMerger(
                        hidden_size=hidden_size,
                        out_hidden_size=out_hidden_size,
                        spatial_merge_size=spatial_merge_size,
                        use_postshuffle_norm=True,
                        eps=eps,
                        device=device,
                    )
                )
                for _ in self.deepstack_visual_indexes
            ]
        )

        m = spatial_merge_size
        hpos, wpos = torch.meshgrid(
            torch.arange(self.grid_h, dtype=torch.long),
            torch.arange(self.grid_w, dtype=torch.long),
            indexing="ij",
        )
        row = hpos.reshape(self.grid_h // m, m, self.grid_w // m, m).transpose(1, 2).flatten()
        col = wpos.reshape(self.grid_h // m, m, self.grid_w // m, m).transpose(1, 2).flatten()

        def _bilinear_axis(idx: torch.Tensor, length: int) -> Tuple[torch.Tensor, torch.Tensor]:
            src = idx.float() * float(side - 1) / float(max(length - 1, 1))
            fl = torch.floor(src)
            offs = torch.tensor([0, 1], dtype=torch.long)
            taps = (fl.long().unsqueeze(1) + offs.unsqueeze(0)).clamp(0, side - 1)
            wts = (1.0 - (src.unsqueeze(1) - fl.unsqueeze(1) - offs.float().unsqueeze(0)).abs()).clamp(min=0.0)
            return taps, wts

        h_taps, h_wts = _bilinear_axis(row, self.grid_h)
        w_taps, w_wts = _bilinear_axis(col, self.grid_w)
        interp_idx = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4)
        interp_wts = (h_wts[:, :, None] * w_wts[:, None, :]).reshape(-1, 4)
        self.register_buffer("interp_indices", interp_idx.to(device=device))
        self.register_buffer("interp_weights", interp_wts.to(device=device))

        head_dim = hidden_size // num_heads
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / float(spatial_dim)))
        freq_hw = torch.cat([row.float().unsqueeze(-1) * inv_freq, col.float().unsqueeze(-1) * inv_freq], dim=-1)
        angles = torch.cat([freq_hw, freq_hw], dim=-1)
        self.register_buffer("rot_cos", torch.cos(angles).to(device=device))
        self.register_buffer("rot_sin", torch.sin(angles).to(device=device))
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

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Encodes [B, num_cams, 3, H, W] in [0, 1] or uint8 [0, 255] -> ([B, num_cams, merged_patches, out_dim], deepstack_list)."""
        if images.dtype == torch.uint8:
            images = images.to(dtype=torch.bfloat16) * (1.0 / 255.0)
        else:
            images = images.to(dtype=torch.bfloat16)
        images = images * 2.0 - 1.0
        B, Cams, C, H, W = images.shape
        p = self.patch_size
        m = self.spatial_merge_size
        t_p = self.temporal_patch_size
        gh, gw = H // p, W // p
        flat_patches = (
            images.reshape(B * Cams, C, gh // m, m, p, gw // m, m, p)
            .permute(0, 2, 5, 3, 6, 1, 4, 7)
            .unsqueeze(6)
            .expand(-1, -1, -1, -1, -1, -1, t_p, -1, -1)
            .reshape(B * Cams, gh * gw, C * t_p * p * p)
        )
        pos = (self.pos_embed(self.interp_indices) * self.interp_weights.unsqueeze(-1)).sum(dim=1).to(flat_patches.dtype)
        x = self.patch_embed(flat_patches) + pos.unsqueeze(0)

        ds_map = {layer_i: ds_i for ds_i, layer_i in enumerate(self.deepstack_visual_indexes)}
        deepstack_outs: List[torch.Tensor] = []
        for idx, blk in enumerate(self.blocks):
            x = blk(x, self.rot_cos, self.rot_sin)
            ds_idx = ds_map.get(idx)
            if ds_idx is not None:
                ds_feat = self.deepstack_mergers[ds_idx](x).reshape(B, Cams * self.num_merged_patches, self.out_hidden_size)
                deepstack_outs.append(ds_feat)

        merged = self.merger(x).view(B, Cams, self.num_merged_patches, self.out_hidden_size)
        return merged, deepstack_outs


class DirectActionHead(FastHead):
    """Single-step cross-attention action head compatible with ``mode='kv'`` or ``mode='hidden'`` channels."""

    def __init__(
        self,
        channel: TemporalChannel,
        *,
        action_dim: int = 32,
        chunk_size: int = 50,
        state_dim: int = 32,
        hidden_dim: int = 512,
        num_layers: int = 4,
        fast_precision: str = "bf16",
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        validate_fast_precision(fast_precision)
        self.fast_precision = fast_precision
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.obs_shape = (state_dim,)
        self.mode = channel.mode
        self._expected_layers = channel.layers
        self._expected_kv_heads = channel.num_kv_heads
        self._expected_head_dim = channel.head_dim

        use_fp8 = fast_precision == "fp8"
        if self.mode == "kv":
            self.num_q_heads = max(channel.num_kv_heads, (hidden_dim // channel.head_dim // channel.num_kv_heads) * channel.num_kv_heads)
            self.num_q_heads = max(channel.num_kv_heads, self.num_q_heads)
            self.head_dim = channel.head_dim
            attn_dim = self.num_q_heads * self.head_dim
            self.max_q_heads = self.num_q_heads
        else:
            self.num_q_heads = 8
            self.head_dim = hidden_dim // 8
            attn_dim = hidden_dim
            self.max_q_heads = 8
        self.max_q_len = max(64, chunk_size)

        dev = torch.device(device) if device is not None else torch.device("cpu")
        self.query_embed = nn.Parameter(
            torch.randn((chunk_size, hidden_dim), dtype=torch.bfloat16, device=dev) * 0.02,
            requires_grad=False,
        )
        self.state_proj = nn.Linear(state_dim, hidden_dim, bias=True, device=dev, dtype=torch.bfloat16)
        self.prefix_proj = nn.Linear(action_dim, hidden_dim, bias=True, device=dev, dtype=torch.bfloat16)

        self.blocks = nn.ModuleList()
        for idx in range(num_layers):
            blk = nn.ModuleDict(
                {
                    "norm1": RMSNorm(hidden_dim, device=dev),
                    "q_proj": FP8Linear(hidden_dim, attn_dim, use_fp8=use_fp8, device=dev),
                    "o_proj": FP8Linear(attn_dim, hidden_dim, use_fp8=use_fp8, device=dev),
                    "norm2": RMSNorm(hidden_dim, device=dev),
                    "fc1": FP8Linear(hidden_dim, hidden_dim * 4, use_fp8=use_fp8, device=dev),
                    "fc2": FP8Linear(hidden_dim * 4, hidden_dim, use_fp8=use_fp8, device=dev),
                }
            )
            if self.mode == "hidden":
                blk["kv_proj"] = nn.Linear(
                    channel.feature_dim, attn_dim * 2, bias=False, device=dev, dtype=torch.bfloat16
                )
            self.blocks.append(blk)

        self.final_norm = RMSNorm(hidden_dim, device=dev)
        self.out_proj = nn.Linear(hidden_dim, action_dim, bias=True, device=dev, dtype=torch.bfloat16)
        self.requires_grad_(False)

    def validate_channel(self, channel: TemporalChannel) -> None:
        if channel.mode != self.mode:
            raise ValueError(f"DirectActionHead expects mode='{self.mode}', got '{channel.mode}'")
        if self.mode == "kv":
            if channel.num_kv_heads != self._expected_kv_heads or channel.head_dim != self._expected_head_dim:
                raise ValueError(
                    f"KV shape mismatch: expected ({self._expected_kv_heads}, {self._expected_head_dim}), "
                    f"got ({channel.num_kv_heads}, {channel.head_dim})"
                )
        else:
            expected_feat = self._expected_kv_heads * self._expected_head_dim
            if channel.feature_dim != expected_feat:
                raise ValueError(f"Hidden dim mismatch: expected {expected_feat}, got {channel.feature_dim}")

    def calibrate_fp8(self, channel: TemporalChannel, device: torch.device) -> None:
        if self.fast_precision != "fp8":
            return
        require_fp8_device(device)
        from ..channel import _load_ext

        _duort_C = _load_ext()
        B = 4
        max_pages = B * math.ceil(channel.max_seq_len / channel.page_size) + 8
        kv_mode = channel.mode == "kv"
        tsc = _duort_C.TemporalStateCache(
            B,
            1,
            max_pages,
            channel.layers,
            channel.page_size,
            channel.num_kv_heads,
            channel.head_dim,
            channel.max_seq_len,
            kv_mode,
            self.max_q_len,
            self.max_q_heads,
            device.index or 0,
        )
        num_p = math.ceil(channel.max_seq_len / channel.page_size)
        def _cal_pass() -> None:
            for b in range(B):
                if kv_mode:
                    k = (
                        torch.randn(
                            (channel.layers, 1, channel.max_seq_len, channel.num_kv_heads, channel.head_dim),
                            dtype=torch.bfloat16,
                            device=device,
                        )
                        * 0.5
                    )
                    tsc.write_single_stream_kv(b, k, torch.randn_like(k), 100_000_000, False)
                else:
                    hid = (
                        torch.randn(
                            (1, channel.max_seq_len, channel.feature_dim),
                            dtype=torch.bfloat16,
                            device=device,
                        )
                        * 0.5
                    )
                    tsc.write_single_stream_hidden(b, hid, 100_000_000)
            dummy_obs = torch.randn((B, self.obs_shape[0]), dtype=torch.bfloat16, device=device) * 0.2
            empty_pref = torch.zeros((B, 0, self.action_dim), dtype=torch.bfloat16, device=device)
            p_len = min(8, max(0, self.chunk_size - 1))
            rtc_pref = torch.randn((B, p_len, self.action_dim), dtype=torch.bfloat16, device=device) * 0.3
            self.forward(dummy_obs, view, empty_pref)
            if p_len > 0:
                self.forward(dummy_obs, view, rtc_pref)

        pt_rows = [list(range(b * num_p, (b + 1) * num_p)) for b in range(B)]
        view = SemanticStateView(
            k_pool=tsc.k_pool if kv_mode else None,
            v_pool=tsc.v_pool,
            page_timestamps=tsc.page_timestamps,
            splitk_partial_out=tsc.splitk_partial_out(0) if kv_mode else None,
            splitk_partial_lse=tsc.splitk_partial_lse(0) if kv_mode else None,
            page_table=torch.tensor(pt_rows, dtype=torch.int32, device=device),
            seq_lens=torch.full((B,), channel.max_seq_len, dtype=torch.int32, device=device),
            t_now_ns=torch.full((B,), 100_000_000, dtype=torch.int64, device=device),
            relative_time_rope=channel.relative_time_rope,
            max_seq_len=channel.max_seq_len,
            mode=channel.mode,
        )
        calibrate_fp8_submodules(self, _cal_pass)

    def forward(
        self,
        fast_obs: torch.Tensor,
        state: SemanticStateView,
        frozen_prefix: torch.Tensor,
    ) -> torch.Tensor:
        B = fast_obs.size(0)
        P_len = frozen_prefix.size(1)
        x = self.query_embed.unsqueeze(0) + self.state_proj(fast_obs).unsqueeze(1)
        if P_len > 0:
            # Condition prefix tokens directly on in-flight frozen_prefix when active
            pref_cond = state.splice_prefix(torch.zeros_like(x[:, :P_len]), self.prefix_proj(frozen_prefix))
            x = torch.cat([x[:, :P_len] + pref_cond, x[:, P_len:]], dim=1)

        sem_hidden = state.read_hidden()[0] if self.mode == "hidden" else None
        for idx, blk in enumerate(self.blocks):
            h = blk["norm1"](x)
            q = blk["q_proj"](h).view(B, self.chunk_size, self.num_q_heads, self.head_dim)
            if self.mode == "kv":
                layer_id = (idx * self._expected_layers) // len(self.blocks)
                attn_out = state.cross_attend(q, layer_id)
            else:
                assert sem_hidden is not None
                S_hid = sem_hidden.size(1)
                kv = blk["kv_proj"](sem_hidden).view(B, S_hid, 2, self.num_q_heads, self.head_dim)
                hid_mask = (
                    torch.arange(S_hid, device=sem_hidden.device).view(1, 1, 1, S_hid)
                    < state.seq_lens.to(torch.int64).clamp(1, S_hid).view(B, 1, 1, 1)
                )
                attn_out = F.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    kv[:, :, 0].transpose(1, 2),
                    kv[:, :, 1].transpose(1, 2),
                    attn_mask=hid_mask,
                ).transpose(1, 2)
            x = x + blk["o_proj"](attn_out.reshape(B, self.chunk_size, -1))
            h2 = F.silu(blk["fc1"](blk["norm2"](x)))
            x = x + blk["fc2"](h2)

        pred = self.out_proj(self.final_norm(x))
        if P_len > 0:
            return torch.cat([state.splice_prefix(pred[:, :P_len], frozen_prefix), pred[:, P_len:]], dim=1)
        return pred


def apply_partial_rope_cos_sin(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Applies half-split RoPE to the leading ``rotary_dim`` channels of ``[B, S, H, D]``."""
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and cos.dtype in (torch.float32, torch.bfloat16)
        and sin.dtype == cos.dtype
        and not torch.compiler.is_compiling()
    ):
        xc = x.contiguous()
        out = torch.empty_like(xc)
        _load_ext().fused_rope_cos_sin(xc, cos.contiguous(), sin.contiguous(), out)
        return out
    rot_dim = cos.size(-1)
    d_half = rot_dim // 2
    if cos.ndim == 2:
        c = cos.float().view(1, cos.size(0), 1, rot_dim)
        s = sin.float().view(1, sin.size(0), 1, rot_dim)
    else:
        c = cos.float().unsqueeze(2)
        s = sin.float().unsqueeze(2)
    x_rot = x[..., :rot_dim].float()
    rot = torch.cat([-x_rot[..., d_half:], x_rot[..., :d_half]], dim=-1)
    out_rot = (x_rot * c + rot * s).to(dtype=x.dtype)
    if rot_dim == x.size(-1):
        return out_rot
    return torch.cat([out_rot, x[..., rot_dim:]], dim=-1)


def build_qwen3_5_mrope_cos_sin(
    position_ids_3d: torch.Tensor,
    *,
    head_dim: int = 256,
    rope_theta: float = 10_000_000.0,
    partial_rotary_factor: float = 0.25,
    mrope_section: Sequence[int] = (11, 11, 10),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes Qwen3.5 interleaved partial 3D MRoPE ``(cos, sin)`` in float32.

    ``position_ids_3d`` has shape ``[3, S]`` or ``[3, B, S]``.
    Returns ``(cos, sin)`` of shape ``[1, S, rotary_dim]`` or ``[B, S, rotary_dim]``.
    """
    if position_ids_3d.ndim == 2:
        pos = position_ids_3d.unsqueeze(1).float()
    elif position_ids_3d.ndim == 3:
        pos = position_ids_3d.float()
    else:
        raise ValueError(f"Expected position_ids_3d of rank 2 or 3, got {tuple(position_ids_3d.shape)}")

    rot_dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, rot_dim, 2, dtype=torch.int64, device=pos.device).float() / float(rot_dim))
    )
    freqs = pos.unsqueeze(-1) * inv_freq.view(1, 1, 1, -1)
    merged = freqs[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        length = min(int(mrope_section[axis]) * 3, freqs.size(-1))
        merged[..., offset:length:3] = freqs[axis, ..., offset:length:3]
    emb = torch.cat([merged, merged], dim=-1)
    return torch.cos(emb), torch.sin(emb)


class Qwen3_5RMSNormGated(nn.Module):
    """Gated float32-variance RMSNorm used inside Qwen3.5 GatedDeltaNet blocks."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones((dim,), dtype=torch.bfloat16, device=device), requires_grad=False)

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scaled = (self.weight * normed.to(in_dtype)).float()
        return (scaled * F.silu(gate.float())).to(in_dtype)


def _l2norm_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) + eps)


def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
    use_qk_l2norm: bool = True,
) -> torch.Tensor:
    """Pure-PyTorch chunked gated delta rule matching HF ``Qwen3_5GatedDeltaNet``."""
    initial_dtype = query.dtype
    q_f = _l2norm_fp32(query) if use_qk_l2norm else query.float()
    k_f = _l2norm_fp32(key) if use_qk_l2norm else key.float()
    q_t = q_f.transpose(1, 2).contiguous()
    k_t = k_f.transpose(1, 2).contiguous()
    v_t = value.transpose(1, 2).contiguous().float()
    b_t = beta.transpose(1, 2).contiguous().float()
    g_t = g.transpose(1, 2).contiguous().float()

    batch_size, num_heads, seq_len, k_dim = k_t.shape
    v_dim = v_t.size(-1)
    pad_size = (chunk_size - (seq_len % chunk_size)) % chunk_size
    if pad_size > 0:
        q_t = F.pad(q_t, (0, 0, 0, pad_size))
        k_t = F.pad(k_t, (0, 0, 0, pad_size))
        v_t = F.pad(v_t, (0, 0, 0, pad_size))
        b_t = F.pad(b_t, (0, pad_size))
        g_t = F.pad(g_t, (0, pad_size))
    total_len = seq_len + pad_size
    num_chunks = total_len // chunk_size

    q_t = q_t * (1.0 / math.sqrt(k_dim))
    v_beta = v_t * b_t.unsqueeze(-1)
    k_beta = k_t * b_t.unsqueeze(-1)

    q_c = q_t.view(batch_size, num_heads, num_chunks, chunk_size, k_dim)
    k_c = k_t.view(batch_size, num_heads, num_chunks, chunk_size, k_dim)
    k_beta_c = k_beta.view(batch_size, num_heads, num_chunks, chunk_size, k_dim)
    v_beta_c = v_beta.view(batch_size, num_heads, num_chunks, chunk_size, v_dim)
    g_c = g_t.view(batch_size, num_heads, num_chunks, chunk_size).cumsum(dim=-1)

    strict_upper = torch.triu(
        torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=query.device),
        diagonal=0,
    )
    decay_mask = (g_c.unsqueeze(-1) - g_c.unsqueeze(-2)).tril().exp().tril()
    lhs = ((k_beta_c @ k_c.transpose(-1, -2)) * decay_mask).masked_fill(strict_upper, 0.0)
    lhs = lhs + torch.eye(chunk_size, dtype=lhs.dtype, device=lhs.device)
    rhs = torch.cat([v_beta_c, k_beta_c * g_c.exp().unsqueeze(-1)], dim=-1)
    solved = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)
    v_resolved, k_cumdecay = torch.split(solved, [v_dim, k_dim], dim=-1)

    state = torch.zeros((batch_size, num_heads, k_dim, v_dim), dtype=torch.float32, device=query.device)
    causal_upper = torch.triu(
        torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=query.device),
        diagonal=1,
    )
    out_chunks = []
    for i in range(num_chunks):
        q_i = q_c[:, :, i]
        k_i = k_c[:, :, i]
        v_i = v_resolved[:, :, i]
        g_i = g_c[:, :, i]
        a_i = ((q_i @ k_i.transpose(-1, -2)) * decay_mask[:, :, i]).masked_fill(causal_upper, 0.0)
        v_new = v_i - (k_cumdecay[:, :, i] @ state)
        out_i = ((q_i * g_i.exp().unsqueeze(-1)) @ state) + (a_i @ v_new)
        out_chunks.append(out_i)
        g_last = g_i[:, :, -1:]
        state = state * g_last.unsqueeze(-1).exp() + (
            (k_i * (g_last - g_i).exp().unsqueeze(-1)).transpose(-1, -2) @ v_new
        )

    out = torch.stack(out_chunks, dim=2).reshape(batch_size, num_heads, total_len, v_dim)[:, :, :seq_len]
    return out.transpose(1, 2).contiguous().to(dtype=initial_dtype)


class Qwen3_5GatedDeltaNet(nn.Module):
    """Linear-attention GatedDeltaNet token mixer for Qwen3.5 hybrid layers."""

    def __init__(
        self,
        *,
        hidden_size: int = 2048,
        num_k_heads: int = 16,
        num_v_heads: int = 16,
        head_k_dim: int = 128,
        head_v_dim: int = 128,
        conv_kernel_size: int = 4,
        rms_norm_eps: float = 1e-6,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.key_dim = num_k_heads * head_k_dim
        self.value_dim = num_v_heads * head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = conv_kernel_size

        self.in_proj_qkv = mark_sliceable(
            nn.Linear(hidden_size, self.conv_dim, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.in_proj_z = mark_sliceable(
            nn.Linear(hidden_size, self.value_dim, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.in_proj_b = nn.Linear(hidden_size, num_v_heads, bias=False, device=device, dtype=torch.bfloat16)
        self.in_proj_a = nn.Linear(hidden_size, num_v_heads, bias=False, device=device, dtype=torch.bfloat16)
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=conv_kernel_size,
            groups=self.conv_dim,
            padding=conv_kernel_size - 1,
            bias=False,
            device=device,
            dtype=torch.bfloat16,
        )
        self.dt_bias = nn.Parameter(torch.ones((num_v_heads,), dtype=torch.bfloat16, device=device), requires_grad=False)
        self.A_log = nn.Parameter(torch.zeros((num_v_heads,), dtype=torch.bfloat16, device=device), requires_grad=False)
        self.norm = Qwen3_5RMSNormGated(head_v_dim, eps=rms_norm_eps, device=device)
        self.out_proj = mark_sliceable(
            nn.Linear(self.value_dim, hidden_size, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("in_proj_qkv", self.in_proj_qkv)
        binder.sub("in_proj_z", self.in_proj_z)
        binder.sub("in_proj_b", self.in_proj_b)
        binder.sub("in_proj_a", self.in_proj_a)
        binder.param("conv1d.weight", self.conv1d.weight)
        binder.param("dt_bias", self.dt_bias)
        binder.param("A_log", self.A_log)
        binder.sub("norm", self.norm)
        binder.sub("out_proj", self.out_proj)

    def forward(
        self,
        hidden_states: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if valid_mask is not None:
            hidden_states = hidden_states * valid_mask.to(dtype=hidden_states.dtype).unsqueeze(-1)
        bsz, seq_len, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len]).transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.view(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.view(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.view(bsz, seq_len, self.num_v_heads, self.head_v_dim)
        if self.num_v_heads > self.num_k_heads:
            rep = self.num_v_heads // self.num_k_heads
            query = query.repeat_interleave(rep, dim=2)
            key = key.repeat_interleave(rep, dim=2)

        z = self.in_proj_z(hidden_states).view(bsz, seq_len, self.num_v_heads, self.head_v_dim)
        beta = self.in_proj_b(hidden_states).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden_states).float() + self.dt_bias.float())

        core = torch_chunk_gated_delta_rule(query, key, value, g=g, beta=beta, use_qk_l2norm=True)
        normed = self.norm(core.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(normed.view(bsz, seq_len, self.value_dim))


class Qwen3_5GatedAttention(nn.Module):
    """Full causal GQA self-attention with per-head output sigmoid gate and partial MRoPE."""

    def __init__(
        self,
        *,
        hidden_size: int = 2048,
        num_heads: int = 8,
        num_kv_heads: int = 2,
        head_dim: int = 256,
        rms_norm_eps: float = 1e-6,
        attention_bias: bool = False,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim

        self.q_proj = mark_sliceable(
            nn.Linear(hidden_size, q_dim * 2, bias=attention_bias, device=device, dtype=torch.bfloat16)
        )
        self.k_proj = mark_sliceable(
            nn.Linear(hidden_size, kv_dim, bias=attention_bias, device=device, dtype=torch.bfloat16)
        )
        self.v_proj = mark_sliceable(
            nn.Linear(hidden_size, kv_dim, bias=attention_bias, device=device, dtype=torch.bfloat16)
        )
        self.o_proj = mark_sliceable(
            nn.Linear(q_dim, hidden_size, bias=attention_bias, device=device, dtype=torch.bfloat16)
        )
        self.q_norm = GemmaRMSNorm(head_dim, eps=rms_norm_eps, device=device)
        self.k_norm = GemmaRMSNorm(head_dim, eps=rms_norm_eps, device=device)
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("q_proj", self.q_proj)
        binder.sub("k_proj", self.k_proj)
        binder.sub("v_proj", self.v_proj)
        binder.sub("o_proj", self.o_proj)
        binder.sub("q_norm", self.q_norm)
        binder.sub("k_norm", self.k_norm)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        q_raw, gate = self.q_proj(hidden_states).view(bsz, seq_len, self.num_heads, self.head_dim * 2).chunk(2, dim=-1)
        gate = gate.reshape(bsz, seq_len, self.num_heads * self.head_dim)

        q = self.q_norm(q_raw)
        k = self.k_norm(self.k_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim))
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_kv_heads, self.head_dim)

        q = apply_partial_rope_cos_sin(q, rope_cos, rope_sin)
        k = apply_partial_rope_cos_sin(k, rope_cos, rope_sin)

        groups = self.num_heads // self.num_kv_heads
        k_exp = k.transpose(1, 2).repeat_interleave(groups, dim=1) if groups > 1 else k.transpose(1, 2)
        v_exp = v.transpose(1, 2).repeat_interleave(groups, dim=1) if groups > 1 else v.transpose(1, 2)

        if valid_mask is None:
            attn = F.scaled_dot_product_attention(q.transpose(1, 2), k_exp, v_exp, is_causal=True)
        else:
            causal = torch.ones((seq_len, seq_len), dtype=torch.bool, device=hidden_states.device).tril()
            allow = causal.unsqueeze(0) & valid_mask.bool().unsqueeze(1)
            diag = torch.eye(seq_len, dtype=torch.bool, device=hidden_states.device).unsqueeze(0)
            allow = allow | (~valid_mask.bool().unsqueeze(2) & diag)
            attn = F.scaled_dot_product_attention(q.transpose(1, 2), k_exp, v_exp, attn_mask=allow.unsqueeze(1))

        out = attn.transpose(1, 2).reshape(bsz, seq_len, self.num_heads * self.head_dim)
        out = (out.float() * torch.sigmoid(gate.float())).to(dtype=hidden_states.dtype)
        return self.o_proj(out)


class Qwen3_5DecoderLayer(nn.Module):
    """Hybrid Qwen3.5 decoder block supporting either ``linear_attention`` or ``full_attention``."""

    def __init__(
        self,
        *,
        layer_type: str,
        hidden_size: int = 2048,
        intermediate_size: int = 6144,
        num_heads: int = 8,
        num_kv_heads: int = 2,
        head_dim: int = 256,
        linear_num_k_heads: int = 16,
        linear_num_v_heads: int = 16,
        linear_head_k_dim: int = 128,
        linear_head_v_dim: int = 128,
        linear_conv_kernel_dim: int = 4,
        rms_norm_eps: float = 1e-6,
        attention_bias: bool = False,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        if layer_type not in ("linear_attention", "full_attention"):
            raise ValueError(f"Unsupported Qwen3.5 layer_type {layer_type!r}")
        self.layer_type = layer_type
        self.input_layernorm = GemmaRMSNorm(hidden_size, eps=rms_norm_eps, device=device)
        if layer_type == "linear_attention":
            self.linear_attn: Optional[Qwen3_5GatedDeltaNet] = mark_sliceable(
                Qwen3_5GatedDeltaNet(
                    hidden_size=hidden_size,
                    num_k_heads=linear_num_k_heads,
                    num_v_heads=linear_num_v_heads,
                    head_k_dim=linear_head_k_dim,
                    head_v_dim=linear_head_v_dim,
                    conv_kernel_size=linear_conv_kernel_dim,
                    rms_norm_eps=rms_norm_eps,
                    device=device,
                )
            )
            self.self_attn: Optional[Qwen3_5GatedAttention] = None
        else:
            self.linear_attn = None
            self.self_attn = mark_sliceable(
                Qwen3_5GatedAttention(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    head_dim=head_dim,
                    rms_norm_eps=rms_norm_eps,
                    attention_bias=attention_bias,
                    device=device,
                )
            )
        self.post_attention_layernorm = GemmaRMSNorm(hidden_size, eps=rms_norm_eps, device=device)
        self.gate_proj = mark_sliceable(
            nn.Linear(hidden_size, intermediate_size, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.up_proj = mark_sliceable(
            nn.Linear(hidden_size, intermediate_size, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.down_proj = mark_sliceable(
            nn.Linear(intermediate_size, hidden_size, bias=False, device=device, dtype=torch.bfloat16)
        )
        self.requires_grad_(False)

    def bind_weights(self, binder: WeightBinder) -> None:
        binder.sub("input_layernorm", self.input_layernorm)
        if self.linear_attn is not None:
            binder.sub("linear_attn", self.linear_attn)
        if self.self_attn is not None:
            binder.sub("self_attn", self.self_attn)
        binder.sub("post_attention_layernorm", self.post_attention_layernorm)
        binder.sub("mlp.gate_proj", self.gate_proj)
        binder.sub("mlp.up_proj", self.up_proj)
        binder.sub("mlp.down_proj", self.down_proj)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        normed = self.input_layernorm(hidden_states)
        if self.linear_attn is not None:
            mixed = self.linear_attn(normed, valid_mask=valid_mask)
        else:
            assert self.self_attn is not None
            mixed = self.self_attn(normed, rope_cos, rope_sin, valid_mask=valid_mask)
        hidden_states = hidden_states + mixed
        h_mlp = self.post_attention_layernorm(hidden_states)
        out = hidden_states + self.down_proj(F.silu(self.gate_proj(h_mlp)) * self.up_proj(h_mlp))
        if valid_mask is not None:
            out = out * valid_mask.unsqueeze(-1).to(dtype=out.dtype)
        return out
