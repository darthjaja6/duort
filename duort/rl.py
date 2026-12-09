"""Reinforcement learning rollout trace capture and hot weight synchronization for DuoRT."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
import math
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from .channel import (
    DeviceSpec,
    Engine,
    SemanticStateView,
    SlowCaptureContext,
    TemporalChannel,
    _normalize_fast_devices,
    _parse_slow_topology,
    _to_bf16_obs,
)
from .models.base import (
    PROMPT_SLOTS_PER_STREAM,
    DualSystemDeployment,
    FlowFastHead,
    ModelRegistry,
    SlowBackbone,
)
from .nvtx import nvtx_range


@dataclass(frozen=True)
class RolloutTrace:
    """Flow-SDE rollout trajectory and transition log-densities for RL policy updates."""

    actions: torch.Tensor
    latent_actions: torch.Tensor
    chains: torch.Tensor
    transition_logprobs: torch.Tensor


def flow_sde_sigmas(
    num_steps: int,
    noise_level: float,
    sde_steps: Optional[torch.Tensor] = None,
    *,
    device: Union[str, torch.device] = "cpu",
) -> torch.Tensor:
    """Computes Flow-SDE diffusion scales ``[B, num_steps]`` (or ``[1, num_steps]`` when ``sde_steps=None``)."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    nl = float(noise_level)
    if not math.isfinite(nl) or nl < 0.0:
        raise ValueError(f"noise_level must be finite and >= 0, got {noise_level}")
    dev = torch.device(device)
    k = torch.arange(num_steps, dtype=torch.float32, device=dev)
    denom = torch.clamp(k, min=1.0)
    schedule = nl * torch.sqrt((float(num_steps) - k) / denom)
    if sde_steps is None:
        return schedule.unsqueeze(0).contiguous()
    if sde_steps.ndim != 1:
        raise ValueError(f"sde_steps must be a 1D tensor of step indices [B], got {tuple(sde_steps.shape)}")
    if sde_steps.is_floating_point() or sde_steps.is_complex() or sde_steps.dtype == torch.bool:
        raise TypeError(f"sde_steps must be an integer tensor, got {sde_steps.dtype}")
    if sde_steps.numel() > 0 and bool(((sde_steps < 0) | (sde_steps >= num_steps)).any().item()):
        raise ValueError(f"sde_steps entries must be in [0, {num_steps}), got {sde_steps.tolist()}")
    step_ids = torch.arange(num_steps, device=dev).unsqueeze(0)
    selected = sde_steps.to(device=dev, dtype=torch.long).unsqueeze(1)
    return torch.where(
        step_ids == selected,
        schedule.unsqueeze(0),
        torch.zeros_like(schedule).unsqueeze(0),
    ).contiguous()


def flow_sde_euler_step(
    x_t: torch.Tensor,
    v_t: torch.Tensor,
    step_idx: int,
    num_steps: int,
    sigma: torch.Tensor,
    step_eps: torch.Tensor,
    *,
    noise_at_one: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Executes one Flow-ODE / Flow-SDE transition and returns ``(x_next, per_coord_gaussian_logprob)`` in FP32."""
    if num_steps < 1 or step_idx < 0 or step_idx >= num_steps:
        raise ValueError(f"Expected 0 <= step_idx < num_steps (with num_steps >= 1), got {step_idx} and {num_steps}")
    x_f32 = x_t.float()
    v_f32 = v_t.float()
    delta = 1.0 / float(num_steps)
    tau = 1.0 - float(step_idx) / float(num_steps)
    sig_3d = sigma.float().view(-1, 1, 1)
    drift_coeff = (sig_3d * sig_3d) * (delta / (2.0 * tau))
    if noise_at_one:
        ode_next = x_f32 - delta * v_f32
        noise_pred = x_f32 + (1.0 - tau) * v_f32
    else:
        ode_next = x_f32 + delta * v_f32
        noise_pred = x_f32 - (1.0 - tau) * v_f32
    mean = ode_next - drift_coeff * noise_pred
    std = (math.sqrt(delta) * sig_3d).expand_as(x_f32)
    x_next = mean + std * step_eps.float()

    zero_mask = std == 0.0
    std_safe = torch.where(zero_mask, torch.ones_like(std), std)
    log_prob = (
        -torch.log(std_safe)
        - 0.5 * math.log(2.0 * math.pi)
        - 0.5 * ((x_next - mean) / std_safe).square()
    )
    log_prob = torch.where(zero_mask, torch.zeros_like(log_prob), log_prob)
    return x_next, log_prob


def run_flow_sde_rollout(
    init_noise: torch.Tensor,
    num_steps: int,
    sigmas: torch.Tensor,
    step_eps: torch.Tensor,
    step_velocity_fn: Callable[[torch.Tensor, int], torch.Tensor],
    *,
    action_chunk: int,
    action_dim: int,
    noise_at_one: bool = True,
    step_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs a ``num_steps`` Flow-SDE rollout returning ``(actions, latent_actions, chains, transition_logprobs)``."""
    x_t = init_noise.float().clone()
    chains: List[torch.Tensor] = [x_t]
    logprobs: List[torch.Tensor] = []
    for step in range(num_steps):
        x_in = x_t if x_t.dtype == step_dtype else x_t.to(dtype=step_dtype)
        with nvtx_range(f"duort.rl.step_{step}"):
            v_t = step_velocity_fn(x_in, step)
        x_t, lp = flow_sde_euler_step(
            x_t,
            v_t,
            step,
            num_steps,
            sigmas[:, step],
            step_eps[:, step],
            noise_at_one=noise_at_one,
        )
        chains.append(x_t)
        logprobs.append(lp)
    chains_t = torch.stack(chains, dim=1)
    logprobs_t = torch.stack(logprobs, dim=1)
    actions = x_t[:, :action_chunk, :action_dim]
    return actions, x_t, chains_t, logprobs_t


def record_pooled_hidden_step(
    hidden: torch.Tensor,
    ctx: SlowCaptureContext,
    pooled_buf: torch.Tensor,
    *,
    seq_lens: Optional[torch.Tensor] = None,
    slots_per_stream: int = PROMPT_SLOTS_PER_STREAM,
) -> None:
    """Static-shape, duplicate-free masked-mean Slow hidden update safe for CUDA Graphs and deterministic mode."""
    if bool(ctx._probe_mode) or ctx.prompt_slot_ids is None:
        return
    B, S, _ = hidden.shape
    eff_lens = seq_lens if seq_lens is not None else ctx.seq_lens
    if eff_lens is not None:
        mask = (
            torch.arange(S, device=hidden.device).unsqueeze(0)
            < eff_lens.to(device=hidden.device, dtype=torch.int64).unsqueeze(1)
        ).to(torch.float32)
        pooled = (hidden.float() * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    else:
        pooled = hidden.float().mean(dim=1)

    cap = int(pooled_buf.size(0))
    raw_slots = ctx.prompt_slot_ids.to(device=hidden.device, dtype=torch.int64)
    stream_ids = (
        torch.div(raw_slots, int(slots_per_stream), rounding_mode="floor")
        if slots_per_stream > 1
        else raw_slots
    )
    match = stream_ids.unsqueeze(0) == torch.arange(cap, device=hidden.device, dtype=torch.int64).unsqueeze(1)
    if (
        ctx.page_table is not None
        and ctx.page_table.ndim == 2
        and ctx.page_table.size(0) == B
        and ctx.page_table.size(1) > 0
    ):
        match = match & (ctx.page_table[:, 0] >= 0).unsqueeze(0)
    first_mask = match & (match.to(torch.int32).cumsum(dim=1) == 1)
    has_update = first_mask.any(dim=1, keepdim=True)
    updated_vals = torch.matmul(first_mask.to(dtype=torch.float32), pooled)
    pooled_buf.copy_(torch.where(has_update, updated_vals, pooled_buf))


def build_deployment_from_state_dict(
    model_type: str,
    config: Mapping[str, Any],
    state_dict: Mapping[str, torch.Tensor],
    *,
    slow_devices: DeviceSpec = 0,
    fast_devices: Optional[Union[int, Sequence[int]]] = None,
    fast_precision: str = "bf16",
    prompt: Optional[Union[str, Sequence[int], torch.Tensor]] = None,
    calibration_obs: Optional[torch.Tensor] = None,
    strict: bool = True,
    **model_kwargs: Any,
) -> DualSystemDeployment:
    """Builds a ``DualSystemDeployment`` from an in-memory ``config`` and ``state_dict`` (with FP8 calibration)."""
    slow_topo = _parse_slow_topology(slow_devices)
    if fast_devices is None:
        if len(slow_topo[0]) > 1:
            raise ValueError(
                "fast_devices must be specified explicitly when slow_devices uses multi-stage pipeline parallelism"
            )
        fast_topo = tuple(pipe[0] for pipe in slow_topo)
    else:
        fast_topo = _normalize_fast_devices(fast_devices)

    return ModelRegistry.build_from_state_dict(
        model_type,
        config,
        state_dict,
        slow_devices=slow_topo,
        fast_devices=fast_topo,
        fast_precision=fast_precision,
        prompt=prompt,
        calibration_obs=calibration_obs,
        strict=strict,
        **model_kwargs,
    )


class _RolloutShardRunner:
    """Per-Fast-shard CUDA Graph runner for Flow-SDE rollout trace capture (reader_id=1)."""

    READER_ID: int = 1

    def __init__(
        self,
        *,
        head: nn.Module,
        tsc: Any,
        channel: TemporalChannel,
        buckets: Tuple[int, ...],
        fast_obs_shape: Tuple[int, ...],
        horizon_steps: int,
        action_dim: int,
        device: torch.device,
        max_pinned_cap: int = 64,
    ) -> None:
        if not isinstance(head, FlowFastHead):
            raise TypeError(
                f"RolloutEngine requires a FlowFastHead shard, got {type(head).__name__}"
            )
        self.head = head
        self.tsc = tsc
        self._lock = threading.RLock()
        cap = max(int(max_pinned_cap), 1)
        capped = sorted({min(int(b), cap) for b in buckets if int(b) >= 1})
        if not capped:
            raise ValueError("buckets must contain at least one positive bucket size")
        self.buckets = tuple(capped)
        self.max_b = max(self.buckets)
        self.device = device
        self.horizon_steps = int(horizon_steps)
        self.action_dim = int(action_dim)
        self.num_steps = int(head.num_flow_steps)
        if head.fast_obs_is_noise:
            if len(fast_obs_shape) != 2:
                raise ValueError(
                    f"{type(head).__name__} sets fast_obs_is_noise=True, requiring 2D fast_obs_shape "
                    f"(latent_chunk, latent_dim), got {fast_obs_shape}"
                )
            self.latent_chunk = int(fast_obs_shape[0])
            self.latent_dim = int(fast_obs_shape[1])
        else:
            sample_noise = head.default_flow_noise(1, device)
            if sample_noise.ndim != 3:
                raise ValueError(
                    f"{type(head).__name__}.default_flow_noise(1, device) must return 3D tensor "
                    f"(1, latent_chunk, latent_dim), got {tuple(sample_noise.shape)}"
                )
            self.latent_chunk = int(sample_noise.size(1))
            self.latent_dim = int(sample_noise.size(2))
        self.noise_at_one = bool(head.flow_noise_at_one)
        self.step_dtype: torch.dtype = head.flow_step_dtype
        if self.num_steps < 1 or self.latent_dim < 1 or self.latent_chunk < 1:
            raise ValueError(
                f"{type(head).__name__} must define positive num_flow_steps and flow latent shape, "
                f"got steps={self.num_steps}, shape=({self.latent_chunk}, {self.latent_dim})"
            )
        if self.horizon_steps > self.latent_chunk:
            raise ValueError(
                f"Engine horizon_steps ({self.horizon_steps}) exceeds flow latent chunk ({self.latent_chunk})"
            )
        if self.action_dim > self.latent_dim:
            raise ValueError(
                f"Engine action_dim ({self.action_dim}) exceeds flow latent dim ({self.latent_dim})"
            )

        max_pages = int(tsc.max_pages_per_slot)
        self.stream = torch.cuda.Stream(device=device)
        self.r_obs_st = torch.zeros((self.max_b, *fast_obs_shape), dtype=torch.bfloat16, device=device)
        self.r_noise_st = torch.zeros(
            (self.max_b, self.latent_chunk, self.latent_dim), dtype=torch.float32, device=device
        )
        self.r_sigmas_st = torch.zeros((self.max_b, self.num_steps), dtype=torch.float32, device=device)
        self.r_eps_st = torch.zeros(
            (self.max_b, self.num_steps, self.latent_chunk, self.latent_dim), dtype=torch.float32, device=device
        )
        self.r_pt_st = torch.zeros((self.max_b, max_pages), dtype=torch.int32, device=device)
        self.r_seq_st = torch.full((self.max_b,), channel.max_seq_len, dtype=torch.int32, device=device)
        self.r_tnow_st = torch.zeros((self.max_b,), dtype=torch.int64, device=device)

        self.r_act_st = torch.zeros(
            (self.max_b, self.horizon_steps, self.action_dim), dtype=torch.float32, device=device
        )
        self.r_lat_st = torch.zeros(
            (self.max_b, self.latent_chunk, self.latent_dim), dtype=torch.float32, device=device
        )
        self.r_chains_st = torch.zeros(
            (self.max_b, self.num_steps + 1, self.latent_chunk, self.latent_dim), dtype=torch.float32, device=device
        )
        self.r_logprobs_st = torch.zeros(
            (self.max_b, self.num_steps, self.latent_chunk, self.latent_dim), dtype=torch.float32, device=device
        )
        self.graphs: Dict[int, torch.cuda.CUDAGraph] = {}

        kv_mode = channel.mode == "kv"
        mempool = torch.cuda.graph_pool_handle()
        with torch.no_grad(), torch.cuda.device(device), torch.cuda.stream(self.stream):
            for b in self.buckets:
                sem_view = SemanticStateView(
                    k_pool=tsc.k_pool if kv_mode else None,
                    v_pool=tsc.v_pool,
                    page_timestamps=tsc.page_timestamps,
                    splitk_partial_out=tsc.splitk_partial_out(self.READER_ID) if kv_mode else None,
                    splitk_partial_lse=tsc.splitk_partial_lse(self.READER_ID) if kv_mode else None,
                    page_table=self.r_pt_st[:b],
                    seq_lens=self.r_seq_st[:b],
                    t_now_ns=self.r_tnow_st[:b],
                    relative_time_rope=channel.relative_time_rope,
                    max_seq_len=channel.max_seq_len,
                    mode=channel.mode,
                    prefix_valid=None,
                )

                def _step_bucket(bsz: int = b, view: SemanticStateView = sem_view) -> None:
                    vel_fn = head.prepare_flow_velocity(self.r_obs_st[:bsz], view)  # type: ignore[operator]
                    acts, lat, chns, lps = run_flow_sde_rollout(
                        self.r_noise_st[:bsz],
                        self.num_steps,
                        self.r_sigmas_st[:bsz],
                        self.r_eps_st[:bsz],
                        vel_fn,
                        action_chunk=self.horizon_steps,
                        action_dim=self.action_dim,
                        noise_at_one=self.noise_at_one,
                        step_dtype=self.step_dtype,
                    )
                    self.r_act_st[:bsz].copy_(acts)
                    self.r_lat_st[:bsz].copy_(lat)
                    self.r_chains_st[:bsz].copy_(chns)
                    self.r_logprobs_st[:bsz].copy_(lps)

                for _ in range(3):
                    _step_bucket()
                self.stream.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=mempool, stream=self.stream):
                    _step_bucket()
                self.graphs[b] = graph

            self.r_obs_st.zero_()
            self.r_noise_st.zero_()
            self.r_sigmas_st.zero_()
            self.r_eps_st.zero_()
            self.r_pt_st.fill_(-1)
            self.r_seq_st.zero_()
            self.r_tnow_st.zero_()
            self.r_act_st.zero_()
            self.r_lat_st.zero_()
            self.r_chains_st.zero_()
            self.r_logprobs_st.zero_()
            self.stream.synchronize()

    def _select_bucket(self, m: int) -> int:
        for b in self.buckets:
            if b >= m:
                return b
        raise ValueError(f"Shard rollout batch size {m} exceeds max captured bucket {self.max_b}")

    def _run_chunk_locked(
        self,
        local_stream_ids: List[int],
        t_query_ns: int,
        fast_obs: Optional[torch.Tensor],
        init_noise: Optional[torch.Tensor],
        sigmas: Optional[torch.Tensor],
        step_eps: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = len(local_stream_ids)
        b_cap = self._select_bucket(m)
        padded_sids = list(local_stream_ids) + [local_stream_ids[0]] * (b_cap - m)
        t_list = [int(t_query_ns)] * b_cap

        caller_stream = torch.cuda.current_stream(self.device)
        if caller_stream != self.stream:
            for src_t in (fast_obs, init_noise, sigmas, step_eps):
                if src_t is not None and src_t.is_cuda and src_t.device == self.device:
                    src_t.record_stream(self.stream)
        try:
            with torch.no_grad(), torch.cuda.device(self.device), torch.cuda.stream(self.stream):
                self.stream.wait_stream(caller_stream)
                if init_noise is not None:
                    self.r_noise_st[:m].copy_(init_noise.to(device=self.device, dtype=torch.float32))
                else:
                    self.r_noise_st[:m].normal_()
                if m < b_cap:
                    self.r_noise_st[m:b_cap].zero_()

                if self.head.fast_obs_is_noise:
                    self.r_obs_st[:m].copy_(self.r_noise_st[:m].to(dtype=torch.bfloat16))
                elif fast_obs is not None:
                    self.r_obs_st[:m].copy_(_to_bf16_obs(fast_obs, "rollout_batch.fast_obs", device=self.device))
                else:
                    raise ValueError("fast_obs is required when fast_obs_is_noise=False")
                if m < b_cap:
                    self.r_obs_st[m:b_cap].zero_()

                if sigmas is not None:
                    self.r_sigmas_st[:m].copy_(sigmas.to(device=self.device, dtype=torch.float32))
                else:
                    self.r_sigmas_st[:m].zero_()
                if m < b_cap:
                    self.r_sigmas_st[m:b_cap].zero_()

                if step_eps is not None:
                    self.r_eps_st[:m].copy_(step_eps.to(device=self.device, dtype=torch.float32))
                elif sigmas is not None:
                    self.r_eps_st[:m].normal_()
                else:
                    self.r_eps_st[:m].zero_()
                if m < b_cap:
                    self.r_eps_st[m:b_cap].zero_()

                _slow_tobs, pinned = self.tsc.acquire_read_batch(
                    self.READER_ID,
                    padded_sids,
                    t_list,
                    self.r_pt_st,
                    self.r_seq_st,
                    self.r_tnow_st,
                )
                try:
                    seen_sids: set[int] = set()
                    for idx_s in range(m):
                        sid_val = int(padded_sids[idx_s])
                        if sid_val not in seen_sids:
                            seen_sids.add(sid_val)
                            if int(pinned[idx_s]) < 0:
                                raise RuntimeError(
                                    f"RolloutEngine shard stream {sid_val} has no published Slow state in TemporalStateCache"
                                )
                    self.graphs[b_cap].replay()
                except BaseException:
                    self.stream.synchronize()
                    self.tsc.abort_read_batch(self.READER_ID, pinned)
                    raise
                self.tsc.release_read_batch(self.READER_ID, pinned)
                acts = self.r_act_st[:m].clone()
                lat = self.r_lat_st[:m].clone()
                chns = self.r_chains_st[:m].clone()
                lps = self.r_logprobs_st[:m].clone()
        except BaseException:
            self.stream.synchronize()
            raise
        caller_stream.wait_stream(self.stream)
        if caller_stream != self.stream:
            acts.record_stream(caller_stream)
            lat.record_stream(caller_stream)
            chns.record_stream(caller_stream)
            lps.record_stream(caller_stream)
        return acts, lat, chns, lps

    def run(
        self,
        local_stream_ids: List[int],
        t_query_ns: int,
        fast_obs: Optional[torch.Tensor],
        init_noise: Optional[torch.Tensor],
        sigmas: Optional[torch.Tensor],
        step_eps: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = len(local_stream_ids)
        if m == 0:
            raise ValueError("local_stream_ids must be non-empty")
        with self._lock:
            if m <= self.max_b:
                return self._run_chunk_locked(
                    local_stream_ids, t_query_ns, fast_obs, init_noise, sigmas, step_eps
                )
            acts_l: List[torch.Tensor] = []
            lat_l: List[torch.Tensor] = []
            chns_l: List[torch.Tensor] = []
            lps_l: List[torch.Tensor] = []
            for off in range(0, m, self.max_b):
                end = min(off + self.max_b, m)
                a_i, l_i, c_i, lp_i = self._run_chunk_locked(
                    local_stream_ids[off:end],
                    t_query_ns,
                    fast_obs[off:end] if fast_obs is not None else None,
                    init_noise[off:end] if init_noise is not None else None,
                    sigmas[off:end] if sigmas is not None else None,
                    step_eps[off:end] if step_eps is not None else None,
                )
                acts_l.append(a_i)
                lat_l.append(l_i)
                chns_l.append(c_i)
                lps_l.append(lp_i)
            return (
                torch.cat(acts_l, dim=0),
                torch.cat(lat_l, dim=0),
                torch.cat(chns_l, dim=0),
                torch.cat(lps_l, dim=0),
            )


class EngineWeightTarget(nn.Module):
    """``nn.Module`` adapter exposing ``load_state_dict`` for transactional or single-shot hot weight updates."""

    def __init__(
        self,
        updater: "DeploymentWeightUpdater",
        *,
        key_map: Optional[Callable[[str], str]] = None,
        strict: bool = True,
    ) -> None:
        super().__init__()
        self.updater = updater
        self.key_map = key_map
        self.strict = bool(strict)

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        if assign:
            raise ValueError(
                "EngineWeightTarget does not support assign=True because CUDA Graph tensor addresses must remain fixed"
            )
        self.updater.update_weights(state_dict, key_map=self.key_map, strict=bool(strict and self.strict))
        return nn.modules.module._IncompatibleKeys([], [])


class DeploymentWeightUpdater:
    """Transactional in-place weight updater preserving tensor storage addresses across CUDA Graphs."""

    def __init__(
        self,
        deployment: DualSystemDeployment,
        *,
        engine: Optional[Engine] = None,
    ) -> None:
        if not isinstance(deployment, DualSystemDeployment):
            raise TypeError(f"Expected DualSystemDeployment, got {type(deployment).__name__}")
        self.deployment = deployment
        self._engine = engine
        self._weight_update_lock = threading.RLock()
        self._weight_tx_active: bool = False
        self._tx_strict: bool = True
        self._tx_allow_partial: bool = True
        self._pending_weights: Dict[str, torch.Tensor] = {}
        self._pooled_buffers: List[Optional[torch.Tensor]] = []
        self.weight_version: int = 0
        self.slow_weight_version: int = 0

    def begin_weight_update(self) -> None:
        """Begins a transactional multi-bucket hot weight update."""
        with self._weight_update_lock:
            if self._weight_tx_active:
                raise RuntimeError("A weight update transaction is already active")
            self._pending_weights.clear()
            self._tx_strict = True
            self._tx_allow_partial = True
            self._weight_tx_active = True

    def abort_weight_update(self) -> None:
        """Aborts an active weight update transaction without mutating GPU weights."""
        with self._weight_update_lock:
            self._pending_weights.clear()
            self._tx_strict = True
            self._tx_allow_partial = True
            self._weight_tx_active = False

    def _stage_weight_dict(
        self,
        state_dict: Mapping[str, torch.Tensor],
        *,
        key_map: Optional[Callable[[str], str]] = None,
    ) -> None:
        staged_batch: Dict[str, torch.Tensor] = {}
        for raw_k, val in state_dict.items():
            if not isinstance(val, torch.Tensor):
                raise TypeError(f"Expected torch.Tensor for weight '{raw_k}', got {type(val).__name__}")
            mapped_k = key_map(raw_k) if key_map is not None else raw_k
            if mapped_k in staged_batch:
                raise ValueError(f"Duplicate mapped weight key '{mapped_k}' in staged state_dict")
            staged_batch[mapped_k] = val.detach().to(device="cpu", copy=True)
        self._pending_weights.update(staged_batch)

    def _quiesce_for_weight_update(self):
        return self._engine.paused() if self._engine is not None else nullcontext()

    def _apply_weight_dict_locked(
        self,
        weights: Mapping[str, torch.Tensor],
        *,
        key_map: Optional[Callable[[str], str]] = None,
        strict: bool = True,
        allow_partial: bool = True,
    ) -> int:
        if not weights and allow_partial:
            raise ValueError("Cannot apply an empty weight dictionary")

        def _mod_dev(m: nn.Module) -> torch.device:
            t = next(m.parameters(), None)
            if t is None:
                t = next(m.buffers(), None)
            return t.device if t is not None else torch.device("cpu")

        with nvtx_range("duort.rl.apply_weight_update"):
            res = self.deployment.load_weights(
                weights,
                key_map=key_map,
                strict=strict,
                allow_partial=allow_partial,
            )
        if res.touched_tags:
            self.deployment.calibrate_fp8()
        slow_updated = "slow" in res.touched_tags
        eng = self._engine
        if slow_updated:
            for buf in self._pooled_buffers:
                if buf is not None:
                    buf.zero_()

        sync_devs = {int(d) for d in (eng.all_devices if eng is not None else ())}
        for stages in self.deployment.slow_replicas:
            for stg in stages:
                dev_s = _mod_dev(stg)
                if dev_s.type == "cuda" and dev_s.index is not None:
                    sync_devs.add(int(dev_s.index))
        for head in self.deployment.fast_shards:
            dev_h = _mod_dev(head)
            if dev_h.type == "cuda" and dev_h.index is not None:
                sync_devs.add(int(dev_h.index))
        for d in sorted(sync_devs):
            torch.cuda.synchronize(d)

        if slow_updated and eng is not None and eng.scheduler is not None:
            was_clock_paused = bool(eng.scheduler.is_clock_paused())
            eng.scheduler.reset_all_streams(None)
            if was_clock_paused:
                eng.scheduler.pause_clock()

        if slow_updated:
            self.slow_weight_version += 1
        self.weight_version += 1
        return res.loaded_keys

    def finish_weight_update(
        self,
        *,
        strict: Optional[bool] = None,
        allow_partial: Optional[bool] = None,
    ) -> int:
        """Applies all buckets staged since ``begin_weight_update()`` atomically in-place."""
        with self._weight_update_lock:
            if not self._weight_tx_active:
                raise RuntimeError("begin_weight_update() must be called before finish_weight_update()")
        with self._quiesce_for_weight_update(), self._weight_update_lock:
            if not self._weight_tx_active:
                raise RuntimeError("begin_weight_update() must be called before finish_weight_update()")
            staged = dict(self._pending_weights)
            eff_strict = self._tx_strict if strict is None else bool(strict)
            eff_partial = self._tx_allow_partial if allow_partial is None else bool(allow_partial)
            self._pending_weights.clear()
            self._tx_strict = True
            self._tx_allow_partial = True
            self._weight_tx_active = False
            return self._apply_weight_dict_locked(
                staged, strict=eff_strict, allow_partial=eff_partial
            )

    def update_weights(
        self,
        state_dict: Mapping[str, torch.Tensor],
        *,
        key_map: Optional[Callable[[str], str]] = None,
        strict: bool = True,
        allow_partial: bool = True,
    ) -> int:
        """Stages weights inside an open transaction or applies ``state_dict`` immediately in-place."""
        with self._weight_update_lock:
            if self._weight_tx_active:
                self._stage_weight_dict(state_dict, key_map=key_map)
                self._tx_strict = self._tx_strict and bool(strict)
                self._tx_allow_partial = self._tx_allow_partial and bool(allow_partial)
                return len(state_dict)
        with self._quiesce_for_weight_update(), self._weight_update_lock:
            if self._weight_tx_active:
                self._stage_weight_dict(state_dict, key_map=key_map)
                self._tx_strict = self._tx_strict and bool(strict)
                self._tx_allow_partial = self._tx_allow_partial and bool(allow_partial)
                return len(state_dict)
            return self._apply_weight_dict_locked(
                state_dict, key_map=key_map, strict=strict, allow_partial=allow_partial
            )

    def as_weight_target(
        self,
        *,
        key_map: Optional[Callable[[str], str]] = None,
        strict: bool = True,
    ) -> EngineWeightTarget:
        """Returns an ``nn.Module`` wrapper whose ``load_state_dict`` forwards to ``update_weights``."""
        return EngineWeightTarget(self, key_map=key_map, strict=strict)


class _BatchPauseGate:
    """Reader-writer gate ensuring pause / weight updates wait for in-flight rollout batches."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._readers: int = 0
        self._writers_waiting: int = 0
        self._writer_tid: Optional[int] = None
        self._writer_depth: int = 0

    @contextmanager
    def shared(self) -> Iterator[None]:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_tid == tid:
                reentrant_writer = True
            else:
                reentrant_writer = False
                while self._writer_tid is not None or self._writers_waiting > 0:
                    self._cond.wait()
                self._readers += 1
        try:
            yield
        finally:
            if not reentrant_writer:
                with self._cond:
                    self._readers -= 1
                    if self._readers == 0:
                        self._cond.notify_all()

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        tid = threading.get_ident()
        with self._cond:
            if self._writer_tid == tid:
                self._writer_depth += 1
                reentrant = True
            else:
                reentrant = False
                self._writers_waiting += 1
                try:
                    while self._writer_tid is not None or self._readers > 0:
                        self._cond.wait()
                finally:
                    self._writers_waiting -= 1
                self._writer_tid = tid
                self._writer_depth = 1
        try:
            yield
        finally:
            with self._cond:
                self._writer_depth -= 1
                if not reentrant:
                    self._writer_tid = None
                    self._cond.notify_all()


class RolloutEngine(DeploymentWeightUpdater):
    """RL rollout session wrapping ``duort.Engine`` with Flow-SDE CUDA Graphs, critic hidden pooling, and hot sync."""

    def __init__(
        self,
        model: Optional[str] = None,
        *,
        deployment: Optional[DualSystemDeployment] = None,
        num_streams: int = 1,
        slow_devices: Optional[DeviceSpec] = None,
        fast_devices: Optional[Union[int, Sequence[int]]] = None,
        slow_rate_hz: float = 2.0,
        fast_rate_hz: float = 20.0,
        deadline_ms: Optional[float] = None,
        horizon_ms: Optional[float] = None,
        max_slice_ms: float = 2.0,
        slow_batch_size: int = 4,
        buckets: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
        fast_precision: Optional[str] = None,
        prompt: Optional[Union[str, Sequence[int], torch.Tensor]] = None,
        compile_fast: bool = True,
        auto_start: bool = True,
        model_kwargs: Optional[Dict[str, object]] = None,
        action_dim: Optional[int] = None,
        step_dt_ms: Optional[float] = None,
        rtc_inpaint: Optional[bool] = None,
        interpolate_actions: bool = True,
        anchor_to_slow_obs: bool = False,
        record_pooled_hidden: bool = False,
    ) -> None:
        if num_streams < 1:
            raise ValueError(f"num_streams must be >= 1, got {num_streams}")
        if (model is None) == (deployment is None):
            raise ValueError("Pass exactly one of 'model=...' or 'deployment=...' to RolloutEngine")
        if deployment is not None and (fast_precision is not None or model_kwargs is not None):
            raise ValueError(
                "fast_precision and model_kwargs cannot be passed when deployment=... is already constructed"
            )
        if model is not None:
            slow_topo = _parse_slow_topology((0,) if slow_devices is None else slow_devices)
            if fast_devices is None:
                if len(slow_topo[0]) > 1:
                    raise ValueError(
                        "fast_devices must be specified explicitly when slow_devices uses multi-stage pipeline parallelism"
                    )
                fast_topo = tuple(pipe[0] for pipe in slow_topo)
            else:
                fast_topo = _normalize_fast_devices(fast_devices)
            act_slow = list(slow_topo[: min(int(num_streams), len(slow_topo))])
            act_fast = list(fast_topo[: min(int(num_streams), len(fast_topo))])
            deployment = ModelRegistry.build_for_engine(
                model,
                slow_devices=act_slow,
                fast_devices=act_fast,
                fast_precision="bf16" if fast_precision is None else fast_precision,
                prompt=prompt,
                **(model_kwargs or {}),
            )
            prompt = None

        assert deployment is not None
        for head in deployment.fast_shards:
            if not isinstance(head, FlowFastHead):
                raise TypeError(
                    f"RolloutEngine requires FlowFastHead shards, got {type(head).__name__}"
                )
        self.record_pooled_hidden = bool(record_pooled_hidden)
        pooled_buffers: List[Optional[torch.Tensor]] = [None] * len(deployment.slow_replicas)
        hook_handles: List[Any] = []
        if self.record_pooled_hidden:
            for r, stages in enumerate(deployment.slow_replicas):
                slots_per = (
                    PROMPT_SLOTS_PER_STREAM
                    if (isinstance(stages[0], SlowBackbone) and len(stages[0]._stream_prompt_meta) > 0)
                    else 1
                )
                hook_handles.append(
                    stages[-1].register_forward_hook(
                        self._build_pooled_capture_hook(pooled_buffers, r, int(num_streams), slots_per)
                    )
                )

        try:
            engine = Engine(
                deployment=deployment,
                num_streams=num_streams,
                slow_devices=slow_devices,
                fast_devices=fast_devices,
                slow_rate_hz=slow_rate_hz,
                fast_rate_hz=fast_rate_hz,
                deadline_ms=deadline_ms,
                horizon_ms=horizon_ms,
                max_slice_ms=max_slice_ms,
                slow_batch_size=slow_batch_size,
                buckets=buckets,
                prompt=prompt,
                compile_fast=compile_fast,
                auto_start=False,
                action_dim=action_dim,
                step_dt_ms=step_dt_ms,
                rtc_inpaint=rtc_inpaint,
                interpolate_actions=interpolate_actions,
                anchor_to_slow_obs=anchor_to_slow_obs,
                num_tsc_readers=2,
            )
        finally:
            # Slow stages execute exclusively via captured CUDA Graphs at runtime;
            # removing hooks immediately after compilation avoids mutating deployment or creating reference cycles.
            for h in hook_handles:
                h.remove()

        active_slow_r = len(engine.active_slow_devices)
        if self.record_pooled_hidden and (
            active_slow_r == 0 or any(b is None for b in pooled_buffers[:active_slow_r])
        ):
            engine.stop()
            raise RuntimeError(
                "RolloutEngine(record_pooled_hidden=True) requires an active local Slow stage whose "
                "final forward() returns a 3D hidden tensor [B, S, D]"
            )

        super().__init__(deployment, engine=engine)
        self.engine = engine
        self._batch_gate = _BatchPauseGate()
        self._pooled_buffers = pooled_buffers[:active_slow_r] if self.record_pooled_hidden else []
        self._pooled_read_streams: List[Optional[Tuple[torch.cuda.Stream, threading.Lock]]] = []
        for buf in self._pooled_buffers:
            if buf is not None:
                buf.zero_()
                if buf.is_cuda:
                    torch.cuda.synchronize(buf.device)
                self._pooled_read_streams.append(
                    (torch.cuda.Stream(device=buf.device), threading.Lock()) if buf.is_cuda else None
                )
            else:
                self._pooled_read_streams.append(None)

        ch = deployment.channel
        self._rollout_runners: List[_RolloutShardRunner] = []
        for f, f_dev_id in enumerate(engine.active_fast_devices):
            f_dev = torch.device(f"cuda:{f_dev_id}")
            torch.cuda.synchronize(f_dev)
            self._rollout_runners.append(
                _RolloutShardRunner(
                    head=deployment.fast_shards[f],
                    tsc=engine.fast_tscs[f],
                    channel=ch,
                    buckets=engine._shard_valid_buckets[f],
                    fast_obs_shape=engine.fast_obs_shape,
                    horizon_steps=engine.horizon_steps,
                    action_dim=engine.action_dim,
                    device=f_dev,
                    max_pinned_cap=max(engine.scheduler.fast_shard_num_streams(f), 64),
                )
            )
        if auto_start:
            engine.start()

    @staticmethod
    def _build_pooled_capture_hook(
        pooled_buffers: List[Optional[torch.Tensor]],
        replica_idx: int,
        num_streams: int,
        slots_per_stream: int,
    ) -> Callable:
        def _hook(_mod: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
            if len(inputs) < 2 or not isinstance(inputs[1], SlowCaptureContext):
                return
            if not isinstance(output, torch.Tensor) or output.ndim != 3:
                return
            ctx = inputs[1]
            buf = pooled_buffers[replica_idx]
            if buf is None:
                buf = torch.zeros(
                    (num_streams, int(output.size(-1))),
                    dtype=torch.float32,
                    device=output.device,
                )
                pooled_buffers[replica_idx] = buf
            record_pooled_hidden_step(output, ctx, buf, slots_per_stream=slots_per_stream)

        return _hook

    @classmethod
    def from_state_dict(
        cls,
        model_type: str,
        config: Mapping[str, Any],
        state_dict: Mapping[str, torch.Tensor],
        *,
        num_streams: int = 1,
        slow_devices: DeviceSpec = 0,
        fast_devices: Optional[Union[int, Sequence[int]]] = None,
        slow_rate_hz: float = 2.0,
        fast_rate_hz: float = 20.0,
        deadline_ms: Optional[float] = None,
        horizon_ms: Optional[float] = None,
        max_slice_ms: float = 2.0,
        slow_batch_size: int = 4,
        buckets: Sequence[int] = (1, 2, 4, 8, 16, 32, 64),
        fast_precision: str = "bf16",
        prompt: Optional[Union[str, Sequence[int], torch.Tensor]] = None,
        compile_fast: bool = True,
        auto_start: bool = True,
        action_dim: Optional[int] = None,
        step_dt_ms: Optional[float] = None,
        rtc_inpaint: Optional[bool] = None,
        interpolate_actions: bool = True,
        anchor_to_slow_obs: bool = False,
        record_pooled_hidden: bool = False,
        strict: bool = True,
        **model_kwargs: Any,
    ) -> "RolloutEngine":
        """Constructs a ``RolloutEngine`` directly from an in-memory ``config`` and ``state_dict``."""
        if num_streams < 1:
            raise ValueError(f"num_streams must be >= 1, got {num_streams}")
        slow_topo = _parse_slow_topology(slow_devices)
        if fast_devices is None:
            if len(slow_topo[0]) > 1:
                raise ValueError(
                    "fast_devices must be specified explicitly when slow_devices uses multi-stage pipeline parallelism"
                )
            fast_topo = tuple(pipe[0] for pipe in slow_topo)
        else:
            fast_topo = _normalize_fast_devices(fast_devices)
        act_slow = list(slow_topo[: min(int(num_streams), len(slow_topo))])
        act_fast = list(fast_topo[: min(int(num_streams), len(fast_topo))])
        dep = build_deployment_from_state_dict(
            model_type,
            config,
            state_dict,
            slow_devices=act_slow,
            fast_devices=act_fast,
            fast_precision=fast_precision,
            prompt=prompt,
            strict=strict,
            **model_kwargs,
        )
        return cls(
            deployment=dep,
            num_streams=num_streams,
            slow_devices=act_slow,
            fast_devices=act_fast,
            slow_rate_hz=slow_rate_hz,
            fast_rate_hz=fast_rate_hz,
            deadline_ms=deadline_ms,
            horizon_ms=horizon_ms,
            max_slice_ms=max_slice_ms,
            slow_batch_size=slow_batch_size,
            buckets=buckets,
            compile_fast=compile_fast,
            auto_start=auto_start,
            action_dim=action_dim,
            step_dt_ms=step_dt_ms,
            rtc_inpaint=rtc_inpaint,
            interpolate_actions=interpolate_actions,
            anchor_to_slow_obs=anchor_to_slow_obs,
            record_pooled_hidden=record_pooled_hidden,
        )

    @property
    def num_streams(self) -> int:
        return self.engine.num_streams

    def start(self) -> "RolloutEngine":
        with self._batch_gate.exclusive():
            self.engine.start()
        return self

    def stop(self) -> None:
        with self._batch_gate.exclusive(), ExitStack() as stack:
            for r in self._rollout_runners:
                stack.enter_context(r._lock)
                r.stream.synchronize()
            self.engine.stop()

    def pause(self) -> bool:
        with self._batch_gate.exclusive(), ExitStack() as stack:
            for r in self._rollout_runners:
                stack.enter_context(r._lock)
                r.stream.synchronize()
            return self.engine.pause()

    def resume(self) -> None:
        with self._batch_gate.exclusive():
            self.engine.resume()

    def reset(self, q_init: Optional[torch.Tensor] = None) -> None:
        sched = self.engine._require_compiled()
        with self.paused():
            was_clock_paused = bool(sched.is_clock_paused())
            try:
                sched.reset_all_streams(q_init)
            finally:
                if was_clock_paused:
                    sched.pause_clock()
            for buf in self._pooled_buffers:
                if buf is not None:
                    buf.zero_()

    @contextmanager
    def paused(self) -> Iterator[None]:
        with self._batch_gate.exclusive(), ExitStack() as stack:
            for r in self._rollout_runners:
                stack.enter_context(r._lock)
                r.stream.synchronize()
            stack.enter_context(self.engine.paused())
            yield

    def _quiesce_for_weight_update(self):
        return self.paused()

    def __enter__(self) -> "RolloutEngine":
        return self.start()

    def __exit__(self, *_exc: object) -> None:
        self.stop()

    def set_prompt(self, prompt: Union[str, Sequence[int], torch.Tensor], **kwargs: Any) -> None:
        with self._batch_gate.shared():
            self.engine.set_prompt(prompt, **kwargs)

    def set_state(self, state: torch.Tensor) -> None:
        with self.paused():
            self.engine.set_state(state)

    def infer_batch(
        self,
        slow_obs: Optional[torch.Tensor] = None,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        if self.record_pooled_hidden and slow_obs is not None and not kwargs.get("wait_slow", True):
            raise ValueError(
                "wait_slow=False with slow_obs cannot be combined with record_pooled_hidden=True; "
                "critic hidden pooling requires synchronous Slow refreshes"
            )
        with self._batch_gate.shared():
            return self.engine.infer_batch(slow_obs, *args, **kwargs)

    def rollout_batch(
        self,
        slow_obs: Optional[torch.Tensor] = None,
        fast_obs: Optional[torch.Tensor] = None,
        *,
        init_noise: Optional[torch.Tensor] = None,
        sigmas: Optional[torch.Tensor] = None,
        step_eps: Optional[torch.Tensor] = None,
        prompts: Optional[Sequence[Union[str, Sequence[int], torch.Tensor]]] = None,
        states: Optional[Union[Sequence[Any], torch.Tensor]] = None,
        stream_ids: Optional[Sequence[int]] = None,
        wait_slow: bool = True,
        cpu: bool = False,
        timeout_s: float = 10.0,
    ) -> RolloutTrace:
        """Runs a CUDA-Graph-captured Flow-SDE rollout returning ``RolloutTrace``.

        When ``wait_slow=False`` on initialized streams, ``slow_obs`` (along with any accompanying ``prompts`` /
        ``states``) is sampled asynchronously only for streams due under ``should_refresh_slow()``; pass
        ``wait_slow=True`` to force an immediate synchronous Slow update.
        """
        if self.record_pooled_hidden and slow_obs is not None and not wait_slow:
            raise ValueError(
                "wait_slow=False with slow_obs cannot be combined with record_pooled_hidden=True; "
                "critic hidden pooling requires synchronous Slow refreshes"
            )
        with nvtx_range("duort.rl.rollout_batch"), self._batch_gate.shared():
            return self._rollout_batch_impl(
                slow_obs=slow_obs,
                fast_obs=fast_obs,
                init_noise=init_noise,
                sigmas=sigmas,
                step_eps=step_eps,
                prompts=prompts,
                states=states,
                stream_ids=stream_ids,
                wait_slow=wait_slow,
                cpu=cpu,
                timeout_s=timeout_s,
            )

    def _rollout_batch_impl(
        self,
        *,
        slow_obs: Optional[torch.Tensor],
        fast_obs: Optional[torch.Tensor],
        init_noise: Optional[torch.Tensor],
        sigmas: Optional[torch.Tensor],
        step_eps: Optional[torch.Tensor],
        prompts: Optional[Sequence[Union[str, Sequence[int], torch.Tensor]]],
        states: Optional[Union[Sequence[Any], torch.Tensor]],
        stream_ids: Optional[Sequence[int]],
        wait_slow: bool,
        cpu: bool,
        timeout_s: float,
    ) -> RolloutTrace:
        eng = self.engine
        sched = eng._require_compiled()
        assert eng._fast_spec is not None
        if not eng._running:
            raise RuntimeError("RolloutEngine must be started before calling rollout_batch()")
        if sched.is_clock_paused():
            raise RuntimeError("Cannot call rollout_batch() while engine clock is paused")

        for name_t, val_t in (
            ("slow_obs", slow_obs),
            ("fast_obs", fast_obs),
            ("init_noise", init_noise),
            ("sigmas", sigmas),
            ("step_eps", step_eps),
        ):
            if val_t is not None and val_t.ndim < 1:
                raise ValueError(f"Expected {name_t} with batch dimension, got shape {tuple(val_t.shape)}")
        if slow_obs is not None and not (slow_obs.is_floating_point() or slow_obs.dtype == torch.uint8):
            raise TypeError(
                f"Expected floating-point or uint8 tensor for slow_obs, got {slow_obs.dtype}"
            )
        if fast_obs is not None:
            if eng._fast_spec.fast_obs_is_noise:
                if not fast_obs.is_floating_point():
                    raise TypeError(
                        f"Expected floating-point tensor for fast_obs noise, got {fast_obs.dtype}"
                    )
            elif not (fast_obs.is_floating_point() or fast_obs.dtype == torch.uint8):
                raise TypeError(
                    f"Expected floating-point or uint8 tensor for fast_obs, got {fast_obs.dtype}"
                )
        for name_t, val_t in (
            ("init_noise", init_noise),
            ("sigmas", sigmas),
            ("step_eps", step_eps),
        ):
            if val_t is not None and not val_t.is_floating_point():
                raise TypeError(f"Expected floating-point tensor for {name_t}, got {val_t.dtype}")
        if sigmas is not None and sigmas.ndim != 2:
            raise ValueError(f"Expected 2D sigmas [B|1, num_steps], got shape {tuple(sigmas.shape)}")

        if slow_obs is not None:
            B = int(slow_obs.size(0))
        elif fast_obs is not None:
            B = int(fast_obs.size(0))
        elif init_noise is not None:
            B = int(init_noise.size(0))
        elif step_eps is not None:
            B = int(step_eps.size(0))
        elif sigmas is not None and int(sigmas.size(0)) != 1:
            B = int(sigmas.size(0))
        elif stream_ids is not None:
            B = len(stream_ids)
        else:
            B = eng.num_streams

        sids = eng._normalize_batch_streams(B, stream_ids)
        r0 = self._rollout_runners[0]
        if fast_obs is not None:
            exp_f = (B, *eng.fast_obs_shape)
            if fast_obs.shape != exp_f:
                raise ValueError(f"Expected fast_obs of shape {exp_f}, got {tuple(fast_obs.shape)}")
            if eng._fast_spec.fast_obs_is_noise:
                if init_noise is not None and init_noise is not fast_obs:
                    raise ValueError(
                        "Pass either init_noise or fast_obs (not both) when fast_obs_is_noise=True"
                    )
                init_noise = fast_obs
                fast_obs = None
        elif not eng._fast_spec.fast_obs_is_noise:
            raise ValueError(
                "fast_obs is required for this model because its Fast stage consumes state rather than flow noise"
            )

        if init_noise is not None:
            exp_n = (B, r0.latent_chunk, r0.latent_dim)
            if init_noise.shape != exp_n:
                raise ValueError(f"Expected init_noise of shape {exp_n}, got {tuple(init_noise.shape)}")
        if sigmas is not None:
            if sigmas.ndim == 2 and sigmas.size(0) == 1 and B > 1:
                sigmas = sigmas.expand(B, -1)
            exp_s = (B, r0.num_steps)
            if sigmas.shape != exp_s:
                raise ValueError(f"Expected sigmas of shape {exp_s}, got {tuple(sigmas.shape)}")
        if step_eps is not None:
            exp_e = (B, r0.num_steps, r0.latent_chunk, r0.latent_dim)
            if step_eps.shape != exp_e:
                raise ValueError(f"Expected step_eps of shape {exp_e}, got {tuple(step_eps.shape)}")

        deadline = time.monotonic() + float(timeout_s)
        eng._prepare_slow_for_batch(
            sids, slow_obs, prompts, states, wait_slow=wait_slow, deadline=deadline, timeout_s=timeout_s
        )

        t_query_ns = sched.now_ns()
        F = len(eng.active_fast_devices)
        if F == 1:
            acts, lat, chns, lps = r0.run(sids, t_query_ns, fast_obs, init_noise, sigmas, step_eps)
        else:
            out_dev = torch.device("cpu") if cpu else r0.device
            acts = torch.empty((B, r0.horizon_steps, r0.action_dim), dtype=torch.float32, device=out_dev)
            lat = torch.empty((B, r0.latent_chunk, r0.latent_dim), dtype=torch.float32, device=out_dev)
            chns = torch.empty(
                (B, r0.num_steps + 1, r0.latent_chunk, r0.latent_dim), dtype=torch.float32, device=out_dev
            )
            lps = torch.empty(
                (B, r0.num_steps, r0.latent_chunk, r0.latent_dim), dtype=torch.float32, device=out_dev
            )
            for f in range(F):
                f_pairs = [(i, sids[i]) for i in range(B) if (sids[i] % F) == f]
                if not f_pairs:
                    continue
                f_idx = [p[0] for p in f_pairs]
                local_sids = [p[1] // F for p in f_pairs]
                s_act, s_lat, s_ch, s_lp = self._rollout_runners[f].run(
                    local_sids,
                    t_query_ns,
                    fast_obs[f_idx] if fast_obs is not None else None,
                    init_noise[f_idx] if init_noise is not None else None,
                    sigmas[f_idx] if sigmas is not None else None,
                    step_eps[f_idx] if step_eps is not None else None,
                )
                idx_t = torch.tensor(f_idx, dtype=torch.long, device=out_dev)
                acts.index_copy_(0, idx_t, s_act.to(out_dev))
                lat.index_copy_(0, idx_t, s_lat.to(out_dev))
                chns.index_copy_(0, idx_t, s_ch.to(out_dev))
                lps.index_copy_(0, idx_t, s_lp.to(out_dev))

        if cpu:
            acts = acts.cpu()
            lat = lat.cpu()
            chns = chns.cpu()
            lps = lps.cpu()
        return RolloutTrace(
            actions=acts,
            latent_actions=lat,
            chains=chns,
            transition_logprobs=lps,
        )

    def _read_replica_pooled(self, replica_idx: int, stream_ids: List[int]) -> torch.Tensor:
        self.engine._require_compiled()
        buf = self._pooled_buffers[replica_idx]
        assert buf is not None
        st_entry = self._pooled_read_streams[replica_idx]
        if st_entry is None:
            idx_t = torch.tensor(stream_ids, dtype=torch.long, device=buf.device)
            return buf.index_select(0, idx_t)
        rd_st, rd_lk = st_entry
        caller_st = torch.cuda.current_stream(buf.device)
        with rd_lk, torch.cuda.device(buf.device), torch.cuda.stream(rd_st):
            idx_t = torch.tensor(stream_ids, dtype=torch.long, device=buf.device)
            out = buf.index_select(0, idx_t)
            rd_st.synchronize()
        if caller_st != rd_st:
            out.record_stream(caller_st)
        return out

    def read_pooled_hidden(
        self,
        stream_ids: Optional[Sequence[int]] = None,
        *,
        cpu: bool = False,
        timeout_s: float = 10.0,
    ) -> torch.Tensor:
        """Returns the latest masked-mean Slow hidden summary ``[B, hidden_dim]`` in FP32 for ``stream_ids``."""
        if not self.record_pooled_hidden or not self._pooled_buffers or self._pooled_buffers[0] is None:
            raise RuntimeError("read_pooled_hidden() requires RolloutEngine(..., record_pooled_hidden=True)")
        with self._batch_gate.exclusive():
            eng = self.engine
            sched = eng._require_compiled()
            sids = (
                list(range(eng.num_streams))
                if stream_ids is None
                else eng._normalize_batch_streams(len(stream_ids), stream_ids)
            )
            R = eng._active_slow_replica_count()
            needed_replicas = {sid % R for sid in sids} if R > 0 else set()
            deadline = time.monotonic() + float(timeout_s)
            for s in range(eng.num_streams):
                if R > 0 and (s % R) not in needed_replicas:
                    continue
                while sched.busy_slow_prompt_rows(s) != (-1, -1):
                    if not eng._running or sched.is_clock_paused():
                        raise RuntimeError(
                            f"Stream {s} has unsettled Slow work while engine is stopped or clock-paused"
                        )
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Timed out after {timeout_s:.1f}s waiting for Slow work to settle before read_pooled_hidden()"
                        )
                    time.sleep(0.0005)
            for sid in sids:
                if not sched.stream_has_slow(sid):
                    raise RuntimeError(f"Stream {sid} has no published Slow state for read_pooled_hidden()")
            buf0 = self._pooled_buffers[0]
            assert buf0 is not None
            if R == 1:
                out = self._read_replica_pooled(0, sids)
                return out.cpu() if cpu else out

            out_dev = torch.device("cpu") if cpu else buf0.device
            out = torch.empty((len(sids), int(buf0.size(1))), dtype=torch.float32, device=out_dev)
            for r in range(R):
                r_pairs = [(i, sids[i]) for i in range(len(sids)) if (sids[i] % R) == r]
                if not r_pairs:
                    continue
                vals = self._read_replica_pooled(r, [p[1] for p in r_pairs]).to(out_dev)
                idx_out = torch.tensor([p[0] for p in r_pairs], dtype=torch.long, device=out_dev)
                out.index_copy_(0, idx_out, vals)
            return out


__all__ = [
    "DeploymentWeightUpdater",
    "EngineWeightTarget",
    "RolloutEngine",
    "RolloutTrace",
    "build_deployment_from_state_dict",
    "flow_sde_euler_step",
    "flow_sde_sigmas",
    "record_pooled_hidden_step",
    "run_flow_sde_rollout",
]
