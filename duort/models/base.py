from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
import copy
from dataclasses import dataclass, field
import functools
import importlib
import inspect
from pathlib import Path
import pkgutil
import threading
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ContextManager,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    Union,
)
import weakref

import torch
import torch.nn as nn

from ..nvtx import nvtx_range

from ..channel import SemanticStateView, SlowCaptureContext, TemporalChannel

if TYPE_CHECKING:
    from .hub import DeploymentWeightMap, WeightBinder, WeightLoadResult

VALID_FAST_PRECISIONS: Tuple[str, ...] = ("bf16", "fp8")
PROMPT_SLOTS_PER_STREAM: int = 4
class _SidSentinelType:
    def __deepcopy__(self, _memo: Any) -> "_SidSentinelType":
        return self


_PROMPT_LOCK_GUARD = threading.Lock()
_PROMPT_TLS = threading.local()
_SID_SENTINEL = _SidSentinelType()
_PROMPT_STREAMS: Dict[torch.device, Tuple[torch.cuda.Stream, threading.Lock]] = {}
_STAGE_STREAM_LOCKS: "weakref.WeakKeyDictionary[nn.Module, Dict[int, threading.RLock]]" = weakref.WeakKeyDictionary()


def _get_prompt_cuda_stream(dev: torch.device) -> Optional[Tuple[torch.cuda.Stream, threading.Lock]]:
    if dev.type != "cuda":
        return None
    with _PROMPT_LOCK_GUARD:
        entry = _PROMPT_STREAMS.get(dev)
        if entry is None:
            entry = (torch.cuda.Stream(device=dev), threading.Lock())
            _PROMPT_STREAMS[dev] = entry
        return entry


def _get_stage_stream_lock(stage: nn.Module, stream_id: int) -> threading.RLock:
    with _PROMPT_LOCK_GUARD:
        per_stream = _STAGE_STREAM_LOCKS.get(stage)
        if per_stream is None:
            per_stream = {}
            _STAGE_STREAM_LOCKS[stage] = per_stream
        lk = per_stream.get(stream_id)
        if lk is None:
            lk = threading.RLock()
            per_stream[stream_id] = lk
        return lk


def validate_fast_precision(fast_precision: str) -> str:
    if fast_precision not in VALID_FAST_PRECISIONS:
        raise ValueError(
            f"fast_precision must be one of {VALID_FAST_PRECISIONS}, got {fast_precision!r}"
        )
    return fast_precision


def _prompt_cache_atom(val: Any) -> Tuple[bool, Any]:
    if val is None or isinstance(val, (bool, int, float, str, bytes)):
        return True, (type(val), val)
    if isinstance(val, torch.Tensor):
        if val.is_cuda or val.numel() > 4096:
            return False, None
        arr = val.detach().reshape(-1).contiguous().view(torch.uint8).numpy()
        return True, ("cpu_tensor", val.dtype, tuple(val.shape), arr.tobytes())
    if isinstance(val, (list, tuple)):
        if len(val) > 4096:
            return False, None
        items: List[Any] = []
        for x in val:
            ok, k = _prompt_cache_atom(x)
            if not ok:
                return False, None
            items.append(k)
        return True, (tuple, tuple(items))
    if isinstance(val, dict):
        if len(val) > 256:
            return False, None
        if not (all(isinstance(k, str) for k in val) or all(type(k) is int for k in val)):
            return False, None
        kv_items: List[Any] = []
        for dk in sorted(val.keys()):
            ok, vk = _prompt_cache_atom(val[dk])
            if not ok:
                return False, None
            kv_items.append((dk, vk))
        return True, (dict, tuple(kv_items))
    return False, None


def _build_bound_prompt_cache_key(
    sig: inspect.Signature, bound: inspect.BoundArguments
) -> Tuple[Optional[int], Optional[Any], bool]:
    params = list(sig.parameters.values())[1:]
    var_kw_name = next((p.name for p in params if p.kind == inspect.Parameter.VAR_KEYWORD), None)
    raw_sid: Any = bound.arguments.get("stream_id", None)
    if var_kw_name is not None and raw_sid is None:
        raw_sid = bound.arguments.get(var_kw_name, {}).get("stream_id", None)
    if raw_sid is not None and (not isinstance(raw_sid, int) or isinstance(raw_sid, bool)):
        return None, None, True
    sid_opt: Optional[int] = int(raw_sid) if raw_sid is not None else None

    full_bound = sig.bind(*bound.args, **bound.kwargs)
    full_bound.apply_defaults()
    force_exec = False
    parts: List[Any] = []
    for p in params:
        if p.name in ("stream_id", "busy_rows"):
            continue
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            raw_kw = dict(full_bound.arguments.get(p.name, {}))
            if bool(raw_kw.get("reset_episode", False)):
                force_exec = True
            extra_d = {
                k: (False if k == "reset_episode" else v)
                for k, v in raw_kw.items()
                if k not in ("stream_id", "busy_rows")
            }
            ok, atom = _prompt_cache_atom(extra_d)
        else:
            val = full_bound.arguments.get(p.name)
            if p.name == "reset_episode":
                if bool(val):
                    force_exec = True
                val = False
            ok, atom = _prompt_cache_atom(val)
        if not ok:
            return sid_opt, None, force_exec
        parts.append((p.name, atom))
    return sid_opt, tuple(parts), force_exec


def _snapshot_prompt_val(val: Any) -> Any:
    if val is _SID_SENTINEL:
        return val
    if isinstance(val, torch.Tensor):
        return val.detach().to(device="cpu", copy=True)
    if isinstance(val, list):
        return [_snapshot_prompt_val(x) for x in val]
    if isinstance(val, tuple):
        return tuple(_snapshot_prompt_val(x) for x in val)
    if isinstance(val, dict):
        return {k: _snapshot_prompt_val(v) for k, v in val.items()}
    return copy.deepcopy(val)


def _flush_deferred_prompt_streams() -> None:
    deferred: Dict[torch.device, Tuple[torch.cuda.Stream, threading.Lock]] = getattr(
        _PROMPT_TLS, "deferred_streams", {}
    )
    if not deferred:
        return
    for upd_st, dev_lk in deferred.values():
        with dev_lk:
            upd_st.synchronize()
    deferred.clear()
    written: Optional[Set[Tuple[int, Optional[int]]]] = getattr(_PROMPT_TLS, "deferred_written_rows", None)
    if written is not None:
        written.clear()
    tensors: Optional[List[torch.Tensor]] = getattr(_PROMPT_TLS, "deferred_tensors", None)
    if tensors is not None:
        tensors.clear()


@contextmanager
def _defer_prompt_sync(stage_streams: Sequence[Tuple["SlowBackbone", int]]) -> Iterator[None]:
    """Acquires target stream locks in canonical order and coalesces ``upd_st.synchronize()`` until exit."""
    cur_depth = getattr(_PROMPT_TLS, "defer_sync_depth", 0)
    unique_pairs: Dict[Tuple[int, int], Tuple["SlowBackbone", int]] = {}
    for stg, sid in stage_streams:
        cap = len(stg._stream_prompt_meta)
        if 0 <= sid < cap:
            unique_pairs[(id(stg), int(sid))] = (stg, int(sid))
    ordered_locks = [
        _get_stage_stream_lock(stg, sid)
        for _, (stg, sid) in sorted(unique_pairs.items(), key=lambda kv: kv[0])
    ]
    if cur_depth == 0:
        _PROMPT_TLS.deferred_streams = {}
        _PROMPT_TLS.deferred_written_rows = set()
        _PROMPT_TLS.deferred_tensors = []
    with ExitStack() as lock_stack:
        for lk in ordered_locks:
            lock_stack.enter_context(lk)
        _PROMPT_TLS.defer_sync_depth = cur_depth + 1
        try:
            yield
        finally:
            _PROMPT_TLS.defer_sync_depth = cur_depth
            if cur_depth == 0:
                try:
                    _flush_deferred_prompt_streams()
                finally:
                    _PROMPT_TLS.deferred_streams = {}
                    _PROMPT_TLS.deferred_written_rows = set()
                    _PROMPT_TLS.deferred_tensors = []


class SlowBackbone(nn.Module):
    """System-2 backbone base class.

    Subclasses define ``channel`` and ``obs_shape`` and publish KV or hidden states in ``forward(obs, ctx)``
    via ``ctx.write_layer_kv(...)`` or ``ctx.write_hidden_state(...)``.
    """

    channel: TemporalChannel
    obs_shape: Tuple[int, ...]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        orig_set_state = cls.__dict__.get("set_state")
        if orig_set_state is not None and not getattr(orig_set_state, "_duort_state_tracked", False):
            @functools.wraps(orig_set_state)
            def _wrapped_set_state(self: "SlowBackbone", *args: Any, **kw: Any) -> Any:
                res = orig_set_state(self, *args, **kw)
                self.invalidate_prompt_cache()
                return res

            _wrapped_set_state._duort_state_tracked = True  # type: ignore[attr-defined]
            cls.set_state = _wrapped_set_state  # type: ignore[method-assign]

        orig_set_prompt = cls.__dict__.get("set_prompt")
        if orig_set_prompt is None or getattr(orig_set_prompt, "_duort_prompt_tracked", False):
            return
        sig = inspect.signature(orig_set_prompt)
        cls._set_prompt_accepts_stream_id = "stream_id" in sig.parameters or any(  # type: ignore[attr-defined]
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )

        @functools.wraps(orig_set_prompt)
        def _wrapped_set_prompt(self: "SlowBackbone", *args: Any, **kw: Any) -> Any:
            depth = getattr(_PROMPT_TLS, "depth", 0)
            if depth > 0:
                _PROMPT_TLS.depth = depth + 1
                try:
                    return orig_set_prompt(self, *args, **kw)
                finally:
                    _PROMPT_TLS.depth = depth

            bound = sig.bind(self, *args, **kw)
            sid_opt, ckey, force_exec = _build_bound_prompt_cache_key(sig, bound)
            stream_lk: ContextManager[Any] = (
                _get_stage_stream_lock(self, sid_opt)
                if (sid_opt is not None and 0 <= sid_opt < len(self._stream_prompt_meta))
                else nullcontext()
            )
            with stream_lk:
                if (
                    not force_exec
                    and sid_opt is not None
                    and ckey is not None
                    and 0 <= sid_opt < len(self._stream_active_prompt_keys)
                    and self._stream_active_prompt_keys[sid_opt] == ckey
                ):
                    return None
                if getattr(_PROMPT_TLS, "defer_sync_depth", 0) > 0:
                    written: Set[Tuple[int, Optional[int]]] = getattr(_PROMPT_TLS, "deferred_written_rows", set())
                    if written:
                        need_flush = (id(self), None) in written
                        if not need_flush and sid_opt is not None and 0 <= sid_opt < len(self._stream_prompt_meta):
                            _, cur_row = self._stream_prompt_meta[sid_opt]
                            need_flush = (id(self), cur_row) in written
                        elif not need_flush and sid_opt is None:
                            need_flush = any(st_id == id(self) for st_id, _ in written)
                        if need_flush:
                            _flush_deferred_prompt_streams()
                _PROMPT_TLS.depth = 1
                try:
                    res = orig_set_prompt(self, *args, **kw)
                finally:
                    _PROMPT_TLS.depth = 0
                self._record_bound_prompt_call(sig, bound, cache_key=ckey, resolved_stream_id=sid_opt)
                return res

        _wrapped_set_prompt._duort_prompt_tracked = True  # type: ignore[attr-defined]
        cls.set_prompt = _wrapped_set_prompt  # type: ignore[method-assign]

    def __init__(self) -> None:
        super().__init__()
        self._stream_prompt_meta: List[Tuple[int, int]] = []
        self._stream_prompt_inputs: List[Optional[Tuple[Tuple[Any, ...], Dict[str, Any]]]] = []
        self._stream_active_prompt_keys: List[Optional[Any]] = []
        self._pending_default_prompt: Optional[Union[str, Sequence[int], torch.Tensor]] = None
        self._checkpoint_dir: Optional[Path] = None

    def invalidate_prompt_cache(self) -> None:
        cap = len(self._stream_prompt_meta)
        if cap == 0:
            self._stream_active_prompt_keys = []
            return
        locks = [_get_stage_stream_lock(self, s) for s in range(cap)]
        for lk in locks:
            lk.acquire()
        try:
            self._stream_active_prompt_keys = [None] * cap
        finally:
            for lk in reversed(locks):
                lk.release()

    def _init_prompt_ring(
        self,
        prompt_len: int,
        embed_dim: int,
        default_seq_len: int,
        device: torch.device,
        *,
        state_dim: int = 0,
    ) -> None:
        # 4-slot Pigeonhole ring per stream:
        # (1 active + 1 pending in mailbox + 1 in-flight on GPU + 1 guaranteed free write slot)
        self.register_buffer(
            "lang_embeds",
            torch.zeros(
                (PROMPT_SLOTS_PER_STREAM, prompt_len, embed_dim),
                dtype=torch.bfloat16,
                device=device,
            ),
        )
        self.register_buffer(
            "stream_seq_lens_gpu",
            torch.full((PROMPT_SLOTS_PER_STREAM,), int(default_seq_len), dtype=torch.int32, device=device),
        )
        if state_dim > 0:
            self.register_buffer(
                "slot_states",
                torch.zeros((PROMPT_SLOTS_PER_STREAM, int(state_dim)), dtype=torch.bfloat16, device=device),
            )
        else:
            self.slot_states = None
        self._stream_prompt_meta = [(int(default_seq_len), 0)]
        self._stream_prompt_inputs = [None]
        self._stream_active_prompt_keys = [None]

    @property
    def accepts_slow_state(self) -> bool:
        return getattr(self, "slot_states", None) is not None

    @torch.no_grad()
    def ensure_stream_capacity(self, num_streams: int) -> None:
        if num_streams < 1:
            raise ValueError(f"num_streams must be >= 1, got {num_streams}")
        cur_cap = len(self._stream_prompt_meta)
        if cur_cap == 0 or num_streams <= cur_cap:
            return
        extra = num_streams - cur_cap
        s0_seq_len, s0_row = self._stream_prompt_meta[0]
        base_emb = self.lang_embeds[s0_row : s0_row + 1].repeat(extra * PROMPT_SLOTS_PER_STREAM, 1, 1)  # type: ignore[index]
        base_seq = self.stream_seq_lens_gpu[s0_row : s0_row + 1].repeat(extra * PROMPT_SLOTS_PER_STREAM)  # type: ignore[index]
        self.register_buffer("lang_embeds", torch.cat([self.lang_embeds, base_emb], dim=0).contiguous())  # type: ignore[list-item]
        self.register_buffer("stream_seq_lens_gpu", torch.cat([self.stream_seq_lens_gpu, base_seq], dim=0).contiguous())  # type: ignore[list-item]
        if self.slot_states is not None:
            base_st = self.slot_states[s0_row : s0_row + 1].repeat(extra * PROMPT_SLOTS_PER_STREAM, 1)
            self.register_buffer("slot_states", torch.cat([self.slot_states, base_st], dim=0).contiguous())
        s0_inp = self._stream_prompt_inputs[0] if self._stream_prompt_inputs else None
        s0_key = self._stream_active_prompt_keys[0] if self._stream_active_prompt_keys else None
        for s in range(cur_cap, num_streams):
            self._stream_prompt_meta.append((s0_seq_len, PROMPT_SLOTS_PER_STREAM * s))
            self._stream_prompt_inputs.append(
                (_snapshot_prompt_val(s0_inp[0]), _snapshot_prompt_val(s0_inp[1]))
                if s0_inp is not None
                else None
            )
            self._stream_active_prompt_keys.append(s0_key)

    def _record_bound_prompt_call(
        self,
        sig: inspect.Signature,
        bound: inspect.BoundArguments,
        *,
        cache_key: Optional[Any] = None,
        resolved_stream_id: Optional[int] = None,
    ) -> None:
        cap = len(self._stream_prompt_meta)
        if cap == 0:
            return
        if len(self._stream_active_prompt_keys) < cap:
            self._stream_active_prompt_keys.extend([None] * (cap - len(self._stream_active_prompt_keys)))
        skip_reset = {"busy_rows", "reset_episode", "state"} if self.accepts_slow_state else {"busy_rows", "reset_episode"}
        params = list(sig.parameters.values())[1:]
        var_kw_name = next((p.name for p in params if p.kind == inspect.Parameter.VAR_KEYWORD), None)
        stream_id: Any = resolved_stream_id if resolved_stream_id is not None else bound.arguments.get("stream_id", None)
        if var_kw_name is not None and stream_id is None:
            stream_id = bound.arguments.get(var_kw_name, {}).get("stream_id", None)

        replay_bound = sig.bind(*bound.args, **bound.kwargs)
        has_var_pos = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL and replay_bound.arguments.get(p.name)
            for p in params
        )
        has_pos_only = any(p.kind == inspect.Parameter.POSITIONAL_ONLY for p in params)
        if has_var_pos or has_pos_only:
            replay_bound.apply_defaults()
        for p in params:
            if p.name in skip_reset and p.name in replay_bound.arguments and p.default is not inspect.Parameter.empty:
                if has_var_pos or has_pos_only:
                    replay_bound.arguments[p.name] = p.default
                else:
                    del replay_bound.arguments[p.name]
        if var_kw_name is not None and var_kw_name in replay_bound.arguments:
            replay_bound.arguments[var_kw_name] = {
                k: v for k, v in replay_bound.arguments[var_kw_name].items() if k not in skip_reset
            }
        if "stream_id" in sig.parameters:
            if sig.parameters["stream_id"].kind == inspect.Parameter.POSITIONAL_ONLY or has_var_pos:
                replay_bound.apply_defaults()
            replay_bound.arguments["stream_id"] = _SID_SENTINEL
        elif var_kw_name is not None:
            replay_bound.arguments.setdefault(var_kw_name, {})["stream_id"] = _SID_SENTINEL

        snap_args = _snapshot_prompt_val(replay_bound.args[1:])
        snap_kw = _snapshot_prompt_val(replay_bound.kwargs)
        if stream_id is not None:
            s = int(stream_id)
            if 0 <= s < cap:
                with _get_stage_stream_lock(self, s):
                    self._stream_prompt_inputs[s] = (snap_args, snap_kw)
                    self._stream_active_prompt_keys[s] = cache_key
            return

        locks = [_get_stage_stream_lock(self, s) for s in range(cap)]
        for lk in locks:
            lk.acquire()
        try:
            self._pending_default_prompt = None
            self._stream_prompt_inputs = [
                (_snapshot_prompt_val(snap_args), _snapshot_prompt_val(snap_kw)) for _ in range(cap)
            ]
            self._stream_active_prompt_keys = [cache_key] * cap
        finally:
            for lk in reversed(locks):
                lk.release()

    @torch.no_grad()
    def refresh_prompts(self) -> None:
        """Re-applies recorded per-stream ``set_prompt`` inputs (and any pending default prompt) after weight updates."""
        cap = len(self._stream_prompt_meta)
        if cap == 0:
            return
        pend = self._pending_default_prompt
        can_apply_pending = pend is not None and (
            (isinstance(pend, torch.Tensor) and pend.is_floating_point())
            or not hasattr(self, "_embed_weight_cpu")
            or getattr(self, "_embed_weight_cpu", None) is not None
        )
        has_recorded = any(x is not None for x in self._stream_prompt_inputs[:cap])
        if not has_recorded and not can_apply_pending:
            return
        self.invalidate_prompt_cache()
        if can_apply_pending:
            self._pending_default_prompt = None
            if not has_recorded:
                self.set_prompt(pend)
                return
        if cap > 1 and not getattr(self, "_set_prompt_accepts_stream_id", True):
            raise TypeError(f"{type(self).__name__}.set_prompt must accept 'stream_id' when num_streams > 1")
        depth = getattr(_PROMPT_TLS, "depth", 0)
        with _defer_prompt_sync([(self, s) for s in range(cap)]):
            for s in range(cap):
                with _get_stage_stream_lock(self, s):
                    entry = self._stream_prompt_inputs[s] if s < len(self._stream_prompt_inputs) else None
                    if entry is not None:
                        _PROMPT_TLS.depth = depth + 1
                        try:
                            snap_args, snap_kw = entry
                            call_args = tuple(s if x is _SID_SENTINEL else x for x in snap_args)
                            call_kw = {k: (s if v is _SID_SENTINEL else v) for k, v in snap_kw.items()}
                            self.set_prompt(*call_args, **call_kw)
                        finally:
                            _PROMPT_TLS.depth = depth
                    elif can_apply_pending:
                        assert pend is not None
                        if getattr(self, "_set_prompt_accepts_stream_id", False):
                            self.set_prompt(pend, stream_id=s)
                        else:
                            self.set_prompt(pend)

    def get_stream_prompt_meta(self, stream_id: int = 0) -> Tuple[int, int]:
        cap = len(self._stream_prompt_meta)
        if cap == 0:
            return self.channel.frame_seq_len, stream_id
        if stream_id < 0 or stream_id >= cap:
            raise IndexError(f"stream_id {stream_id} out of range [0, {cap})")
        return self._stream_prompt_meta[stream_id]

    def stream_prompt_lock(self, stream_id: int = 0) -> ContextManager[None]:
        if not self._stream_prompt_meta:
            return nullcontext()
        return _get_stage_stream_lock(self, stream_id)

    def _copy_prompt_to_device(
        self,
        emb: torch.Tensor,
        valid_seq_len: int,
        row: Optional[int],
        *,
        state: Optional[torch.Tensor] = None,
        prev_row: Optional[int] = None,
    ) -> None:
        dev = self.lang_embeds.device  # type: ignore[union-attr]
        st_entry = _get_prompt_cuda_stream(dev)
        if st_entry is not None:
            upd_st, dev_lk = st_entry
            caller_st = torch.cuda.current_stream(emb.device) if emb.is_cuda else None
            state_st = torch.cuda.current_stream(state.device) if (state is not None and state.is_cuda) else None
            with dev_lk:
                if caller_st is not None:
                    upd_st.wait_stream(caller_st)
                    if caller_st != upd_st:
                        emb.record_stream(upd_st)
                if state is not None and state_st is not None:
                    if state_st != caller_st:
                        upd_st.wait_stream(state_st)
                    if state_st != upd_st:
                        state.record_stream(upd_st)
                with torch.cuda.device(dev), torch.cuda.stream(upd_st):
                    emb_dev = emb.to(device=dev, dtype=torch.bfloat16, non_blocking=True)
                    if row is None:
                        self.lang_embeds.copy_(emb_dev.unsqueeze(0).expand_as(self.lang_embeds))  # type: ignore[union-attr]
                        self.stream_seq_lens_gpu.fill_(int(valid_seq_len))  # type: ignore[union-attr]
                        if self.slot_states is not None and state is not None:
                            st_dev = state.to(device=dev, dtype=torch.bfloat16, non_blocking=True)
                            self.slot_states.copy_(st_dev.unsqueeze(0).expand_as(self.slot_states))
                    else:
                        self.lang_embeds[row].copy_(emb_dev, non_blocking=True)  # type: ignore[index]
                        self.stream_seq_lens_gpu[row] = int(valid_seq_len)  # type: ignore[index]
                        if self.slot_states is not None:
                            if state is not None:
                                st_dev = state.to(device=dev, dtype=torch.bfloat16, non_blocking=True)
                                self.slot_states[row].copy_(st_dev, non_blocking=True)
                            elif prev_row is not None and prev_row != row:
                                self.slot_states[row].copy_(self.slot_states[prev_row], non_blocking=True)
                if getattr(_PROMPT_TLS, "defer_sync_depth", 0) > 0:
                    _PROMPT_TLS.deferred_streams[dev] = (upd_st, dev_lk)
                    _PROMPT_TLS.deferred_written_rows.add((id(self), row))
                    if not emb.is_cuda:
                        _PROMPT_TLS.deferred_tensors.append(emb)
                    if state is not None and not state.is_cuda:
                        _PROMPT_TLS.deferred_tensors.append(state)
                else:
                    upd_st.synchronize()
        else:
            emb_dev = emb.to(device=dev, dtype=torch.bfloat16)
            if row is None:
                self.lang_embeds.copy_(emb_dev.unsqueeze(0).expand_as(self.lang_embeds))  # type: ignore[union-attr]
                self.stream_seq_lens_gpu.fill_(int(valid_seq_len))  # type: ignore[union-attr]
                if self.slot_states is not None and state is not None:
                    st_dev = state.to(device=dev, dtype=torch.bfloat16)
                    self.slot_states.copy_(st_dev.unsqueeze(0).expand_as(self.slot_states))
            else:
                self.lang_embeds[row].copy_(emb_dev)  # type: ignore[index]
                self.stream_seq_lens_gpu[row] = int(valid_seq_len)  # type: ignore[index]
                if self.slot_states is not None:
                    if state is not None:
                        st_dev = state.to(device=dev, dtype=torch.bfloat16)
                        self.slot_states[row].copy_(st_dev)
                    elif prev_row is not None and prev_row != row:
                        self.slot_states[row].copy_(self.slot_states[prev_row])

    def _write_prompt_slot(
        self,
        emb: torch.Tensor,
        valid_seq_len: int,
        stream_id: Optional[int],
        busy_rows: Tuple[int, int],
        *,
        state: Optional[torch.Tensor] = None,
    ) -> None:
        cap = len(self._stream_prompt_meta)
        if stream_id is not None:
            if stream_id < 0 or stream_id >= cap:
                raise IndexError(
                    f"stream_id {stream_id} out of range [0, {cap}); call ensure_stream_capacity() before compilation"
                )
            with _get_stage_stream_lock(self, stream_id):
                _, active_row = self._stream_prompt_meta[stream_id]
                base = PROMPT_SLOTS_PER_STREAM * stream_id
                forbidden = {active_row, int(busy_rows[0]), int(busy_rows[1])}
                target_row = -1
                for k in range(PROMPT_SLOTS_PER_STREAM):
                    cand = base + k
                    if cand not in forbidden:
                        target_row = cand
                        break
                if target_row < 0:
                    raise RuntimeError(
                        f"No free prompt slot available for stream {stream_id} (forbidden={sorted(forbidden)})"
                    )
                self._copy_prompt_to_device(emb, valid_seq_len, target_row, state=state, prev_row=active_row)
                self._stream_prompt_meta[stream_id] = (int(valid_seq_len), target_row)
            return

        locks = [_get_stage_stream_lock(self, s) for s in range(cap)]
        for lk in locks:
            lk.acquire()
        try:
            self._copy_prompt_to_device(emb, valid_seq_len, None, state=state)
            self._stream_prompt_meta = [
                (int(valid_seq_len), PROMPT_SLOTS_PER_STREAM * s) for s in range(cap)
            ]
        finally:
            for lk in reversed(locks):
                lk.release()

    def _resolve_prompt_slot_ids(
        self,
        B: int,
        device: torch.device,
        ctx: Optional[SlowCaptureContext] = None,
    ) -> torch.Tensor:
        if ctx is not None and bool(ctx._probe_mode):
            return torch.zeros((B,), dtype=torch.int64, device=device)
        cap = len(self._stream_prompt_meta)
        if cap > 0 and ctx is not None and ctx.prompt_slot_ids is not None:
            max_row = cap * PROMPT_SLOTS_PER_STREAM - 1
            return ctx.prompt_slot_ids.to(device=device, dtype=torch.int64).clamp(0, max_row)
        if cap <= 1:
            row0 = self._stream_prompt_meta[0][1] if cap == 1 else 0
            return torch.full((B,), int(row0), dtype=torch.int64, device=device)
        if B > cap:
            raise ValueError(
                f"Batch size {B} exceeds configured stream capacity {cap}; call ensure_stream_capacity({B})"
            )
        rows = [self._stream_prompt_meta[s][1] for s in range(B)]
        return torch.tensor(rows, dtype=torch.int64, device=device)

    def _copy_prompt_ring_from(self, src: "SlowBackbone", device: torch.device) -> None:
        if not src._stream_prompt_meta:
            return
        self.ensure_stream_capacity(len(src._stream_prompt_meta))
        self.lang_embeds.copy_(src.lang_embeds.to(device))  # type: ignore[union-attr]
        self.stream_seq_lens_gpu.copy_(src.stream_seq_lens_gpu.to(device))  # type: ignore[union-attr]
        if self.slot_states is not None and src.slot_states is not None:
            self.slot_states.copy_(src.slot_states.to(device))
        self._stream_prompt_meta = list(src._stream_prompt_meta)
        self._stream_prompt_inputs = [
            (_snapshot_prompt_val(inp[0]), _snapshot_prompt_val(inp[1]))
            if inp is not None
            else None
            for inp in src._stream_prompt_inputs
        ]
        self._stream_active_prompt_keys = list(src._stream_active_prompt_keys)
        self._pending_default_prompt = _snapshot_prompt_val(src._pending_default_prompt)

    def forward(self, obs: torch.Tensor, ctx: SlowCaptureContext) -> object:
        raise NotImplementedError

    def set_prompt(self, prompt: Union[str, Sequence[int], torch.Tensor], **kwargs: Any) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support dynamic task prompts")

    def set_state(self, state: torch.Tensor) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support slow-prefix robot state updates")

    def bind_weights(self, binder: "WeightBinder") -> None:
        """Registers checkpoint key bindings onto ``binder``; defaults to module parameter paths."""
        binder._bind_module_tree("", self)

    def split_pipeline(self, stage_devices: Sequence[int]) -> List[nn.Module]:
        if len(stage_devices) == 1:
            return [self.to(device=f"cuda:{int(stage_devices[0])}", dtype=torch.bfloat16)]
        raise NotImplementedError(
            f"{type(self).__name__} does not implement split_pipeline() for "
            f"{len(stage_devices)}-stage pipeline parallelism"
        )


class FastHead(nn.Module):
    """System-1 action head base class.

    Subclasses define ``action_dim``, ``chunk_size``, and ``obs_shape``, and return action chunks of shape
    ``(B, chunk_size, action_dim)`` from ``forward(fast_obs, state, frozen_prefix)``.
    """

    action_dim: int
    chunk_size: int
    obs_shape: Tuple[int, ...]
    fast_obs_is_noise: bool = False
    rtc_conditioning_supported: bool = True
    default_horizon_ms: float = 100.0
    default_step_dt_ms: Optional[float] = None
    max_q_len: int = 64
    max_q_heads: int = 32

    def resolve_step_dt_ms(self) -> float:
        if self.default_step_dt_ms is not None:
            return float(self.default_step_dt_ms)
        return float(self.default_horizon_ms) / float(max(1, self.chunk_size))

    def validate_channel(self, channel: TemporalChannel) -> None:
        """Raises ValueError if ``channel`` published by a SlowBackbone is incompatible."""
        return None

    def calibrate_fp8(self, channel: TemporalChannel, device: torch.device) -> None:
        """Optional hook invoked before CUDA Graph capture when fast_precision='fp8'."""
        return None

    def bind_weights(self, binder: "WeightBinder") -> None:
        """Registers checkpoint key bindings onto ``binder``; defaults to module parameter paths."""
        binder._bind_module_tree("", self)

    def forward(
        self,
        fast_obs: torch.Tensor,
        state: SemanticStateView,
        frozen_prefix: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError


class FlowFastHead(FastHead):
    """System-1 flow-matching action head base class.

    Subclasses configure ``num_flow_steps`` (plus ``flow_noise_at_one`` / ``flow_step_dtype`` when different from
    defaults) and implement ``prepare_flow_velocity(fast_obs, state)`` returning ``step_fn(x_t, step_idx) -> v_t``
    for ``x_t`` of dtype ``self.flow_step_dtype``. Deterministic Euler ODE integration and Real-Time Chunking (RTC)
    prefix splicing are provided by ``forward()``.
    """

    num_flow_steps: int = 10
    flow_noise_at_one: bool = True
    flow_step_dtype: torch.dtype = torch.float32

    def default_flow_noise(self, batch_size: int, device: torch.device) -> torch.Tensor:
        base = getattr(self, "base_noise", None)
        if isinstance(base, torch.Tensor):
            src = base if base.device == device else base.to(device=device)
            return src.expand(batch_size, -1, -1)
        raise NotImplementedError(
            f"{type(self).__name__} sets fast_obs_is_noise=False without registering a "
            "'base_noise' buffer or overriding default_flow_noise()"
        )

    def prepare_flow_velocity(
        self,
        fast_obs: torch.Tensor,
        state: SemanticStateView,
    ) -> Callable[[torch.Tensor, int], torch.Tensor]:
        raise NotImplementedError(f"{type(self).__name__} must implement prepare_flow_velocity()")

    def integrate_flow(
        self,
        step_fn: Callable[[torch.Tensor, int], torch.Tensor],
        noise: torch.Tensor,
        state: Optional[SemanticStateView] = None,
        *,
        frozen_prefix: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        num_steps = int(self.num_flow_steps)
        if num_steps < 1:
            raise ValueError(f"num_flow_steps must be >= 1, got {num_steps}")
        step_dt = self.flow_step_dtype
        x_t = noise.to(step_dt).clone()
        dt = (-1.0 if self.flow_noise_at_one else 1.0) / float(num_steps)
        p_len = frozen_prefix.size(1) if frozen_prefix is not None else 0
        pref_f32 = frozen_prefix.float() if (frozen_prefix is not None and p_len > 0) else None
        act_d = int(self.action_dim)

        for step in range(num_steps):
            with nvtx_range(f"duort.fast.step_{step}"):
                v_t = step_fn(x_t, step).to(step_dt)
            x_t = x_t + dt * v_t
            if pref_f32 is not None:
                if self.flow_noise_at_one:
                    t_next = max(0.0, 1.0 - float(step + 1) / float(num_steps))
                    inpaint = ((1.0 - t_next) * pref_f32 + t_next * noise[:, :p_len, :act_d].float()).to(step_dt)
                else:
                    t_next = min(1.0, float(step + 1) / float(num_steps))
                    inpaint = (t_next * pref_f32 + (1.0 - t_next) * noise[:, :p_len, :act_d].float()).to(step_dt)
                if state is not None:
                    inpaint = state.splice_prefix(x_t[:, :p_len, :act_d], inpaint)
                head_chunk = (
                    torch.cat([inpaint, x_t[:, :p_len, act_d:]], dim=-1)
                    if x_t.size(-1) > act_d
                    else inpaint
                )
                x_t = torch.cat([head_chunk, x_t[:, p_len:, :]], dim=1) if x_t.size(1) > p_len else head_chunk

        return x_t[:, : self.chunk_size, :act_d].to(torch.bfloat16)

    def forward(
        self,
        fast_obs: torch.Tensor,
        state: SemanticStateView,
        frozen_prefix: torch.Tensor,
    ) -> torch.Tensor:
        if fast_obs.ndim < 1:
            raise ValueError(f"{type(self).__name__} expects batched fast_obs, got {tuple(fast_obs.shape)}")
        exp_shape = (fast_obs.size(0), *self.obs_shape)
        if fast_obs.shape != exp_shape:
            raise ValueError(
                f"{type(self).__name__} expects fast_obs of shape {exp_shape}, got {tuple(fast_obs.shape)}"
            )
        with nvtx_range("duort.fast.prepare_velocity"):
            step_fn = self.prepare_flow_velocity(fast_obs, state)
        noise = fast_obs if self.fast_obs_is_noise else self.default_flow_noise(fast_obs.size(0), fast_obs.device)
        return self.integrate_flow(step_fn, noise, state, frozen_prefix=frozen_prefix)


@dataclass
class ProcessedObservation:
    """Normalized model inputs and opaque postprocessing context extracted from a raw observation."""

    slow_obs: Optional[torch.Tensor] = None
    norm_state: Optional[torch.Tensor] = None
    fast_obs: Optional[torch.Tensor] = None
    prompt: Optional[str] = None
    context: Dict[str, Any] = field(default_factory=dict)


class PolicyProcessor:
    """Model-specific observation preprocessor, state/action normalizer, and checkpoint validator."""

    discrete_state_input: bool = False
    slow_state_input: bool = False
    out_action_dim: Optional[int] = None
    default_action_horizon: Optional[int] = None
    max_action_horizon: Optional[int] = None
    embodiment_tag: Optional[str] = None
    expected_num_cameras: Optional[int] = None
    camera_keys: Tuple[str, ...] = ()
    action_gripper_range: Optional[Tuple[float, float]] = None
    supports_stepwise_postprocess: bool = True

    @classmethod
    def validate_checkpoint_dir(cls, config: Dict[str, Any], ckpt_dir: Path) -> bool:
        """Returns True if all auxiliary processor/statistics files required by ``config`` are present."""
        return True

    @classmethod
    def from_checkpoint(
        cls,
        config: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
    ) -> "PolicyProcessor":
        if discrete_state_override is not None or embodiment_tag is not None:
            raise TypeError(
                f"{cls.__name__}.from_checkpoint() does not accept discrete_state_override or embodiment_tag"
            )
        return cls()

    def model_init_kwargs(self) -> Dict[str, Any]:
        """Returns resolved model kwargs (such as ``embodiment_tag``) to forward into ``Engine`` / ``ModelRegistry``."""
        return {}

    def prompt_capacity_for(self, instruction: str) -> int:
        """Returns static padded prompt token capacity required to encode ``instruction`` without truncation."""
        raise NotImplementedError(f"{type(self).__name__} does not implement prompt_capacity_for()")

    def preprocess_observation(
        self,
        obs: Dict[str, Any],
        *,
        slow_obs_shape: Tuple[int, ...],
        fast_obs_shape: Tuple[int, ...] = (),
        fast_obs_is_noise: bool = True,
    ) -> ProcessedObservation:
        raise NotImplementedError(f"{type(self).__name__} does not implement preprocess_observation()")

    def postprocess_actions(
        self,
        chunk: torch.Tensor,
        *,
        horizon: Optional[int] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        out = chunk.detach().cpu().float()
        eff_h = horizon if horizon is not None else self.default_action_horizon
        if eff_h is not None:
            out = out[:eff_h]
        if self.out_action_dim is not None:
            out = out[:, : self.out_action_dim]
        return out


@dataclass
class DualSystemDeployment:
    """Device-placed Slow stages and Fast shards ready for Engine compilation."""

    channel: TemporalChannel
    slow_replicas: List[List[nn.Module]]
    fast_shards: List[FastHead]
    action_dim: int
    chunk_size: int
    slow_obs_shape: Tuple[int, ...]
    fast_obs_shape: Tuple[int, ...]
    fast_obs_is_noise: bool = False
    rtc_conditioning_supported: bool = True
    step_dt_ms: float = 2.0
    max_q_len: int = 64
    max_q_heads: int = 32
    ignore_weight_keys: Tuple[str, ...] = ()
    ignore_weight_prefixes: Tuple[str, ...] = ()
    _weight_map: Optional["DeploymentWeightMap"] = field(default=None, init=False, repr=False)
    _calibration_obs: Optional[torch.Tensor] = field(default=None, init=False, repr=False)

    def weight_map(self) -> "DeploymentWeightMap":
        if self._weight_map is None:
            from .hub import DeploymentWeightMap, WeightBinder

            wmap = DeploymentWeightMap(
                ignore_keys=self.ignore_weight_keys,
                ignore_prefixes=self.ignore_weight_prefixes,
            )
            for stages in self.slow_replicas:
                for idx, stg in enumerate(stages):
                    binder = WeightBinder(wmap, tag="slow")
                    if hasattr(stg, "bind_weights"):
                        stg.bind_weights(binder)  # type: ignore[operator]
                    else:
                        binder._bind_module_tree("", stg)
                    if idx == 0 and isinstance(stg, SlowBackbone):
                        watch = binder.prompt_watch_slots()
                        if watch:
                            wmap._add_post_load(watch, stg.refresh_prompts)
            for head in self.fast_shards:
                head.bind_weights(WeightBinder(wmap, tag="fast"))
            self._weight_map = wmap
        return self._weight_map

    def load_weights(
        self,
        weights: Union[Mapping[str, torch.Tensor], Iterable[Tuple[str, torch.Tensor]]],
        *,
        key_map: Optional[Callable[[str], str]] = None,
        strict: bool = True,
        allow_partial: bool = False,
        source_label: str = "in-memory state_dict",
    ) -> "WeightLoadResult":
        """Streams ``(key, tensor)`` pairs in-place into bound Slow stages and Fast shards."""
        with nvtx_range("duort.deployment.load_weights"):
            return self.weight_map().load(
                weights,
                key_map=key_map,
                strict_unexpected=strict,
                require_complete=not allow_partial,
                source_label=source_label,
            )

    def calibrate_fp8(self, slow_obs: Optional[torch.Tensor] = None) -> None:
        """Recalibrates static FP8 activation scales in-place across Fast shards when FP8 modules are present."""
        if slow_obs is not None:
            self._calibration_obs = slow_obs.detach().cpu()
        eff_slow_obs = slow_obs if slow_obs is not None else self._calibration_obs
        if not self.fast_shards or not self.slow_replicas or not self.slow_replicas[0]:
            return
        has_fp8 = any(
            getattr(m, "use_fp8", False)
            for head in self.fast_shards
            for m in head.modules()
        )
        if not has_fp8:
            return
        import torch._dynamo

        from .layers import capture_slow_calibration_sample

        @torch._dynamo.disable
        def _run_eager_calibration() -> None:
            stg0_ref = self.slow_replicas[0][0]
            cal_seq_len = (
                stg0_ref.get_stream_prompt_meta(0)[0]
                if isinstance(stg0_ref, SlowBackbone)
                else self.channel.max_seq_len
            )
            sample_kv, sample_hidden = capture_slow_calibration_sample(
                self.slow_replicas[0],
                self.channel,
                self.slow_obs_shape,
                calibration_obs=eff_slow_obs,
            )
            for head in self.fast_shards:
                t = next(head.parameters(), None)
                if t is None:
                    t = next(head.buffers(), None)
                dev = t.device if t is not None else torch.device("cuda:0")
                _calibrate_fast_shard_fp8(
                    head,
                    self.channel,
                    dev,
                    sample_kv=sample_kv,
                    sample_hidden=sample_hidden,
                    sample_seq_len=cal_seq_len,
                )

        with nvtx_range("duort.deployment.calibrate_fp8"):
            saved_forwards: List[Tuple[nn.Module, Any]] = []
            for head in self.fast_shards:
                if getattr(head, "_duort_compiled", False):
                    for m in head.modules():
                        if "forward" in m.__dict__:
                            saved_forwards.append((m, m.__dict__.pop("forward")))
            try:
                _run_eager_calibration()
            finally:
                for m, fn in saved_forwards:
                    m.__dict__["forward"] = fn


BuilderFn = Callable[..., DualSystemDeployment]
ConfigMatchFn = Callable[[Dict[str, Any], Optional[Path]], bool]
CheckpointDetectFn = Callable[[Path], bool]
CheckpointConvertFn = Callable[[Path, Path], Path]


def _import_symbol(target: str) -> Any:
    if ":" not in target:
        raise ValueError(f"Expected 'module.path:AttrName' symbol path, got {target!r}")
    mod_name, attr_name = target.split(":", 1)
    return getattr(importlib.import_module(mod_name), attr_name)


@dataclass
class _ModelEntry:
    primary_name: str
    names: Tuple[str, ...]
    builder: Union[BuilderFn, str]
    processor: Union[Type[PolicyProcessor], str, None] = None
    match: Optional[ConfigMatchFn] = None

    def get_builder(self) -> BuilderFn:
        if isinstance(self.builder, str):
            self.builder = _import_symbol(self.builder)
        return self.builder

    def get_processor(self) -> Optional[Type[PolicyProcessor]]:
        if isinstance(self.processor, str):
            self.processor = _import_symbol(self.processor)
        return self.processor


@dataclass
class _ConverterEntry:
    key: Any
    detect_fn: Union[CheckpointDetectFn, str]
    convert_fn: Union[CheckpointConvertFn, str]
    root_dir_hints: Tuple[str, ...] = ()

    def detect(self, path: Path) -> bool:
        if isinstance(self.detect_fn, str):
            self.detect_fn = _import_symbol(self.detect_fn)
        return bool(self.detect_fn(path))

    def convert(self, path: Path, cache_root: Path) -> Path:
        if isinstance(self.convert_fn, str):
            self.convert_fn = _import_symbol(self.convert_fn)
        return self.convert_fn(path, cache_root)


def _calibrate_fast_shard_fp8(
    head: FastHead,
    channel: TemporalChannel,
    device: torch.device,
    *,
    sample_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    sample_hidden: Optional[torch.Tensor] = None,
    sample_seq_len: Optional[int] = None,
) -> None:
    from .layers import deterministic_calibration_rng

    params = inspect.signature(head.calibrate_fp8).parameters
    kw: Dict[str, Any] = {}
    if "sample_kv" in params:
        kw["sample_kv"] = sample_kv
    if "sample_hidden" in params:
        kw["sample_hidden"] = sample_hidden
    if "sample_seq_len" in params:
        kw["sample_seq_len"] = sample_seq_len
    with (torch.cuda.device(device) if device.type == "cuda" else nullcontext()), deterministic_calibration_rng(
        (device,)
    ):
        head.calibrate_fp8(channel, device, **kw)  # type: ignore[call-arg]


def _finalize_deployment(
    dep: DualSystemDeployment,
    *,
    checkpoint_dir: Optional[Path] = None,
    weights: Optional[Mapping[str, torch.Tensor]] = None,
    strict_weights: bool = True,
    fast_precision: str = "bf16",
    prompt: Optional[Union[str, Sequence[int], torch.Tensor]] = None,
    calibration_obs: Optional[torch.Tensor] = None,
) -> DualSystemDeployment:
    from .hub import SafetensorLoader

    weights_loaded = False
    if weights is not None:
        if weights or strict_weights:
            dep.load_weights(
                weights,
                strict=strict_weights,
                allow_partial=not strict_weights,
            )
            weights_loaded = True
    elif checkpoint_dir is not None:
        dep.load_weights(
            SafetensorLoader(checkpoint_dir),
            strict=True,
            allow_partial=False,
            source_label=str(checkpoint_dir),
        )
        weights_loaded = True

    defer_missing_vocab = weights is not None and not strict_weights
    for stages in dep.slow_replicas:
        if not stages or not isinstance(stages[0], SlowBackbone):
            continue
        stg0 = stages[0]
        init_prompt: Optional[Union[str, Sequence[int], torch.Tensor]] = prompt
        if init_prompt is None and checkpoint_dir is not None and hasattr(stg0, "_embed_weight_cpu"):
            init_prompt = "manipulate the object"
        if init_prompt is None:
            continue
        can_embed = (
            (isinstance(init_prompt, torch.Tensor) and init_prompt.is_floating_point())
            or not hasattr(stg0, "_embed_weight_cpu")
            or getattr(stg0, "_embed_weight_cpu", None) is not None
        )
        if can_embed or not defer_missing_vocab:
            stg0.set_prompt(init_prompt)
        else:
            stg0._pending_default_prompt = init_prompt

    if calibration_obs is not None:
        dep._calibration_obs = calibration_obs.detach().cpu()

    if fast_precision == "fp8" and (weights_loaded or weights is None):
        dep.calibrate_fp8(slow_obs=calibration_obs)

    return dep


def build_dual_system(
    *,
    num_slow_layers: int,
    make_slow_stage: Callable[[int, int, bool, bool, torch.device], SlowBackbone],
    make_fast_head: Callable[[torch.device, bool], FastHead],
    checkpoint_dir: Optional[Union[str, Path]] = None,
    weights: Optional[Mapping[str, torch.Tensor]] = None,
    strict_weights: bool = True,
    slow_devices: Sequence[Sequence[int]] = ((0,),),
    fast_devices: Sequence[int] = (0,),
    fast_precision: str = "bf16",
    prompt: Optional[Union[str, Sequence[int], torch.Tensor]] = None,
    calibration_obs: Optional[torch.Tensor] = None,
    model_name: str = "model",
    ignore_weight_keys: Sequence[str] = (),
    ignore_weight_prefixes: Sequence[str] = (),
) -> DualSystemDeployment:
    """Instantiates Slow pipeline replicas and Fast shards, streams weights, sets prompt, and calibrates FP8."""
    validate_fast_precision(fast_precision)
    if not slow_devices or not slow_devices[0]:
        raise ValueError("slow_devices must be a non-empty 2D sequence of GPU device IDs")
    if not fast_devices:
        raise ValueError("fast_devices must be a non-empty sequence of GPU device IDs")
    P = len(slow_devices[0])
    if any(len(pipe) != P for pipe in slow_devices):
        raise ValueError(f"All slow replicas must have identical pipeline depth P={P}")
    L = int(num_slow_layers)
    if P > L:
        raise ValueError(f"Cannot split {L} {model_name} layers across {P} pipeline stages")

    ckpt_path = Path(checkpoint_dir) if checkpoint_dir is not None else None
    has_full_weights = (ckpt_path is not None and weights is None) or (
        weights is not None and strict_weights
    )
    init_random_fast = not has_full_weights

    slow_replicas: List[List[nn.Module]] = []
    for pipe_devs in slow_devices:
        stages: List[nn.Module] = []
        for p, dev_id in enumerate(pipe_devs):
            lo = (p * L) // P
            hi = ((p + 1) * L) // P
            stg = make_slow_stage(
                lo, hi, p == 0, p == P - 1, torch.device(f"cuda:{int(dev_id)}")
            )
            if ckpt_path is not None:
                stg._checkpoint_dir = ckpt_path
            stg.eval()
            stages.append(stg)
        slow_replicas.append(stages)

    slow0 = slow_replicas[0][0]
    assert isinstance(slow0, SlowBackbone)
    ch = slow0.channel

    fast_shards: List[FastHead] = []
    for dev_id in fast_devices:
        f_dev = torch.device(f"cuda:{int(dev_id)}")
        head = make_fast_head(f_dev, init_random_fast)
        head.validate_channel(ch)
        head.eval()
        fast_shards.append(head)

    fast0 = fast_shards[0]
    dep = DualSystemDeployment(
        channel=ch,
        slow_replicas=slow_replicas,
        fast_shards=fast_shards,
        action_dim=int(fast0.action_dim),
        chunk_size=int(fast0.chunk_size),
        slow_obs_shape=tuple(slow0.obs_shape),
        fast_obs_shape=tuple(fast0.obs_shape),
        fast_obs_is_noise=bool(fast0.fast_obs_is_noise),
        rtc_conditioning_supported=bool(fast0.rtc_conditioning_supported),
        step_dt_ms=fast0.resolve_step_dt_ms(),
        max_q_len=max(int(fast0.chunk_size), int(fast0.max_q_len)),
        max_q_heads=int(fast0.max_q_heads),
        ignore_weight_keys=tuple(ignore_weight_keys),
        ignore_weight_prefixes=tuple(ignore_weight_prefixes),
    )
    return _finalize_deployment(
        dep,
        checkpoint_dir=ckpt_path,
        weights=weights,
        strict_weights=strict_weights,
        fast_precision=fast_precision,
        prompt=prompt,
        calibration_obs=calibration_obs,
    )


def deploy_modules(
    slow: SlowBackbone,
    fast: FastHead,
    *,
    slow_devices: Sequence[Sequence[int]],
    fast_devices: Sequence[int],
    prompt: Optional[Union[str, Sequence[int], torch.Tensor]] = None,
) -> DualSystemDeployment:
    """Validates and places an arbitrary (SlowBackbone, FastHead) pair across target GPUs."""
    if not isinstance(slow, SlowBackbone):
        raise TypeError(f"slow must be a SlowBackbone instance, got {type(slow).__name__}")
    if not isinstance(fast, FastHead):
        raise TypeError(f"fast must be a FastHead instance, got {type(fast).__name__}")

    ch = slow.channel
    fast.validate_channel(ch)

    if prompt is not None:
        slow.set_prompt(prompt)

    slow.eval()
    fast.eval()

    slow_replicas: List[List[nn.Module]] = []
    for r, pipe_devs in enumerate(slow_devices):
        src_slow = slow if r == 0 else copy.deepcopy(slow)
        stages = src_slow.split_pipeline(pipe_devs)
        for stg in stages:
            stg.eval()
        slow_replicas.append(stages)

    fast_shards: List[FastHead] = []
    for f, dev_id in enumerate(fast_devices):
        f_dev = torch.device(f"cuda:{int(dev_id)}")
        shard = fast if f == 0 else copy.deepcopy(fast)
        shard = shard.to(device=f_dev)
        with torch.no_grad():
            for p in shard.parameters():
                if p.is_floating_point() and p.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
                    p.data = p.data.to(dtype=torch.bfloat16)
        shard.eval()
        from .layers import deterministic_calibration_rng

        with torch.cuda.device(f_dev), deterministic_calibration_rng((f_dev,)):
            shard.calibrate_fp8(ch, f_dev)
        fast_shards.append(shard)

    return DualSystemDeployment(
        channel=ch,
        slow_replicas=slow_replicas,
        fast_shards=fast_shards,
        action_dim=int(fast.action_dim),
        chunk_size=int(fast.chunk_size),
        slow_obs_shape=tuple(slow.obs_shape),
        fast_obs_shape=tuple(fast.obs_shape),
        fast_obs_is_noise=bool(fast.fast_obs_is_noise),
        rtc_conditioning_supported=bool(fast.rtc_conditioning_supported),
        step_dt_ms=fast.resolve_step_dt_ms(),
        max_q_len=max(int(fast.chunk_size), int(fast.max_q_len)),
        max_q_heads=int(fast.max_q_heads),
    )


class ModelRegistry:
    """Architecture registry mapping checkpoint metadata to DuoRT builders and processors."""

    _entries: List[_ModelEntry] = []
    _by_name: Dict[str, _ModelEntry] = {}
    _converters: List[_ConverterEntry] = []
    _plugins_discovered: bool = False

    @classmethod
    def _ensure_plugins_discovered(cls) -> None:
        if cls._plugins_discovered:
            return
        cls._plugins_discovered = True
        models_dir = str(Path(__file__).resolve().parent)
        for info in sorted(pkgutil.iter_modules([models_dir]), key=lambda m: m.name):
            if info.ispkg and not info.name.startswith("_"):
                importlib.import_module(f"{__package__}.{info.name}")

    @classmethod
    def _store_entry(cls, entry: _ModelEntry) -> None:
        lowered = {n.lower() for n in entry.names}
        kept: List[_ModelEntry] = []
        for existing in cls._entries:
            rem = tuple(n for n in existing.names if n.lower() not in lowered)
            if rem:
                existing.names = rem
                existing.primary_name = rem[0]
                kept.append(existing)
        kept.append(entry)
        cls._entries = kept
        for k in [k for k in list(cls._by_name) if k.lower() in lowered]:
            del cls._by_name[k]
        for name in entry.names:
            cls._by_name[name] = entry
            cls._by_name[name.lower()] = entry

    @classmethod
    def register_plugin(
        cls,
        *names: str,
        builder: Union[BuilderFn, str],
        processor: Union[Type[PolicyProcessor], str, None] = None,
        match: Optional[ConfigMatchFn] = None,
    ) -> None:
        """Registers a lazy or eager model plugin under ``names`` (and optional ``match(config, ckpt_dir)``)."""
        if not names:
            raise ValueError("ModelRegistry.register_plugin requires at least one architecture name")
        cls._ensure_plugins_discovered()
        cls._store_entry(
            _ModelEntry(
                primary_name=names[0],
                names=tuple(names),
                builder=builder,
                processor=processor,
                match=match,
            )
        )

    @classmethod
    def register(
        cls,
        *names: str,
        processor: Optional[Type[PolicyProcessor]] = None,
        match: Optional[ConfigMatchFn] = None,
    ) -> Callable[[BuilderFn], BuilderFn]:
        """Decorator registering a model builder (and optional ``PolicyProcessor`` / ``match`` hook)."""
        if not names:
            raise ValueError("ModelRegistry.register requires at least one architecture name")

        def decorator(fn: BuilderFn) -> BuilderFn:
            cls.register_plugin(*names, builder=fn, processor=processor, match=match)
            return fn

        return decorator

    @classmethod
    def register_checkpoint_converter(
        cls,
        detect_fn: Union[CheckpointDetectFn, str],
        convert_fn: Union[CheckpointConvertFn, str],
        *,
        root_dir_hints: Sequence[str] = (),
    ) -> None:
        """Registers an external checkpoint format detector and safetensors converter (e.g. JAX/Orbax)."""
        cls._ensure_plugins_discovered()
        if all(existing.key != detect_fn for existing in cls._converters):
            cls._converters.append(
                _ConverterEntry(
                    key=detect_fn,
                    detect_fn=detect_fn,
                    convert_fn=convert_fn,
                    root_dir_hints=tuple(str(d) for d in root_dir_hints),
                )
            )

    @classmethod
    def converter_root_dirs(cls) -> Set[str]:
        cls._ensure_plugins_discovered()
        out: Set[str] = set()
        for entry in cls._converters:
            out.update(entry.root_dir_hints)
        return out

    @classmethod
    def is_convertible_checkpoint_dir(cls, path: Path) -> bool:
        cls._ensure_plugins_discovered()
        return any(entry.detect(path) for entry in cls._converters)

    @classmethod
    def convert_checkpoint_dir(cls, path: Path, cache_root: Path) -> Optional[Path]:
        cls._ensure_plugins_discovered()
        for entry in cls._converters:
            if entry.detect(path):
                return entry.convert(path, cache_root)
        return None

    @classmethod
    def list_models(cls) -> List[str]:
        cls._ensure_plugins_discovered()
        return sorted({entry.primary_name for entry in cls._entries})

    @classmethod
    def _candidate_keys(cls, config: Dict[str, Any]) -> List[str]:
        candidates: List[str] = []
        for key in ("type", "model_type"):
            val = config.get(key)
            if isinstance(val, str) and val:
                candidates.append(val)
        archs = config.get("architectures")
        if isinstance(archs, list):
            for a in archs:
                if isinstance(a, str) and a:
                    candidates.append(a)
        return candidates

    @classmethod
    def _resolve_entry(
        cls,
        config: Dict[str, Any],
        ckpt_dir: Optional[Path] = None,
    ) -> Optional[_ModelEntry]:
        cls._ensure_plugins_discovered()
        for cand in cls._candidate_keys(config):
            entry = cls._by_name.get(cand) or cls._by_name.get(cand.lower())
            if entry is not None:
                return entry

        matched = [
            entry
            for entry in cls._entries
            if entry.match is not None and entry.match(config, ckpt_dir)
        ]
        if len(matched) > 1:
            names = [e.primary_name for e in matched]
            raise ValueError(f"Ambiguous checkpoint matched multiple model plugins: {names}")
        return matched[0] if matched else None

    @classmethod
    def resolve(cls, config: Dict[str, Any], ckpt_dir: Optional[Path] = None) -> BuilderFn:
        entry = cls._resolve_entry(config, ckpt_dir)
        if entry is not None:
            return entry.get_builder()

        candidates = cls._candidate_keys(config)
        raise ValueError(
            f"Unsupported dual-system architecture in config.json (candidates={candidates}). "
            f"Registered architectures: {cls.list_models()}"
        )

    @classmethod
    def resolve_processor_cls(
        cls,
        config: Dict[str, Any],
        ckpt_dir: Optional[Path] = None,
    ) -> Optional[Type[PolicyProcessor]]:
        entry = cls._resolve_entry(config, ckpt_dir)
        return entry.get_processor() if entry is not None else None

    @classmethod
    def validate_checkpoint_dir(cls, config: Dict[str, Any], ckpt_dir: Path) -> bool:
        proc_cls = cls.resolve_processor_cls(config, ckpt_dir)
        if proc_cls is None:
            return True
        return bool(proc_cls.validate_checkpoint_dir(config, ckpt_dir))

    @classmethod
    def build_processor(
        cls,
        model_id_or_path: Union[str, Path],
        *,
        config: Optional[Dict[str, Any]] = None,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
    ) -> PolicyProcessor:
        cls._ensure_plugins_discovered()
        from .hub import resolve_checkpoint
        from .processing import IdentityPolicyProcessor

        cand_dir = Path(model_id_or_path).expanduser()
        if config is not None and cand_dir.is_dir():
            cfg, ckpt_dir = config, cand_dir
        else:
            cfg, ckpt_dir = resolve_checkpoint(model_id_or_path)
        proc_cls = cls.resolve_processor_cls(cfg, ckpt_dir)
        if proc_cls is None:
            cls.resolve(cfg, ckpt_dir)
            return IdentityPolicyProcessor.from_checkpoint(
                cfg,
                ckpt_dir,
                discrete_state_override=discrete_state_override,
                embodiment_tag=embodiment_tag,
            )
        return proc_cls.from_checkpoint(
            cfg,
            ckpt_dir,
            discrete_state_override=discrete_state_override,
            embodiment_tag=embodiment_tag,
        )

    @classmethod
    def build_for_engine(
        cls,
        model_id_or_path: Union[str, Path],
        *,
        slow_devices: Sequence[Sequence[int]],
        fast_devices: Sequence[int],
        fast_precision: str = "bf16",
        prompt: Optional[Union[str, Sequence[int], torch.Tensor]] = None,
        calibration_obs: Optional[torch.Tensor] = None,
        **model_kwargs: Any,
    ) -> DualSystemDeployment:
        validate_fast_precision(fast_precision)
        cls._ensure_plugins_discovered()
        from .hub import resolve_checkpoint

        config, ckpt_dir = resolve_checkpoint(model_id_or_path)
        builder = cls.resolve(config, ckpt_dir)
        params = inspect.signature(builder).parameters
        accepts_cal = "calibration_obs" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        call_kw = dict(model_kwargs)
        if calibration_obs is not None:
            if not accepts_cal:
                raise TypeError(f"Registered builder {builder!r} does not accept 'calibration_obs'")
            call_kw["calibration_obs"] = calibration_obs
        return builder(
            config,
            ckpt_dir,
            slow_devices=slow_devices,
            fast_devices=fast_devices,
            fast_precision=fast_precision,
            prompt=prompt,
            **call_kw,
        )

    @classmethod
    def build_from_state_dict(
        cls,
        model_type: str,
        config: Mapping[str, Any],
        state_dict: Mapping[str, torch.Tensor],
        *,
        slow_devices: Sequence[Sequence[int]],
        fast_devices: Sequence[int],
        fast_precision: str = "bf16",
        prompt: Optional[Union[str, Sequence[int], torch.Tensor]] = None,
        calibration_obs: Optional[torch.Tensor] = None,
        strict: bool = True,
        **model_kwargs: Any,
    ) -> DualSystemDeployment:
        validate_fast_precision(fast_precision)
        cls._ensure_plugins_discovered()
        builder = cls.resolve({"model_type": model_type}, None)
        resolved_cfg = {**dict(config), "model_type": model_type}
        if "type" in resolved_cfg:
            resolved_cfg["type"] = model_type
        params = inspect.signature(builder).parameters
        accepts_cal = "calibration_obs" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        if "weights" in params:
            call_kw = dict(model_kwargs)
            if calibration_obs is not None:
                if not accepts_cal:
                    raise TypeError(f"Registered builder for {model_type!r} does not accept 'calibration_obs'")
                call_kw["calibration_obs"] = calibration_obs
            return builder(
                dict(resolved_cfg),
                None,
                slow_devices=slow_devices,
                fast_devices=fast_devices,
                fast_precision=fast_precision,
                prompt=prompt,
                weights=state_dict,
                strict_weights=strict,
                **call_kw,
            )
        dep = builder(
            dict(resolved_cfg),
            None,
            slow_devices=slow_devices,
            fast_devices=fast_devices,
            fast_precision=fast_precision,
            prompt=None,
            **model_kwargs,
        )
        return _finalize_deployment(
            dep,
            weights=state_dict,
            strict_weights=strict,
            fast_precision=fast_precision,
            prompt=prompt,
            calibration_obs=calibration_obs,
        )
