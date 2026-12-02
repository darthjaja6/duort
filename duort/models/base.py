from __future__ import annotations

from contextlib import nullcontext
import copy
from dataclasses import dataclass, field
import importlib
from pathlib import Path
import pkgutil
import threading
from typing import Any, Callable, ContextManager, Dict, List, Optional, Sequence, Set, Tuple, Type, Union
import weakref

import torch
import torch.nn as nn

from ..channel import SemanticStateView, SlowCaptureContext, TemporalChannel

VALID_FAST_PRECISIONS: Tuple[str, ...] = ("bf16", "fp8")
PROMPT_SLOTS_PER_STREAM: int = 4
_PROMPT_LOCK_GUARD = threading.Lock()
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


class SlowBackbone(nn.Module):
    """System-2 backbone base class.

    Subclasses define ``channel`` and ``obs_shape`` and publish KV or hidden states in ``forward(obs, ctx)``
    via ``ctx.write_layer_kv(...)`` or ``ctx.write_hidden_state(...)``.
    """

    channel: TemporalChannel
    obs_shape: Tuple[int, ...]

    def __init__(self) -> None:
        super().__init__()
        self._stream_prompt_meta: List[Tuple[int, int]] = []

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
        for s in range(cur_cap, num_streams):
            self._stream_prompt_meta.append((s0_seq_len, PROMPT_SLOTS_PER_STREAM * s))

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
                if state_st is not None and state_st != caller_st:
                    upd_st.wait_stream(state_st)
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

    def forward(self, obs: torch.Tensor, ctx: SlowCaptureContext) -> object:
        raise NotImplementedError

    def set_prompt(self, prompt: Union[str, Sequence[int], torch.Tensor], **kwargs: Any) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support dynamic task prompts")

    def set_state(self, state: torch.Tensor) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support slow-prefix robot state updates")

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

    def forward(
        self,
        fast_obs: torch.Tensor,
        state: SemanticStateView,
        frozen_prefix: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError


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
        **model_kwargs: Any,
    ) -> DualSystemDeployment:
        validate_fast_precision(fast_precision)
        cls._ensure_plugins_discovered()
        from .hub import resolve_checkpoint

        config, ckpt_dir = resolve_checkpoint(model_id_or_path)
        builder = cls.resolve(config, ckpt_dir)
        return builder(
            config,
            ckpt_dir,
            slow_devices=slow_devices,
            fast_devices=fast_devices,
            fast_precision=fast_precision,
            prompt=prompt,
            **model_kwargs,
        )
