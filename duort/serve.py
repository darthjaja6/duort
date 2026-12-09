"""OpenPI-compatible multi-stream WebSocket policy server powered by duort.Engine."""

from __future__ import annotations

import argparse
import asyncio
import collections
import functools
import http
import importlib.util
import threading
import time
import traceback
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import torch

from .channel import Engine
from .models.base import ModelRegistry, PolicyProcessor
from .models.hub import resolve_checkpoint
from .models.processing import IdentityPolicyProcessor

DEFAULT_SERVER_PROMPT = "manipulate the object"
VALID_SERVE_MODES: Tuple[str, ...] = ("async", "sync")


def _require_serve_deps():
    missing = [pkg for pkg in ("msgpack", "numpy", "websockets") if importlib.util.find_spec(pkg) is None]
    if missing:
        raise ImportError(
            f"duort serve requires {', '.join(missing)}. Install with: pip install 'duort[serve]'"
        )
    import msgpack
    import numpy as np
    import websockets
    import websockets.asyncio.server as ws_server
    import websockets.frames as ws_frames

    return msgpack, np, websockets, ws_server, ws_frames


def _make_msgpack_codec(msgpack, np):
    def _pack_array(obj: Any) -> Any:
        if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported numpy dtype in msgpack payload: {obj.dtype}")
        if isinstance(obj, np.ndarray):
            arr = np.ascontiguousarray(obj)
            return {
                b"__ndarray__": True,
                b"data": arr.tobytes(),
                b"dtype": arr.dtype.str,
                b"shape": arr.shape,
            }
        if isinstance(obj, np.generic):
            return {
                b"__npgeneric__": True,
                b"data": obj.item(),
                b"dtype": obj.dtype.str,
            }
        return obj

    def _unpack_array(obj: Any) -> Any:
        if b"__ndarray__" in obj:
            return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"]).copy()
        if b"__npgeneric__" in obj:
            return np.dtype(obj[b"dtype"]).type(obj[b"data"])
        return obj

    packer_cls = functools.partial(msgpack.Packer, default=_pack_array)
    unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)
    return packer_cls, unpackb


class DuoRTPolicyServer:
    """Concurrent multi-stream WebSocket policy server speaking the OpenPI msgpack-numpy protocol."""

    def __init__(
        self,
        engine: Engine,
        *,
        model_id: str,
        processor: Optional[PolicyProcessor] = None,
        action_horizon: Optional[int] = None,
        mode: str = "async",
        default_prompt: str = DEFAULT_SERVER_PROMPT,
        idle_evict_s: float = 0.5,
        host: str = "0.0.0.0",
        port: int = 8000,
    ) -> None:
        if mode not in VALID_SERVE_MODES:
            raise ValueError(f"mode must be one of {VALID_SERVE_MODES}, got {mode!r}")
        self.engine = engine
        self.model_id = model_id
        self.mode = mode
        self.processor: PolicyProcessor = processor if processor is not None else IdentityPolicyProcessor()
        self.action_horizon = action_horizon
        raw_horizon = (
            action_horizon
            if action_horizon is not None
            else (
                self.processor.default_action_horizon
                if self.processor.default_action_horizon is not None
                else engine.horizon_steps
            )
        )
        eff_horizon = min(int(raw_horizon), int(engine.horizon_steps))
        if eff_horizon < 1:
            raise ValueError(f"action_horizon must be >= 1, got {eff_horizon}")
        if self.processor.max_action_horizon is not None and eff_horizon > self.processor.max_action_horizon:
            raise ValueError(
                f"Effective action_horizon ({eff_horizon}) exceeds processor max_action_horizon "
                f"({self.processor.max_action_horizon}); pass --action-horizon <= {self.processor.max_action_horizon}"
            )
        self.effective_action_horizon = eff_horizon
        self.default_prompt = default_prompt
        self.idle_evict_s = float(idle_evict_s)
        self.host = host
        self.port = port

        n = engine.num_streams
        self._pool_lock = threading.Lock()
        self._next_conn_id = 1
        self._free_streams: Deque[int] = collections.deque(range(n))
        self._owner_conn: List[Optional[int]] = [None] * n
        self._conn_sid: Dict[int, int] = {}
        self._in_flight: List[bool] = [False] * n
        self._last_used_t: List[float] = [0.0] * n
        self._stream_locks = [threading.Lock() for _ in range(n)]
        self._last_prompt: List[str] = [default_prompt] * n
        self._needs_slow_sync: List[bool] = [True] * n

    def _new_conn_id(self) -> int:
        with self._pool_lock:
            cid = self._next_conn_id
            self._next_conn_id += 1
            return cid

    def _slow_has_slot_state(self, stream_id: int) -> bool:
        stg0 = self.engine._slow_stage0_for_stream(stream_id)
        return bool(stg0 is not None and getattr(stg0, "accepts_slow_state", False))

    def _slow_accepts_state(self, stream_id: int) -> bool:
        return bool(self.processor.slow_state_input or self._slow_has_slot_state(stream_id))

    def _scrub_stream_locked(self, stream_id: int) -> None:
        if self._slow_has_slot_state(stream_id):
            self.engine.set_prompt(
                self.default_prompt,
                state=torch.zeros(1, dtype=torch.float32),
                stream_id=stream_id,
            )
            self._last_prompt[stream_id] = self.default_prompt
        elif self._last_prompt[stream_id] != self.default_prompt or self.processor.slow_state_input:
            self.engine.set_prompt(self.default_prompt, stream_id=stream_id)
            self._last_prompt[stream_id] = self.default_prompt
        self._needs_slow_sync[stream_id] = True

    def _acquire_for_conn(self, conn_id: int) -> int:
        now = time.monotonic()
        reclaimed = False
        with self._pool_lock:
            cur_sid = self._conn_sid.get(conn_id)
            if cur_sid is not None:
                self._in_flight[cur_sid] = True
                self._last_used_t[cur_sid] = now
                return cur_sid

            if self._free_streams:
                sid = self._free_streams.popleft()
                self._owner_conn[sid] = conn_id
                self._conn_sid[conn_id] = sid
                self._in_flight[sid] = True
                self._last_used_t[sid] = now
                self._needs_slow_sync[sid] = True
                return sid

            # Reclaim the least-recently-used stream whose previous client has been idle >= idle_evict_s
            lru_sid: Optional[int] = None
            lru_t = now
            for s in range(self.engine.num_streams):
                if not self._in_flight[s] and (now - self._last_used_t[s]) >= self.idle_evict_s:
                    if lru_sid is None or self._last_used_t[s] < lru_t:
                        lru_sid = s
                        lru_t = self._last_used_t[s]

            if lru_sid is None:
                raise RuntimeError(
                    f"All {self.engine.num_streams} engine stream(s) are occupied by active clients; "
                    "launch 'duort serve --streams <N>' with higher concurrency"
                )

            sid = lru_sid
            prev_conn = self._owner_conn[sid]
            if prev_conn is not None and prev_conn > 0:
                self._conn_sid.pop(prev_conn, None)
            self._owner_conn[sid] = conn_id
            self._conn_sid[conn_id] = sid
            self._in_flight[sid] = True
            self._last_used_t[sid] = now
            reclaimed = True

        if reclaimed:
            with self._stream_locks[sid]:
                self._scrub_stream_locked(sid)
        return sid

    def _finish_call(self, conn_id: int, sid: int) -> None:
        with self._pool_lock:
            if self._owner_conn[sid] == conn_id:
                self._in_flight[sid] = False
                self._last_used_t[sid] = time.monotonic()

    def _release_conn(self, conn_id: int) -> None:
        with self._pool_lock:
            sid = self._conn_sid.pop(conn_id, None)
            if sid is None:
                return
            self._owner_conn[sid] = -1
            self._in_flight[sid] = True
        with self._stream_locks[sid]:
            self._scrub_stream_locked(sid)
        with self._pool_lock:
            self._owner_conn[sid] = None
            self._in_flight[sid] = False
            self._free_streams.append(sid)

    def infer_for_conn(self, obs: Dict[str, Any], *, conn_id: int) -> Tuple[int, Dict[str, Any]]:
        sid = self._acquire_for_conn(conn_id)
        try:
            res = self.infer_dict(obs, stream_id=sid)
            return sid, res
        finally:
            self._finish_call(conn_id, sid)

    def infer_dict(self, obs: Dict[str, Any], *, stream_id: int) -> Dict[str, Any]:
        sid = int(stream_id)
        if sid < 0 or sid >= self.engine.num_streams:
            raise IndexError(f"stream_id {sid} out of range [0, {self.engine.num_streams})")
        assert self.engine._fast_spec is not None

        proc = self.processor.preprocess_observation(
            obs,
            slow_obs_shape=self.engine.slow_obs_shape,
            fast_obs_shape=self.engine.fast_obs_shape,
            fast_obs_is_noise=bool(self.engine._fast_spec.fast_obs_is_noise),
        )
        reset_req = bool(obs.get("reset", False))

        with self._stream_locks[sid]:
            prompt_changed = proc.prompt is not None and proc.prompt != self._last_prompt[sid]
            eff_prompt = proc.prompt if proc.prompt is not None else self._last_prompt[sid]
            eff_wait_slow = self.mode == "sync" or reset_req or self._needs_slow_sync[sid] or prompt_changed
            if eff_wait_slow and proc.slow_obs is None:
                raise ValueError(
                    "Camera observation is required in sync mode or on stream initialization, reset, or prompt change"
                )

            will_push_slow = eff_wait_slow or (proc.slow_obs is not None and self.engine.should_refresh_slow(sid))
            slow_takes_state = self._slow_accepts_state(sid)
            if will_push_slow and slow_takes_state and proc.norm_state is not None:
                self.engine.set_prompt(eff_prompt, state=proc.norm_state, stream_id=sid)
                self._last_prompt[sid] = eff_prompt
            elif reset_req and proc.norm_state is None and slow_takes_state:
                reset_kw = {"state": torch.zeros(1, dtype=torch.float32)} if self._slow_has_slot_state(sid) else {}
                self.engine.set_prompt(eff_prompt, stream_id=sid, **reset_kw)
                self._last_prompt[sid] = eff_prompt
            elif prompt_changed:
                self.engine.set_prompt(eff_prompt, stream_id=sid)
                self._last_prompt[sid] = eff_prompt

            chunk = self.engine.infer_chunk(
                proc.slow_obs if will_push_slow else None,
                proc.fast_obs,
                stream_id=sid,
                wait_slow=eff_wait_slow,
                cpu=True,
            )
            self._needs_slow_sync[sid] = False

        actions_t = self.processor.postprocess_actions(
            chunk,
            horizon=self.effective_action_horizon,
            context=proc.context,
        )
        return {"actions": actions_t.numpy()}

    async def run(self) -> None:
        msgpack, np, websockets, ws_server, ws_frames = _require_serve_deps()
        packer_cls, unpackb = _make_msgpack_codec(msgpack, np)

        def _health_check(connection, request):
            if request.path == "/healthz":
                return connection.respond(http.HTTPStatus.OK, "OK\n")
            return None

        async def _handler(websocket):
            conn_id = self._new_conn_id()
            packer = packer_cls()
            try:
                out_dim = (
                    self.processor.out_action_dim
                    if self.processor.out_action_dim is not None
                    else self.engine.action_dim
                )
                metadata = {
                    "engine": "duort",
                    "model": self.model_id,
                    "mode": self.mode,
                    "num_streams": self.engine.num_streams,
                    "action_horizon": self.effective_action_horizon,
                    "action_dim": out_dim,
                }
                await websocket.send(packer.pack(metadata))
                prev_total_s: Optional[float] = None
                while True:
                    t_start = time.monotonic()
                    raw_msg = await websocket.recv()
                    obs = unpackb(raw_msg)
                    t_infer0 = time.monotonic()
                    sid, result = await asyncio.to_thread(
                        self.infer_for_conn,
                        obs,
                        conn_id=conn_id,
                    )
                    infer_ms = (time.monotonic() - t_infer0) * 1000.0
                    timing: Dict[str, float] = {"infer_ms": infer_ms, "stream_id": float(sid)}
                    if prev_total_s is not None:
                        timing["prev_total_ms"] = prev_total_s * 1000.0
                    result["server_timing"] = timing
                    await websocket.send(packer.pack(result))
                    prev_total_s = time.monotonic() - t_start
            except websockets.ConnectionClosed:
                return
            except Exception:
                try:
                    await websocket.send(traceback.format_exc())
                    await websocket.close(
                        code=ws_frames.CloseCode.INTERNAL_ERROR,
                        reason="Internal server error. Traceback sent in previous frame.",
                    )
                except websockets.ConnectionClosed:
                    return
                raise
            finally:
                await asyncio.to_thread(self._release_conn, conn_id)

        async with ws_server.serve(
            _handler,
            self.host,
            self.port,
            compression=None,
            max_size=None,
            ping_interval=None,
            ping_timeout=None,
            process_request=_health_check,
        ):
            print(
                f"[duort serve] Listening on ws://{self.host}:{self.port} "
                f"(healthcheck: http://{self.host}:{self.port}/healthz | "
                f"model={self.model_id} | mode={self.mode} | streams={self.engine.num_streams})",
                flush=True,
            )
            await asyncio.Future()


def _parse_device_list(spec: Optional[str]) -> Optional[List[int]]:
    if not spec:
        return None
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def add_serve_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        type=str,
        default="lerobot/smolvla_base",
        help="Hugging Face repo ID, repo:subpath (safetensors or Orbax), or local checkpoint directory",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="WebSocket / HTTP healthcheck port (default: 8000)")
    parser.add_argument(
        "--mode",
        choices=VALID_SERVE_MODES,
        default="async",
        help="Serving mode: 'async' for real-time dual-rate control, 'sync' for turn-based simulation (default: async)",
    )
    parser.add_argument("--streams", type=int, default=8, help="Max concurrent robot streams (default: 8)")
    parser.add_argument("--slow-hz", type=float, default=5.0, help="Max background Slow VLM refresh rate per stream")
    parser.add_argument("--fast-hz", type=float, default=20.0, help="Target Fast chunk rate per stream")
    parser.add_argument("--deadline-ms", type=float, default=35.0, help="Fast batching deadline in ms")
    parser.add_argument(
        "--max-slice-ms",
        type=float,
        default=None,
        help="Colocated Slow micro-slice budget in ms (defaults to 2.0 in async mode, inf in sync mode)",
    )
    parser.add_argument("--chunk-size", type=int, default=None, help="Optional override for denoised chunk length")
    parser.add_argument("--action-horizon", type=int, default=None, help="Optional output action chunk length slice")
    parser.add_argument("--num-cameras", type=int, default=None, help="Optional override for active camera count")
    parser.add_argument(
        "--embodiment-tag",
        type=str,
        default=None,
        help="Optional embodiment or dataset tag for multi-embodiment checkpoints",
    )
    parser.add_argument(
        "--embodiment-id",
        type=int,
        default=None,
        help="Optional explicit integer embodiment projector ID override",
    )
    parser.add_argument(
        "--discrete-state",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override discrete state prompt tokenization (--discrete-state / --no-discrete-state)",
    )
    parser.add_argument(
        "--prompt-len",
        type=int,
        default=None,
        help="Optional override for static prompt token capacity per stream",
    )
    parser.add_argument("--precision", choices=["bf16", "fp8", "auto"], default="bf16", help="Fast head precision")
    parser.add_argument("--slow-devices", type=str, default=None, help="Comma-separated Slow GPU IDs (e.g. '0')")
    parser.add_argument("--fast-devices", type=str, default=None, help="Comma-separated Fast GPU IDs (e.g. '1,2,3')")


def run_from_args(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("duort serve requires at least one NVIDIA CUDA GPU")
    _require_serve_deps()
    cfg, ckpt_dir = resolve_checkpoint(args.model)
    processor = ModelRegistry.build_processor(
        ckpt_dir,
        config=cfg,
        discrete_state_override=args.discrete_state,
        embodiment_tag=args.embodiment_tag,
    )

    slow_devs = _parse_device_list(args.slow_devices)
    fast_devs = _parse_device_list(args.fast_devices)
    eff_fast = fast_devs if fast_devs is not None else (slow_devs if slow_devs is not None else [0])

    prec = args.precision
    if prec == "auto":
        prec = "fp8" if min(torch.cuda.get_device_capability(d) for d in eff_fast) >= (8, 9) else "bf16"

    model_kw: Dict[str, Any] = dict(processor.model_init_kwargs())
    if args.embodiment_id is not None:
        model_kw["embodiment_id"] = args.embodiment_id
    if args.prompt_len is not None:
        model_kw["prompt_len"] = args.prompt_len
    if args.chunk_size is not None:
        model_kw["chunk_size"] = args.chunk_size
    if args.num_cameras is not None:
        model_kw["num_cameras"] = args.num_cameras

    if args.action_horizon is not None:
        eff_action_horizon: Optional[int] = args.action_horizon
    elif args.chunk_size is not None:
        eff_action_horizon = (
            min(args.chunk_size, processor.max_action_horizon)
            if processor.max_action_horizon is not None
            else args.chunk_size
        )
    else:
        eff_action_horizon = None

    eff_max_slice_ms = (
        float(args.max_slice_ms)
        if args.max_slice_ms is not None
        else (float("inf") if args.mode == "sync" else 2.0)
    )

    with Engine(
        str(ckpt_dir),
        num_streams=args.streams,
        slow_devices=slow_devs,
        fast_devices=fast_devs,
        slow_rate_hz=args.slow_hz,
        fast_rate_hz=args.fast_hz,
        deadline_ms=args.deadline_ms,
        max_slice_ms=eff_max_slice_ms,
        slow_batch_size=min(4, args.streams),
        fast_precision=prec,
        rtc_inpaint=False,
        prompt=DEFAULT_SERVER_PROMPT,
        model_kwargs=model_kw or None,
    ) as engine:
        server = DuoRTPolicyServer(
            engine,
            model_id=args.model,
            processor=processor,
            action_horizon=eff_action_horizon,
            mode=args.mode,
            default_prompt=DEFAULT_SERVER_PROMPT,
            host=args.host,
            port=args.port,
        )
        asyncio.run(server.run())


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="duort serve", description="Launch OpenPI-compatible DuoRT policy server")
    add_serve_args(parser)
    run_from_args(parser.parse_args(argv))


if __name__ == "__main__":
    main()
