"""OpenPI-compatible multi-stream WebSocket policy server powered by duort.Engine."""

from __future__ import annotations

import argparse
import asyncio
import collections
import functools
import http
import importlib.util
import json
from pathlib import Path
import threading
import time
import traceback
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

from safetensors import safe_open
import torch
import torch.nn.functional as F

from .channel import Engine
from .models.hub import resolve_checkpoint

DEFAULT_SERVER_PROMPT = "manipulate the object"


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


def _inspect_processor_json(json_path: Path, feature_type: str) -> Tuple[Optional[str], str]:
    if not json_path.is_file():
        return None, ""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    state_file: Optional[str] = None
    norm_mode = ""
    for step in data.get("steps", []):
        if not isinstance(step, dict):
            continue
        if step.get("state_file") and state_file is None:
            state_file = str(step["state_file"])
        step_cfg = step.get("config")
        if isinstance(step_cfg, dict):
            nm = step_cfg.get("norm_map")
            if isinstance(nm, dict) and nm.get(feature_type) and not norm_mode:
                norm_mode = str(nm[feature_type])
    return state_file, norm_mode


class _CheckpointNormalizer:
    """Loads independent state and action normalizers from a resolved checkpoint directory."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
    ) -> None:
        default_discrete = bool(cfg.get("discrete_state_input", cfg.get("type") == "pi05"))
        self.discrete_state_input = (
            bool(discrete_state_override) if discrete_state_override is not None else default_discrete
        )
        out_feats = cfg.get("output_features", {})
        act_feat = out_feats.get("action", {}) if isinstance(out_feats, dict) else {}
        self.out_action_dim: Optional[int] = (
            int(act_feat["shape"][0]) if isinstance(act_feat, dict) and "shape" in act_feat else None
        )

        self.state_mode = "none"
        self.action_mode = "none"
        self._st_a: Optional[torch.Tensor] = None
        self._st_b: Optional[torch.Tensor] = None
        self._ac_a: Optional[torch.Tensor] = None
        self._ac_b: Optional[torch.Tensor] = None

        norm_map = cfg.get("normalization_mapping") or {}
        cfg_state_norm = str(norm_map.get("STATE", "")) if isinstance(norm_map, dict) else ""
        cfg_action_norm = str(norm_map.get("ACTION", "")) if isinstance(norm_map, dict) else ""
        exp_pre, json_state_norm = _inspect_processor_json(ckpt_dir / "policy_preprocessor.json", "STATE")
        exp_post, json_action_norm = _inspect_processor_json(ckpt_dir / "policy_postprocessor.json", "ACTION")
        state_norm = cfg_state_norm or json_state_norm
        action_norm = cfg_action_norm or json_action_norm

        norm_json = ckpt_dir / "norm_stats.json"
        pre_files = sorted(ckpt_dir.glob("policy_preprocessor_*_normalizer*.safetensors"))
        post_files = sorted(ckpt_dir.glob("policy_postprocessor_*_unnormalizer*.safetensors"))

        if norm_json.is_file():
            raw = json.loads(norm_json.read_text(encoding="utf-8"))
            ns = raw.get("norm_stats", raw)
            st_ns = ns.get("state", {})
            ac_ns = ns.get("actions", {})

            if st_ns and state_norm != "IDENTITY":
                if state_norm == "MEAN_STD" or ("q01" not in st_ns and "mean" in st_ns):
                    if "mean" not in st_ns or "std" not in st_ns:
                        raise KeyError(f"Missing state.mean/std in {norm_json}")
                    self._st_a = torch.tensor(st_ns["mean"], dtype=torch.float32)
                    self._st_b = torch.tensor(st_ns["std"], dtype=torch.float32)
                    self.state_mode = "mean_std"
                elif "q01" in st_ns and "q99" in st_ns:
                    self._st_a = torch.tensor(st_ns["q01"], dtype=torch.float32)
                    self._st_b = torch.tensor(st_ns["q99"], dtype=torch.float32)
                    self.state_mode = "quantiles"
                elif state_norm in ("QUANTILES", "MIN_MAX"):
                    raise KeyError(f"Missing state.q01/q99 in {norm_json}")

            if ac_ns and action_norm != "IDENTITY":
                if action_norm == "MEAN_STD" or ("q01" not in ac_ns and "mean" in ac_ns):
                    if "mean" not in ac_ns or "std" not in ac_ns:
                        raise KeyError(f"Missing actions.mean/std in {norm_json}")
                    self._ac_a = torch.tensor(ac_ns["mean"], dtype=torch.float32)
                    self._ac_b = torch.tensor(ac_ns["std"], dtype=torch.float32)
                    self.action_mode = "mean_std"
                elif "q01" in ac_ns and "q99" in ac_ns:
                    self._ac_a = torch.tensor(ac_ns["q01"], dtype=torch.float32)
                    self._ac_b = torch.tensor(ac_ns["q99"], dtype=torch.float32)
                    self.action_mode = "quantiles"
                else:
                    raise KeyError(f"Missing actions.q01/q99 in {norm_json}")
        else:
            if pre_files and state_norm != "IDENTITY":
                with safe_open(str(pre_files[0]), framework="pt", device="cpu") as f:
                    p_keys = set(f.keys())
                    if state_norm == "MEAN_STD":
                        if "observation.state.mean" not in p_keys or "observation.state.std" not in p_keys:
                            raise KeyError(f"Missing observation.state.mean/std in {pre_files[0]}")
                        self._st_a = f.get_tensor("observation.state.mean").float()
                        self._st_b = f.get_tensor("observation.state.std").float()
                        self.state_mode = "mean_std"
                    elif state_norm == "QUANTILES":
                        if "observation.state.q01" not in p_keys or "observation.state.q99" not in p_keys:
                            raise KeyError(f"Missing observation.state.q01/q99 in {pre_files[0]}")
                        self._st_a = f.get_tensor("observation.state.q01").float()
                        self._st_b = f.get_tensor("observation.state.q99").float()
                        self.state_mode = "quantiles"
                    elif state_norm == "MIN_MAX":
                        if "observation.state.min" not in p_keys or "observation.state.max" not in p_keys:
                            raise KeyError(f"Missing observation.state.min/max in {pre_files[0]}")
                        self._st_a = f.get_tensor("observation.state.min").float()
                        self._st_b = f.get_tensor("observation.state.max").float()
                        self.state_mode = "quantiles"
                    elif "observation.state.mean" in p_keys and "observation.state.std" in p_keys:
                        self._st_a = f.get_tensor("observation.state.mean").float()
                        self._st_b = f.get_tensor("observation.state.std").float()
                        self.state_mode = "mean_std"
                    elif "observation.state.q01" in p_keys and "observation.state.q99" in p_keys:
                        self._st_a = f.get_tensor("observation.state.q01").float()
                        self._st_b = f.get_tensor("observation.state.q99").float()
                        self.state_mode = "quantiles"
                    elif "observation.state.min" in p_keys and "observation.state.max" in p_keys:
                        self._st_a = f.get_tensor("observation.state.min").float()
                        self._st_b = f.get_tensor("observation.state.max").float()
                        self.state_mode = "quantiles"
            elif exp_pre or cfg_state_norm in ("QUANTILES", "MEAN_STD", "MIN_MAX"):
                raise FileNotFoundError(
                    f"Checkpoint {ckpt_dir} declares state normalization "
                    f"({exp_pre or cfg_state_norm}), but preprocessor stats file is missing"
                )

            if post_files and action_norm != "IDENTITY":
                with safe_open(str(post_files[0]), framework="pt", device="cpu") as f:
                    u_keys = set(f.keys())
                    if action_norm == "MEAN_STD":
                        if "action.mean" not in u_keys or "action.std" not in u_keys:
                            raise KeyError(f"Missing action.mean/std in {post_files[0]}")
                        self._ac_a = f.get_tensor("action.mean").float()
                        self._ac_b = f.get_tensor("action.std").float()
                        self.action_mode = "mean_std"
                    elif action_norm == "QUANTILES":
                        if "action.q01" not in u_keys or "action.q99" not in u_keys:
                            raise KeyError(f"Missing action.q01/q99 in {post_files[0]}")
                        self._ac_a = f.get_tensor("action.q01").float()
                        self._ac_b = f.get_tensor("action.q99").float()
                        self.action_mode = "quantiles"
                    elif action_norm == "MIN_MAX":
                        if "action.min" not in u_keys or "action.max" not in u_keys:
                            raise KeyError(f"Missing action.min/max in {post_files[0]}")
                        self._ac_a = f.get_tensor("action.min").float()
                        self._ac_b = f.get_tensor("action.max").float()
                        self.action_mode = "quantiles"
                    elif "action.mean" in u_keys and "action.std" in u_keys:
                        self._ac_a = f.get_tensor("action.mean").float()
                        self._ac_b = f.get_tensor("action.std").float()
                        self.action_mode = "mean_std"
                    elif "action.q01" in u_keys and "action.q99" in u_keys:
                        self._ac_a = f.get_tensor("action.q01").float()
                        self._ac_b = f.get_tensor("action.q99").float()
                        self.action_mode = "quantiles"
                    elif "action.min" in u_keys and "action.max" in u_keys:
                        self._ac_a = f.get_tensor("action.min").float()
                        self._ac_b = f.get_tensor("action.max").float()
                        self.action_mode = "quantiles"
                    else:
                        raise KeyError(f"Unrecognized action normalizer keys in {post_files[0]}: {sorted(u_keys)}")
            elif exp_post or cfg_action_norm in ("QUANTILES", "MEAN_STD", "MIN_MAX"):
                raise FileNotFoundError(
                    f"Checkpoint {ckpt_dir} declares action normalization "
                    f"({exp_post or cfg_action_norm}), but postprocessor stats file is missing"
                )

    def normalize_state(self, st: torch.Tensor) -> torch.Tensor:
        st = st.float().flatten()
        if self.state_mode == "quantiles" and self._st_a is not None and self._st_b is not None:
            d = min(st.numel(), self._st_a.numel())
            out = st.clone()
            out[:d] = (st[:d] - self._st_a[:d]) / (self._st_b[:d] - self._st_a[:d] + 1e-6) * 2.0 - 1.0
            return out
        if self.state_mode == "mean_std" and self._st_a is not None and self._st_b is not None:
            d = min(st.numel(), self._st_a.numel())
            out = st.clone()
            out[:d] = (st[:d] - self._st_a[:d]) / (self._st_b[:d] + 1e-8)
            return out
        return st

    def unnormalize_actions(self, chunk: torch.Tensor, *, horizon: Optional[int] = None) -> torch.Tensor:
        out = chunk.detach().cpu().float()
        if horizon is not None:
            out = out[:horizon]
        if self.out_action_dim is not None:
            out = out[:, : self.out_action_dim]
        if self.action_mode == "quantiles" and self._ac_a is not None and self._ac_b is not None:
            d = min(out.size(-1), self._ac_a.numel())
            out = out.clone()
            out[:, :d] = (out[:, :d] + 1.0) * 0.5 * (self._ac_b[:d] - self._ac_a[:d] + 1e-6) + self._ac_a[:d]
        elif self.action_mode == "mean_std" and self._ac_a is not None and self._ac_b is not None:
            d = min(out.size(-1), self._ac_a.numel())
            out = out.clone()
            out[:, :d] = out[:, :d] * (self._ac_b[:d] + 1e-8) + self._ac_a[:d]
        return out


def _extract_camera_tensor(obs: Dict[str, Any], slow_obs_shape: Tuple[int, ...], np) -> Optional[torch.Tensor]:
    if "slow_obs" in obs:
        arr = np.asarray(obs["slow_obs"])
        return torch.from_numpy(arr.copy())

    if len(slow_obs_shape) != 4:
        return None
    num_cams, channels, target_h, target_w = slow_obs_shape
    if channels != 3:
        return None

    raw_imgs: List[Any] = []
    if "observation/image" in obs:
        raw_imgs.append(obs["observation/image"])
        for k in ("observation/wrist_image", "observation/left_wrist_image", "observation/right_wrist_image"):
            if k in obs:
                raw_imgs.append(obs[k])
    elif "images" in obs or "image" in obs:
        imgs = obs["images"] if "images" in obs else obs["image"]
        if isinstance(imgs, dict):
            raw_imgs.extend(imgs[k] for k in sorted(imgs.keys()))
        elif isinstance(imgs, (list, tuple)):
            raw_imgs.extend(imgs)
        else:
            arr = np.asarray(imgs)
            if arr.ndim == 4:
                raw_imgs.extend(arr[i] for i in range(arr.shape[0]))
            else:
                raw_imgs.append(arr)
    else:
        img_keys = sorted(
            k
            for k, v in obs.items()
            if isinstance(k, str)
            and "image" in k.lower()
            and "mask" not in k.lower()
            and "history" not in k.lower()
            and not isinstance(v, (dict, str, bytes, bool))
        )
        raw_imgs.extend(obs[k] for k in img_keys)

    if not raw_imgs:
        return None
    if len(raw_imgs) != num_cams:
        raise ValueError(
            f"Model expects {num_cams} camera image(s), got {len(raw_imgs)} in request "
            f"(pass --num-cameras {len(raw_imgs)} if serving a {len(raw_imgs)}-camera setup)"
        )

    cam_tensors: List[torch.Tensor] = []
    for raw in raw_imgs:
        arr = np.asarray(raw)
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        t = torch.from_numpy(arr.copy())
        if t.ndim != 3:
            raise ValueError(f"Expected 3D camera image, got shape {tuple(t.shape)}")
        if t.shape[-1] == 3 and t.shape[0] != 3:
            t = t.permute(2, 0, 1).contiguous()
        if t.shape[1] != target_h or t.shape[2] != target_w:
            t = (
                F.interpolate(
                    t.unsqueeze(0).float(),
                    size=(target_h, target_w),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                .round()
                .clamp(0.0, 255.0)
                .to(torch.uint8)
                .squeeze(0)
            )
        cam_tensors.append(t)

    return torch.stack(cam_tensors, dim=0)


class DuoRTPolicyServer:
    """Concurrent multi-stream WebSocket policy server speaking the OpenPI msgpack-numpy protocol."""

    def __init__(
        self,
        engine: Engine,
        *,
        model_id: str,
        normalizer: Optional[_CheckpointNormalizer] = None,
        action_horizon: Optional[int] = None,
        default_prompt: str = DEFAULT_SERVER_PROMPT,
        idle_evict_s: float = 0.5,
        host: str = "0.0.0.0",
        port: int = 8000,
    ) -> None:
        self.engine = engine
        self.model_id = model_id
        self.normalizer = normalizer
        self.action_horizon = action_horizon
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
        if self.normalizer is not None and self.normalizer.discrete_state_input:
            return True
        return self._slow_has_slot_state(stream_id)

    def _scrub_stream_locked(self, stream_id: int) -> None:
        if self._slow_has_slot_state(stream_id):
            self.engine.set_prompt(
                self.default_prompt,
                state=torch.zeros(1, dtype=torch.float32),
                stream_id=stream_id,
            )
            self._last_prompt[stream_id] = self.default_prompt
        elif self._last_prompt[stream_id] != self.default_prompt or (
            self.normalizer is not None and self.normalizer.discrete_state_input
        ):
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

    def infer_for_conn(
        self,
        obs: Dict[str, Any],
        *,
        conn_id: int,
        np,
    ) -> Tuple[int, Dict[str, Any]]:
        sid = self._acquire_for_conn(conn_id)
        try:
            res = self.infer_dict(obs, stream_id=sid, np=np)
            return sid, res
        finally:
            self._finish_call(conn_id, sid)

    def infer_dict(self, obs: Dict[str, Any], *, stream_id: int, np) -> Dict[str, Any]:
        sid = int(stream_id)
        if sid < 0 or sid >= self.engine.num_streams:
            raise IndexError(f"stream_id {sid} out of range [0, {self.engine.num_streams})")

        slow_obs = _extract_camera_tensor(obs, self.engine.slow_obs_shape, np)
        raw_state = obs.get("observation/state", obs.get("state", obs.get("fast_obs")))
        norm_state: Optional[torch.Tensor] = None
        if raw_state is not None:
            st_t = torch.from_numpy(np.asarray(raw_state, dtype=np.float32).copy())
            norm_state = self.normalizer.normalize_state(st_t) if self.normalizer is not None else st_t

        prompt_val = obs.get("prompt", obs.get("task"))
        reset_req = bool(obs.get("reset", False))

        fast_obs: Optional[torch.Tensor] = None
        assert self.engine._fast_spec is not None
        if not self.engine._fast_spec.fast_obs_is_noise:
            if norm_state is None:
                raise ValueError("Model requires state / fast_obs in request dictionary")
            target_dim = self.engine.fast_obs_shape[-1]
            st_flat = norm_state.flatten()
            if st_flat.numel() < target_dim:
                st_flat = F.pad(st_flat, (0, target_dim - st_flat.numel()), value=0.0)
            else:
                st_flat = st_flat[:target_dim]
            fast_obs = st_flat.view(self.engine.fast_obs_shape)

        with self._stream_locks[sid]:
            prompt_changed = prompt_val is not None and str(prompt_val) != self._last_prompt[sid]
            eff_prompt = str(prompt_val) if prompt_val is not None else self._last_prompt[sid]
            eff_wait_slow = reset_req or self._needs_slow_sync[sid] or prompt_changed
            if eff_wait_slow and slow_obs is None:
                raise ValueError("Camera observation is required on stream initialization, reset, or prompt change")

            will_push_slow = eff_wait_slow or (slow_obs is not None and self.engine.should_refresh_slow(sid))
            slow_takes_state = self._slow_accepts_state(sid)
            if will_push_slow and slow_takes_state and norm_state is not None:
                self.engine.set_prompt(eff_prompt, state=norm_state, stream_id=sid)
                self._last_prompt[sid] = eff_prompt
            elif reset_req and norm_state is None and slow_takes_state:
                reset_kw = {"state": torch.zeros(1, dtype=torch.float32)} if self._slow_has_slot_state(sid) else {}
                self.engine.set_prompt(eff_prompt, stream_id=sid, **reset_kw)
                self._last_prompt[sid] = eff_prompt
            elif prompt_changed:
                self.engine.set_prompt(eff_prompt, stream_id=sid)
                self._last_prompt[sid] = eff_prompt

            chunk = self.engine.infer_chunk(
                slow_obs if will_push_slow else None,
                fast_obs,
                stream_id=sid,
                wait_slow=eff_wait_slow,
                cpu=True,
            )
            self._needs_slow_sync[sid] = False

        if self.normalizer is not None:
            actions_t = self.normalizer.unnormalize_actions(chunk, horizon=self.action_horizon)
        else:
            actions_t = chunk[: self.action_horizon] if self.action_horizon is not None else chunk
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
                    self.normalizer.out_action_dim
                    if self.normalizer is not None and self.normalizer.out_action_dim is not None
                    else self.engine.action_dim
                )
                eff_horizon = self.action_horizon if self.action_horizon is not None else self.engine.horizon_steps
                metadata = {
                    "engine": "duort",
                    "model": self.model_id,
                    "num_streams": self.engine.num_streams,
                    "action_horizon": eff_horizon,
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
                        np=np,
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
                f"model={self.model_id} | streams={self.engine.num_streams})",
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
    parser.add_argument("--streams", type=int, default=8, help="Max concurrent robot streams (default: 8)")
    parser.add_argument("--slow-hz", type=float, default=5.0, help="Max background Slow VLM refresh rate per stream")
    parser.add_argument("--fast-hz", type=float, default=20.0, help="Target Fast chunk rate per stream")
    parser.add_argument("--deadline-ms", type=float, default=35.0, help="Fast batching deadline in ms")
    parser.add_argument("--chunk-size", type=int, default=None, help="Optional override for denoised chunk length")
    parser.add_argument("--action-horizon", type=int, default=None, help="Optional output action chunk length slice")
    parser.add_argument("--num-cameras", type=int, default=None, help="Optional override for active camera count")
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
    normalizer = _CheckpointNormalizer(cfg, ckpt_dir, discrete_state_override=args.discrete_state)

    slow_devs = _parse_device_list(args.slow_devices)
    fast_devs = _parse_device_list(args.fast_devices)
    eff_fast = fast_devs if fast_devs is not None else (slow_devs if slow_devs is not None else [0])

    prec = args.precision
    if prec == "auto":
        prec = "fp8" if min(torch.cuda.get_device_capability(d) for d in eff_fast) >= (8, 9) else "bf16"

    model_kw: Dict[str, Any] = {}
    if args.prompt_len is not None:
        model_kw["prompt_len"] = args.prompt_len
    if args.chunk_size is not None:
        model_kw["chunk_size"] = args.chunk_size
    if args.num_cameras is not None:
        model_kw["num_cameras"] = args.num_cameras

    with Engine(
        str(ckpt_dir),
        num_streams=args.streams,
        slow_devices=slow_devs,
        fast_devices=fast_devs,
        slow_rate_hz=args.slow_hz,
        fast_rate_hz=args.fast_hz,
        deadline_ms=args.deadline_ms,
        slow_batch_size=min(4, args.streams),
        fast_precision=prec,
        rtc_inpaint=False,
        prompt=DEFAULT_SERVER_PROMPT,
        model_kwargs=model_kw or None,
    ) as engine:
        server = DuoRTPolicyServer(
            engine,
            model_id=args.model,
            normalizer=normalizer,
            action_horizon=args.action_horizon,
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
