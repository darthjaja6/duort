from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..base import PolicyProcessor, ProcessedObservation
from ..hub import load_hf_tokenizer
from ..processing import (
    _extract_direct_fast_obs,
    _to_float32_1d_tensor,
    unpack_camera_frames,
    unwrap_prompt_str,
)
from .config import (
    MolmoAct2Config,
    MolmoAct2RobotStats,
    resolve_molmoact2_checkpoint,
)

ACTION_OUTPUT_TOKEN = "<action_output>"
STATE_START_TOKEN = "<state_start>"
STATE_END_TOKEN = "<state_end>"
STATE_TOKEN_PREFIX = "<state_"
SETUP_START_TOKEN = "<setup_start>"
SETUP_END_TOKEN = "<setup_end>"
CONTROL_START_TOKEN = "<control_start>"
CONTROL_END_TOKEN = "<control_end>"

_QUESTION_TRAILING_SENTENCE_PUNCTUATION = ".,!?;:,…"
_QUESTION_TRAILING_CLOSERS = "\"'”’)]}"
_QUESTION_SURROUNDING_DELIMITERS = "\"'`“”‘’[](){}"
_QUESTION_PREFIX_PATTERNS = tuple(
    re.compile(pattern, flags=re.IGNORECASE)
    for pattern in (
        r"^(?:task|instruction|language[_ ]instruction|goal)\s*[:\-]\s*",
        r"^(?:the\s+task\s+is\s+to|your\s+task\s+is\s+to)\s+",
    )
)
_EXPLICIT_IMAGE_KEY_RE = re.compile(r"^image_?(\d+)$")


def normalize_molmoact2_question_text(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return ""
    previous = None
    while normalized and normalized != previous:
        previous = normalized
        normalized = normalized.strip().strip(_QUESTION_SURROUNDING_DELIMITERS).strip()
        for pattern in _QUESTION_PREFIX_PATTERNS:
            normalized = pattern.sub("", normalized, count=1).strip()
        normalized = normalized.rstrip(_QUESTION_TRAILING_SENTENCE_PUNCTUATION).rstrip()
        normalized = normalized.rstrip(_QUESTION_TRAILING_CLOSERS).rstrip()
        normalized = normalized.rstrip(_QUESTION_TRAILING_SENTENCE_PUNCTUATION).rstrip()
    sentence_chunks = [chunk.strip() for chunk in re.split(r"[.!?]+", normalized) if chunk.strip()]
    if len(sentence_chunks) > 1:
        normalized = "; ".join(sentence_chunks)
    return normalized.lower()


def discretize_molmoact2_state(norm_state: Any, num_state_tokens: int) -> torch.Tensor:
    if isinstance(norm_state, torch.Tensor):
        t = norm_state.detach().cpu().to(dtype=torch.float32)
    else:
        t = torch.as_tensor(norm_state, dtype=torch.float32)
    t = torch.nan_to_num(t, nan=0.0, posinf=1.0, neginf=-1.0)
    t = torch.clamp(t, -1.0, 1.0)
    scaled = (t + 1.0) * 0.5 * float(num_state_tokens - 1)
    return torch.clamp(torch.round(scaled).to(dtype=torch.int64), 0, int(num_state_tokens) - 1)


def build_molmoact2_discrete_state_string(norm_state: Any, num_state_tokens: int) -> str:
    if norm_state is None or num_state_tokens <= 0:
        return ""
    bins = discretize_molmoact2_state(norm_state, num_state_tokens).reshape(-1).tolist()
    inner = "".join(f"{STATE_TOKEN_PREFIX}{int(b)}>" for b in bins)
    return f"{STATE_START_TOKEN}{inner}{STATE_END_TOKEN}"


def _wrap_setup_text(setup_type: str, add_setup_tokens: bool) -> str:
    s = str(setup_type or "")
    if s.startswith(SETUP_START_TOKEN) and s.endswith(SETUP_END_TOKEN):
        return s
    if not s or not add_setup_tokens:
        return s
    return f"{SETUP_START_TOKEN}{s}{SETUP_END_TOKEN}"


def _wrap_control_text(control_mode: str, add_control_tokens: bool) -> str:
    c = str(control_mode or "")
    if c.startswith(CONTROL_START_TOKEN) and c.endswith(CONTROL_END_TOKEN):
        return c
    if not c or not add_control_tokens:
        return c
    return f"{CONTROL_START_TOKEN}{c}{CONTROL_END_TOKEN}"


def build_molmoact2_robot_prompt(
    *,
    task: str,
    norm_state: Any,
    num_images: int,
    image_token_str: str,
    setup_type: str,
    control_mode: str,
    num_state_tokens: int,
    add_setup_tokens: bool = True,
    add_control_tokens: bool = True,
    normalize_language: bool = True,
) -> str:
    task_text = normalize_molmoact2_question_text(str(task or "")) if normalize_language else str(task or "")
    discrete_state = build_molmoact2_discrete_state_string(norm_state, num_state_tokens)
    setup_text = _wrap_setup_text(setup_type, add_setup_tokens=add_setup_tokens)
    control_text = _wrap_control_text(control_mode, add_control_tokens=add_control_tokens)
    state_clause = f" The current state of the robot is {discrete_state}." if discrete_state else ""
    user_body = (
        f"The task is to {task_text}. The setup is {setup_text}.{state_clause} "
        f"The expected control mode is {control_text}. "
        "Given these, what action should the robot take to complete the task?"
    )
    if num_images <= 0:
        img_prefix = ""
    elif num_images == 1:
        img_prefix = image_token_str
    else:
        img_prefix = "".join(f"Image {idx + 1}{image_token_str}" for idx in range(num_images))
    return f"{img_prefix}<|im_start|>user\n{user_body}<|im_end|>\n<|im_start|>assistant\n{ACTION_OUTPUT_TOKEN}"


def resize_molmoact2_view_uint8_grid(frame: Any, target_h: int, target_w: int) -> torch.Tensor:
    """Resizes an RGB frame onto MolmoAct2's exact ``[0, 1]`` uint8-quantized grid (``antialias=False``)."""
    if hasattr(frame, "convert"):
        import numpy as np

        arr = np.asarray(frame.convert("RGB"), dtype=np.uint8)
        t = torch.from_numpy(arr.copy()).permute(2, 0, 1)
    elif isinstance(frame, torch.Tensor):
        raw = frame.detach().cpu()
        if raw.ndim == 2:
            raw = raw.unsqueeze(-1).expand(-1, -1, 3)
        if raw.ndim != 3:
            raise ValueError(f"Expected 3D RGB image, got shape {tuple(raw.shape)}")
        if raw.shape[0] == 3 and raw.shape[-1] != 3:
            t = raw
        elif raw.shape[-1] == 3:
            t = raw.permute(2, 0, 1)
        else:
            raise ValueError(f"Expected 3-channel RGB image tensor, got shape {tuple(raw.shape)}")
    else:
        import numpy as np

        arr = np.asarray(frame)
        if arr.dtype == np.object_:
            raise TypeError(f"Unsupported image frame element type: {type(frame).__name__}")
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D RGB image, got shape {arr.shape}")
        if arr.shape[0] == 3 and arr.shape[-1] != 3:
            t = torch.from_numpy(arr.copy())
        else:
            if arr.shape[-1] == 4:
                arr = arr[..., :3]
            if arr.shape[-1] != 3:
                raise ValueError(f"Expected 3-channel RGB image, got shape {arr.shape}")
            t = torch.from_numpy(arr.copy()).permute(2, 0, 1)

    if t.is_floating_point():
        f = t.to(dtype=torch.float32)
        if f.numel() > 0 and float(f.max()) > 1.5:
            t_u8 = f.round().clamp(0.0, 255.0).to(dtype=torch.uint8)
            is_u8 = True
        else:
            f01 = f.clamp(0.0, 1.0)
            is_u8 = False
    else:
        t_u8 = t.clamp(0, 255).to(dtype=torch.uint8)
        is_u8 = True

    if is_u8:
        if (t_u8.size(1), t_u8.size(2)) != (target_h, target_w):
            t_u8 = F.interpolate(
                t_u8.unsqueeze(0),
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
                antialias=False,
            ).squeeze(0)
        return t_u8.to(dtype=torch.float32) * (1.0 / 255.0)

    if (f01.size(1), f01.size(2)) != (target_h, target_w):
        f01 = F.interpolate(
            f01.unsqueeze(0),
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
            antialias=False,
        ).squeeze(0)
    return f01.clamp(0.0, 1.0)


_OPENPI_WRIST_KEYS: Tuple[str, ...] = (
    "observation/wrist_image",
    "observation/left_wrist_image",
    "observation/wrist_image_left",
    "observation/right_wrist_image",
    "observation/wrist_image_right",
)
_OPENPI_IMAGE_KEYS = frozenset({"observation/image", *_OPENPI_WRIST_KEYS})


_DROID_SHORT_KEY_ALIASES: Dict[str, Tuple[str, ...]] = {
    "exterior_1_left": ("external_cam", "exterior_image_1_left"),
    "exterior_2_left": ("external_2_cam", "exterior_2_cam", "exterior_image_2_left"),
    "wrist_left": ("wrist_cam", "wrist_image_left", "left_wrist_image"),
    "wrist_right": ("right_wrist_cam", "wrist_image_right", "right_wrist_image"),
}


def _camera_key_candidates(ck: str, *, in_sub: bool) -> Tuple[str, ...]:
    short_ck = ck.split(".")[-1].split("/")[-1]
    aliases = _DROID_SHORT_KEY_ALIASES.get(short_ck, ())
    if in_sub:
        return (ck, short_ck, f"{short_ck}_cam", *aliases)
    prefixed_aliases = tuple(
        pref
        for alias in aliases
        for pref in (alias, f"observation/{alias}", f"observation.images.{alias}")
    )
    return (
        ck,
        f"observation.images.{short_ck}",
        f"observation/{short_ck}",
        short_ck,
        f"{short_ck}_cam",
        *prefixed_aliases,
    )


def _is_image_field_key(key: str, val: Any) -> bool:
    return (
        isinstance(key, str)
        and ("image" in key.lower() or key.endswith("_cam") or key.startswith("video."))
        and "mask" not in key.lower()
        and "history" not in key.lower()
        and val is not None
        and not isinstance(val, (dict, str, bytes, bool))
    )


def _extract_molmoact2_frames(
    obs: Dict[str, Any],
    *,
    camera_keys: Sequence[str] = (),
    allow_image_key_fallback: bool = False,
) -> List[Any]:
    top_img_keys = [k for k, v in obs.items() if _is_image_field_key(k, v)]
    nested_containers = [ck for ck in ("images", "video", "image") if isinstance(obs.get(ck), dict)]
    has_nested = bool(nested_containers)
    if has_nested:
        if top_img_keys:
            raise KeyError(
                f"Ambiguous top-level camera key(s) {top_img_keys} alongside nested container {nested_containers}"
            )
        if len(nested_containers) > 1:
            raise KeyError(f"Ambiguous multiple nested camera containers {nested_containers}")

    raw_images = obs.get("images")
    if raw_images is not None and not isinstance(raw_images, (dict, str, bytes, bool)):
        extra_top = [k for k in top_img_keys if k != "images"]
        if extra_top:
            raise KeyError(f"Ambiguous extra camera key(s) {extra_top} alongside 'images'")
        if isinstance(raw_images, (list, tuple)):
            out: List[Any] = []
            for item in raw_images:
                out.extend(unpack_camera_frames(item))
            return out
        return unpack_camera_frames(raw_images)

    if (
        not has_nested
        and "observation/image" in obs
        and not isinstance(obs["observation/image"], (dict, str, bytes, bool))
        and bool(top_img_keys)
        and all(k in _OPENPI_IMAGE_KEYS for k in top_img_keys)
    ):
        main_frames = unpack_camera_frames(obs["observation/image"])
        wrist_groups = [
            unpack_camera_frames(obs[k])
            for k in _OPENPI_WRIST_KEYS
            if k in obs and obs[k] is not None and not isinstance(obs[k], (dict, str, bytes, bool))
        ]
        if (
            len(camera_keys) == 2
            and len(wrist_groups) == 1
            and "wrist" in camera_keys[0].lower()
            and "wrist" not in camera_keys[1].lower()
        ):
            return [*wrist_groups[0], *main_frames]
        out = list(main_frames)
        for wg in wrist_groups:
            out.extend(wg)
        return out

    is_zero_indexed_top = (
        not has_nested
        and bool(top_img_keys)
        and all(_EXPLICIT_IMAGE_KEY_RE.match(k) is not None for k in top_img_keys)
        and any(int(_EXPLICIT_IMAGE_KEY_RE.match(k).group(1)) == 0 for k in top_img_keys)  # type: ignore[union-attr]
        and not any(ck.split(".")[-1].split("/")[-1] in ("image0", "image_0") for ck in camera_keys)
    )
    if camera_keys and not is_zero_indexed_top:
        src_d: Dict[str, Any] = obs
        in_sub = False
        for container_key in ("images", "video", "image"):
            sub = obs.get(container_key)
            if isinstance(sub, dict):
                src_d = sub
                in_sub = True
                break
        avail_keys = (
            [
                k
                for k, v in src_d.items()
                if isinstance(k, str) and v is not None and not isinstance(v, (dict, str, bytes, bool))
            ]
            if in_sub
            else list(top_img_keys)
        )
        matched: set[str] = set()
        declared: List[Any] = []
        for ck in camera_keys:
            cands = _camera_key_candidates(ck, in_sub=in_sub)
            for cand in cands:
                if cand in src_d and cand not in matched and src_d[cand] is not None:
                    val = src_d[cand]
                    if not isinstance(val, (dict, str, bytes, bool)):
                        matched.add(cand)
                        declared.extend(unpack_camera_frames(val))
                        break
        unmatched = [k for k in avail_keys if k not in matched]
        if declared:
            if unmatched:
                raise KeyError(
                    f"Unrecognized camera key(s) {unmatched} in observation (expected subset of {list(camera_keys)})"
                )
            return declared
        is_pure_numbered = (
            not in_sub
            and bool(top_img_keys)
            and all(_EXPLICIT_IMAGE_KEY_RE.match(k) is not None for k in top_img_keys)
        )
        if avail_keys and not is_pure_numbered:
            if allow_image_key_fallback:
                fb_keys = sorted(
                    k for k in avail_keys if k.startswith(("observation.images.", "observation/images/"))
                )
                if fb_keys and len(fb_keys) == len(avail_keys):
                    out_fb: List[Any] = []
                    for k in fb_keys:
                        out_fb.extend(unpack_camera_frames(src_d[k]))
                    return out_fb
            raise KeyError(
                f"Observation camera key(s) {avail_keys} did not match configured camera_keys {list(camera_keys)}"
            )

    numbered: List[Tuple[int, str]] = []
    for k in top_img_keys:
        m = _EXPLICIT_IMAGE_KEY_RE.match(k)
        if m is not None:
            numbered.append((int(m.group(1)), k))
    if numbered and not has_nested:
        numbered_names = {k for _idx, k in numbered}
        extra_top = [k for k in top_img_keys if k not in numbered_names]
        if extra_top == ["image"] and all(idx >= 1 for idx, _k in numbered):
            numbered.append((0, "image"))
            extra_top = []
        if extra_top:
            raise KeyError(f"Ambiguous extra camera key(s) {extra_top} alongside numbered {sorted(numbered_names)}")
        seen_idx = [idx for idx, _k in numbered]
        if len(seen_idx) != len(set(seen_idx)):
            raise KeyError(f"Duplicate numbered camera index in {sorted(top_img_keys)}")
        numbered.sort(key=lambda pair: pair[0])
        out = []
        for _idx, k in numbered:
            out.extend(unpack_camera_frames(obs[k]))
        return out

    for container_key in ("images", "video", "image"):
        sub = obs.get(container_key)
        if isinstance(sub, dict):
            out = []
            for k in sorted(sub):
                if sub[k] is not None and not isinstance(sub[k], (dict, str, bytes, bool)):
                    out.extend(unpack_camera_frames(sub[k]))
            return out

    out = []
    for k in sorted(top_img_keys):
        out.extend(unpack_camera_frames(obs[k]))
    return out


class MolmoAct2Processor(PolicyProcessor):
    """Observation resizer, ``norm_stats.json`` state discretizer, and action unnormalizer for MolmoAct2."""

    discrete_state_input: bool = True
    slow_state_input: bool = True

    def __init__(
        self,
        config: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
    ) -> None:
        if discrete_state_override is False:
            raise ValueError("MolmoAct2 requires discrete state prompt tokenization (cannot disable --discrete-state)")
        hf_cfg, resolved_dir, wrapper_meta = resolve_molmoact2_checkpoint(config, ckpt_dir)
        self.ckpt_dir = resolved_dir if resolved_dir is not None else ckpt_dir
        eff_tag = embodiment_tag or wrapper_meta.get("norm_tag") or hf_cfg.get("norm_tag")
        self.cfg = MolmoAct2Config.from_dict(
            hf_cfg,
            checkpoint_dir=self.ckpt_dir,
            embodiment_tag=str(eff_tag) if eff_tag is not None else None,
            wrapper_meta=wrapper_meta,
        )
        self.stats = MolmoAct2RobotStats.from_checkpoint(self.ckpt_dir, hf_cfg, wrapper_meta=wrapper_meta)
        if self.stats is None:
            fname = str(hf_cfg.get("norm_stats_filename", "norm_stats.json"))
            raise FileNotFoundError(
                f"MolmoAct2 checkpoint {self.ckpt_dir} is missing required normalization statistics file {fname!r}"
            )
        self.norm_tag = self.cfg.norm_tag
        self.embodiment_tag = self.norm_tag
        cam_keys = self.stats.get_camera_keys(self.norm_tag)
        wrap_img_keys = wrapper_meta.get("image_keys")
        if (
            not cam_keys
            and isinstance(wrap_img_keys, Sequence)
            and not isinstance(wrap_img_keys, (str, bytes))
            and wrap_img_keys
        ):
            cam_keys = tuple(str(x) for x in wrap_img_keys)
        self.camera_keys = cam_keys
        self.allow_image_key_fallback = bool(
            self.stats.get_allow_image_key_fallback(self.norm_tag)
            or wrapper_meta.get("allow_image_key_fallback", False)
        )
        self.out_action_dim = self.cfg.action_dim
        n_act = wrapper_meta.get("n_action_steps")
        if n_act is None:
            n_act = self.stats.get_positive_int(self.norm_tag, "n_action_steps")
        avail_horizon = self.cfg.chunk_size - (self.cfg.n_obs_steps - 1)
        self.max_action_horizon = avail_horizon
        self.default_action_horizon = int(n_act) if n_act is not None else avail_horizon
        if not (1 <= self.default_action_horizon <= self.max_action_horizon):
            raise ValueError(
                f"n_action_steps ({self.default_action_horizon}) must be in [1, {self.max_action_horizon}] "
                f"for chunk_size={self.cfg.chunk_size}, n_obs_steps={self.cfg.n_obs_steps}"
            )
        self.supports_stepwise_postprocess = self.cfg.n_obs_steps == 1
        self.expected_num_cameras = None
        self._tokenizer: Any = None

    @classmethod
    def validate_checkpoint_dir(cls, config: Dict[str, Any], ckpt_dir: Path) -> bool:
        fname = str(config.get("norm_stats_filename", "norm_stats.json"))
        if "checkpoint_path" in config and "text_config" not in config:
            if (ckpt_dir / fname).is_file():
                return True
            pre_p = ckpt_dir / "policy_preprocessor.json"
            post_p = ckpt_dir / "policy_postprocessor.json"
            if not (pre_p.is_file() and post_p.is_file()):
                return False
            for jp in (pre_p, post_p):
                try:
                    doc = json.loads(jp.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    return False
                steps = doc.get("steps") if isinstance(doc, dict) else None
                if not isinstance(steps, list):
                    return False
                for st in steps:
                    sf = st.get("state_file") if isinstance(st, dict) else None
                    if sf and not (ckpt_dir / str(sf)).is_file():
                        return False
            return True
        return (ckpt_dir / fname).is_file() and (ckpt_dir / "tokenizer.json").is_file()

    @classmethod
    def from_checkpoint(
        cls,
        config: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
    ) -> "MolmoAct2Processor":
        return cls(
            config,
            ckpt_dir,
            discrete_state_override=discrete_state_override,
            embodiment_tag=embodiment_tag,
        )

    def model_init_kwargs(self) -> Dict[str, Any]:
        if self.norm_tag is not None:
            return {"embodiment_tag": self.norm_tag}
        return {}

    def prompt_capacity_for(self, instruction: str) -> int:
        if self._tokenizer is None:
            ckpt = None if self.cfg.tokenizer_override else self.ckpt_dir
            self._tokenizer = load_hf_tokenizer(self.cfg.tokenizer_repo, checkpoint_dir=ckpt)
        zero_state = torch.zeros(self.cfg.state_dim * self.cfg.n_obs_steps, dtype=torch.float32)
        text_only = build_molmoact2_robot_prompt(
            task=instruction,
            norm_state=zero_state,
            num_images=0,
            image_token_str="",
            setup_type=self.cfg.setup_type,
            control_mode=self.cfg.control_mode,
            num_state_tokens=self.cfg.num_state_tokens,
            add_setup_tokens=self.cfg.add_setup_tokens,
            add_control_tokens=self.cfg.add_control_tokens,
            normalize_language=self.cfg.normalize_language,
        )
        needed = len(self._tokenizer.encode(text_only, add_special_tokens=False).ids) + 16
        return max(int(self.cfg.prompt_len), needed)

    def preprocess_observation(
        self,
        obs: Dict[str, Any],
        *,
        slow_obs_shape: Tuple[int, ...],
        fast_obs_shape: Tuple[int, ...] = (),
        fast_obs_is_noise: bool = True,
    ) -> ProcessedObservation:
        del fast_obs_is_noise
        req_tag = obs.get("norm_tag") or obs.get("tag")
        eff_tag = self.norm_tag
        if req_tag is not None and self.stats is not None:
            resolved_req = self.stats.resolve_tag(str(req_tag))
            if self.norm_tag is not None and resolved_req != self.norm_tag:
                raise ValueError(
                    f"Request norm_tag={resolved_req!r} does not match engine norm_tag={self.norm_tag!r}"
                )
            eff_tag = resolved_req

        slow_obs: Optional[torch.Tensor] = None
        if slow_obs_shape:
            raw_s = obs.get("slow_obs")
            if raw_s is not None:
                if isinstance(raw_s, torch.Tensor):
                    t_s = raw_s.detach().cpu().clone()
                else:
                    import numpy as np

                    arr_s = np.asarray(raw_s)
                    if arr_s.dtype == np.object_:
                        raise TypeError(f"Unsupported slow_obs element type: {type(raw_s).__name__}")
                    t_s = torch.from_numpy(arr_s.copy())
                if not (t_s.is_floating_point() or t_s.dtype == torch.uint8):
                    raise TypeError(f"Expected floating-point or uint8 slow_obs, got {t_s.dtype}")
                if tuple(t_s.shape) != tuple(slow_obs_shape):
                    raise ValueError(f"Expected slow_obs of shape {slow_obs_shape}, got {tuple(t_s.shape)}")
                slow_obs = t_s if t_s.dtype == torch.uint8 else t_s.to(dtype=torch.float32)
            else:
                if len(slow_obs_shape) != 4 or slow_obs_shape[1] != 3:
                    raise ValueError(f"Expected 4D RGB slow_obs_shape (V, 3, H, W), got {slow_obs_shape}")
                max_views, _c, target_h, target_w = slow_obs_shape
                frames = _extract_molmoact2_frames(
                    obs,
                    camera_keys=self.camera_keys,
                    allow_image_key_fallback=self.allow_image_key_fallback,
                )
                if frames:
                    if len(frames) > max_views:
                        raise ValueError(
                            f"Received {len(frames)} camera views, exceeding MolmoAct2 configured num_cameras={max_views}"
                        )
                    views = [resize_molmoact2_view_uint8_grid(f, target_h, target_w) for f in frames]
                    if len(views) < max_views:
                        pad = torch.full(
                            (max_views - len(views), 3, target_h, target_w), -1.0, dtype=torch.float32
                        )
                        slow_obs = torch.cat([torch.stack(views, dim=0), pad], dim=0)
                    else:
                        slow_obs = torch.stack(views, dim=0)

        raw_st = None
        for st_key in ("observation.state", "observation/state", "state", "states"):
            if st_key in obs and obs[st_key] is not None:
                raw_st = obs[st_key]
                break
        if raw_st is None:
            raise ValueError("MolmoAct2 observation requires robot state ('observation.state' or 'state')")

        if isinstance(raw_st, torch.Tensor):
            st_t = raw_st.detach().cpu().to(dtype=torch.float32)
        else:
            import numpy as np

            st_t = torch.from_numpy(np.asarray(raw_st, dtype=np.float32).copy())
        while st_t.ndim > 2 and st_t.shape[0] == 1:
            st_t = st_t[0]
        if st_t.ndim == 2:
            if self.cfg.n_obs_steps == 1:
                st_t = st_t[-1]
            elif st_t.shape[0] > self.cfg.n_obs_steps:
                st_t = st_t[-self.cfg.n_obs_steps :]
        elif st_t.ndim > 2:
            raise ValueError(
                f"Expected 1D or 2D robot state (got shape {tuple(st_t.shape)}) for n_obs_steps={self.cfg.n_obs_steps}"
            )
        norm_t = self.stats.normalize_state(st_t, eff_tag) if self.stats is not None else st_t
        norm_state = _to_float32_1d_tensor(norm_t)

        fast_obs = _extract_direct_fast_obs(obs, fast_obs_shape)
        prompt: Optional[str] = None
        for p_key in ("task", "instruction", "language_instruction", "prompt", "question"):
            if p_key in obs and obs[p_key] is not None:
                prompt = unwrap_prompt_str(obs[p_key])
                break

        return ProcessedObservation(
            slow_obs=slow_obs,
            norm_state=norm_state,
            fast_obs=fast_obs,
            prompt=prompt,
            context={},
        )

    def postprocess_actions(
        self,
        chunk: torch.Tensor,
        *,
        horizon: Optional[int] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        del context
        out = chunk.detach().cpu().to(dtype=torch.float32)
        squeeze_batch = False
        if out.ndim == 2:
            out = out.unsqueeze(0)
            squeeze_batch = True
        out = out[..., : self.cfg.action_dim]
        eff_h = self.default_action_horizon if horizon is None else int(horizon)
        if eff_h is not None:
            start = max(0, int(self.cfg.n_obs_steps) - 1)
            end = start + int(eff_h)
            if end > out.size(1):
                raise ValueError(
                    f"Requested n_action_steps={eff_h} from start={start} exceeds MolmoAct2 chunk horizon {out.size(1)}"
                )
            out = out[:, start:end, :]
        if self.stats is not None and self.norm_tag is not None:
            out = self.stats.unnormalize_action(out, self.norm_tag)
        return out[0] if squeeze_batch else out
