"""Configuration, inference spec, pure-PyTorch SO(3) conversions, and qk01/qk99 stats for Kyutai Reki."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from safetensors import safe_open
import torch

from ..base import validate_fast_precision

_QWEN3_5_PAD_ID = 248044
_QWEN3_5_IM_START_ID = 248045
_QWEN3_5_IM_END_ID = 248046
_QWEN3_5_VISION_START_ID = 248053
_QWEN3_5_VISION_END_ID = 248054
_QWEN3_5_IMAGE_PAD_ID = 248056

CAMERA_ROLE_TOKEN_IDS: Dict[str, int] = {
    "overhead": 248080,
    "side": 248081,
    "wrist_left": 248082,
    "wrist_right": 248083,
}

CANONICAL_INDEX_TO_ROLE: Tuple[Optional[str], ...] = (
    "overhead",
    "wrist_left",
    "wrist_right",
    "side",
    "side",
    "side",
    None,
)

# Dataset-specific normalized gripper sign flips from reki.data.robotics.registry.DATASETS
DATASET_GRIPPER_FLIPS: Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {
    "bc_z": ((7,), ()),
    "fractal20220817_data": ((7,), ()),
    "berkeley_rpt_delta": ((7,), (6,)),
    "droid": ((7,), (7,)),
    "robomind_franka_1rgb": ((7,), (7,)),
    "robomind_franka_3rgb": ((7,), (7,)),
    "robomind_ur_1rgb": ((6,), (6,)),
    "robomind_franka_fr3_dual": ((7, 15), (7, 15)),
    "robomind_agilex_3rgb": ((6, 13), (6, 13)),
    "galaxea": ((15, 16), (12, 13)),
    "libero": ((), (6,)),
    "rdt": ((6, 13), (6, 13)),
    "robocoin_agilex_14": ((6, 13), (6, 13)),
    "robocoin_r1lite": ((15, 16), (6, 13)),
    "groot_panda_gripper": ((7, 15), (6, 13)),
}


def _find_reki_train_config_yaml(path: Optional[Path]) -> Optional[Path]:
    if path is None:
        return None
    direct = Path(path) / "train_config.yaml"
    if direct.is_file():
        return direct
    parent = Path(path).parent / "train_config.yaml"
    if parent.is_file():
        return parent
    return None


def detect_reki_raw_checkpoint(path: Path) -> bool:
    """Detects a raw Reki training checkpoint directory (``train_config.yaml`` without ``config.json``)."""
    return (
        not (path / "config.json").is_file()
        and _find_reki_train_config_yaml(path) is not None
        and ((path / "model.safetensors").is_file() or (path / "model.safetensors.index.json").is_file())
    )


def convert_reki_raw_checkpoint(src_dir: Path, cache_root: Path) -> Path:
    """Materializes a lightweight symlinked checkpoint view adding ``config.json`` for raw Reki directories."""
    import hashlib
    import os
    import yaml

    yaml_p = _find_reki_train_config_yaml(src_dir)
    if yaml_p is None:
        raise FileNotFoundError(f"Missing train_config.yaml in {src_dir} (or parent)")
    yaml_text = yaml_p.read_text(encoding="utf-8")
    digest = hashlib.sha256(f"{src_dir.resolve()}\0{yaml_text}".encode("utf-8")).hexdigest()[:16]
    dst_dir = cache_root / "converted_reki" / f"{src_dir.name}-{digest}"
    if (dst_dir / "config.json").is_file() and (
        (dst_dir / "model.safetensors").exists() or (dst_dir / "model.safetensors.index.json").exists()
    ):
        return dst_dir

    dst_dir.mkdir(parents=True, exist_ok=True)
    parsed = yaml.safe_load(yaml_text)
    cfg_payload: Dict[str, Any] = dict(parsed) if isinstance(parsed, Mapping) else {}
    cfg_payload["type"] = "reki"
    (dst_dir / "config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
    if not (src_dir / "train_config.yaml").is_file():
        link_yaml = dst_dir / "train_config.yaml"
        if not link_yaml.exists() and not link_yaml.is_symlink():
            os.symlink(yaml_p.resolve(), link_yaml)

    for item in src_dir.iterdir():
        if item.name in ("config.json", "model.safetensors", "ema.safetensors"):
            continue
        link_p = dst_dir / item.name
        if not link_p.exists() and not link_p.is_symlink():
            os.symlink(item.resolve(), link_p)

    src_model = src_dir / "model.safetensors"
    src_ema = src_dir / "ema.safetensors"
    dst_model = dst_dir / "model.safetensors"
    if src_model.is_file() and src_ema.is_file():
        from safetensors import safe_open
        from safetensors.torch import load_file, save_file

        with safe_open(str(src_model), framework="pt", device="cpu") as f_src:
            src_metadata = f_src.metadata()
            merged_sd = {k: f_src.get_tensor(k) for k in f_src.keys()}
        ema_sd = load_file(str(src_ema))
        for k, v in ema_sd.items():
            if k in merged_sd:
                merged_sd[k] = v.to(dtype=merged_sd[k].dtype)
        save_file(merged_sd, str(dst_model), metadata=src_metadata)
    elif src_model.exists():
        os.symlink(src_model.resolve(), dst_model)
    return dst_dir


def is_reki_config(config: Dict[str, Any], ckpt_dir: Optional[Path] = None) -> bool:
    if config.get("type") == "reki" or config.get("model_type") == "reki":
        return True
    if "vlm_model_id" in config and "action_expert_hidden_size" in config:
        return True
    if ckpt_dir is not None and (ckpt_dir / "reki_inference.json").is_file():
        return True
    return False


def role_token_id_for_camera_index(idx: int) -> Optional[int]:
    if not (0 <= idx < len(CANONICAL_INDEX_TO_ROLE)):
        raise ValueError(f"Reki canonical camera index {idx} out of range [0, {len(CANONICAL_INDEX_TO_ROLE)})")
    role = CANONICAL_INDEX_TO_ROLE[idx]
    return CAMERA_ROLE_TOKEN_IDS[role] if role is not None else None


def normalize_reki_task(task: str) -> str:
    s = str(task).strip()
    if not s:
        return s
    s = s[0].upper() + s[1:]
    if not s.endswith((".", "!", "?")):
        s += "."
    return s


def clean_reki_task_text(task_text: str) -> str:
    return str(task_text).strip().replace("_", " ").replace("\n", " ")


def format_reki_prompt_text(
    task: str,
    *,
    prompt_verbosity: int,
    robot_type: Optional[str] = None,
    fps: Optional[float] = None,
    control_mode: Optional[str] = None,
    speed_bin: Optional[int] = None,
) -> str:
    """Formats the user-turn instruction matching ``reki.inference.features.build_inference_sample``."""
    norm_task = normalize_reki_task(task)
    if int(prompt_verbosity) == 1:
        if not robot_type or fps is None:
            raise ValueError(
                f"Reki prompt_verbosity=1 requires robot_type and fps, got ({robot_type!r}, {fps!r})"
            )
        lines = [
            f"embodiment: {robot_type}",
            f"instruction: {clean_reki_task_text(norm_task)}",
        ]
        if speed_bin is not None:
            lines.append(f"speed: {int(speed_bin)}")
        lines.append(f"fps: {round(float(fps))}")
        if control_mode:
            lines.append(f"control mode: {control_mode}")
        return "\n".join(lines) + "\n"
    return clean_reki_task_text(norm_task)


def reki_smart_resize(
    height: int,
    width: int,
    *,
    factor: int = 32,
    min_pixels: int = 65536,
    max_pixels: int = 200704,
) -> Tuple[int, int]:
    if height <= 0 or width <= 0:
        raise ValueError(f"Camera height and width must be positive, got ({height}, {width})")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / float(max_pixels))
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / float(height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def rotvec_to_euler_xyz(rotvec: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch float64 axis-angle rotvec ``[..., 3]`` -> extrinsic ``xyz`` Euler angles (radians)."""
    orig_shape = rotvec.shape
    v = rotvec.to(dtype=torch.float64).reshape(-1, 3)
    theta = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
    theta2 = theta * theta
    small = theta < 1e-8
    sin_t_over_t = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta.clamp_min(1e-12))
    one_minus_cos_over_t2 = torch.where(
        small,
        0.5 - theta2 / 24.0,
        (1.0 - torch.cos(theta)) / theta2.clamp_min(1e-24),
    )

    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    zero = torch.zeros_like(vx)
    k_mat = torch.stack(
        [
            torch.stack([zero, -vz, vy], dim=-1),
            torch.stack([vz, zero, -vx], dim=-1),
            torch.stack([-vy, vx, zero], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, dtype=torch.float64, device=v.device).unsqueeze(0)
    r_mat = (
        eye
        + sin_t_over_t.unsqueeze(-1) * k_mat
        + one_minus_cos_over_t2.unsqueeze(-1) * (k_mat @ k_mat)
    )

    sin_b = (-r_mat[:, 2, 0]).clamp(-1.0, 1.0)
    b = torch.asin(sin_b)
    cos_b = torch.cos(b)
    singular = cos_b.abs() <= 1e-7

    a_reg = torch.atan2(r_mat[:, 2, 1], r_mat[:, 2, 2])
    c_reg = torch.atan2(r_mat[:, 1, 0], r_mat[:, 0, 0])
    a_sing = torch.atan2(-r_mat[:, 1, 2], r_mat[:, 1, 1])
    c_sing = torch.zeros_like(b)

    euler = torch.stack(
        [
            torch.where(singular, a_sing, a_reg),
            b,
            torch.where(singular, c_sing, c_reg),
        ],
        dim=-1,
    )
    return euler.reshape(orig_shape).to(dtype=rotvec.dtype)


def euler_xyz_to_rotvec(euler: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch float64 extrinsic ``xyz`` Euler angles ``[..., 3]`` -> axis-angle rotvec."""
    orig_shape = euler.shape
    e = euler.to(dtype=torch.float64).reshape(-1, 3)
    ca, cb, cc = torch.cos(e[:, 0]), torch.cos(e[:, 1]), torch.cos(e[:, 2])
    sa, sb, sc = torch.sin(e[:, 0]), torch.sin(e[:, 1]), torch.sin(e[:, 2])

    r00 = cc * cb
    r01 = cc * sb * sa - sc * ca
    r02 = cc * sb * ca + sc * sa
    r10 = sc * cb
    r11 = sc * sb * sa + cc * ca
    r12 = sc * sb * ca - cc * sa
    r20 = -sb
    r21 = cb * sa
    r22 = cb * ca

    # Shepperd's 4-branch orthogonal matrix -> unit quaternion (w >= 0) avoiding pi singularity
    t0 = 1.0 + r00 + r11 + r22
    t1 = 1.0 + r00 - r11 - r22
    t2 = 1.0 - r00 + r11 - r22
    t3 = 1.0 - r00 - r11 + r22
    t_all = torch.stack([t0, t1, t2, t3], dim=-1)
    best = t_all.argmax(dim=-1)

    s0 = 0.5 / torch.sqrt(t0.clamp_min(1e-24))
    q0 = torch.stack([0.25 / s0, (r21 - r12) * s0, (r02 - r20) * s0, (r10 - r01) * s0], dim=-1)

    s1 = 0.5 / torch.sqrt(t1.clamp_min(1e-24))
    q1 = torch.stack([(r21 - r12) * s1, 0.25 / s1, (r01 + r10) * s1, (r02 + r20) * s1], dim=-1)

    s2 = 0.5 / torch.sqrt(t2.clamp_min(1e-24))
    q2 = torch.stack([(r02 - r20) * s2, (r01 + r10) * s2, 0.25 / s2, (r12 + r21) * s2], dim=-1)

    s3 = 0.5 / torch.sqrt(t3.clamp_min(1e-24))
    q3 = torch.stack([(r10 - r01) * s3, (r02 + r20) * s3, (r12 + r21) * s3, 0.25 / s3], dim=-1)

    q_candidates = torch.stack([q0, q1, q2, q3], dim=1)
    q = q_candidates[torch.arange(e.size(0), device=e.device), best]
    q = torch.where(q[:, :1] < 0.0, -q, q)

    w = q[:, :1]
    xyz = q[:, 1:]
    sin_half = torch.linalg.vector_norm(xyz, dim=-1, keepdim=True)
    theta = 2.0 * torch.atan2(sin_half, w)
    scale = torch.where(sin_half < 1e-12, torch.full_like(sin_half, 2.0), theta / sin_half.clamp_min(1e-24))
    return (xyz * scale).reshape(orig_shape).to(dtype=euler.dtype)


@dataclass(frozen=True)
class RekiInferenceSpec:
    """Parsed ``reki_inference.json`` deployment metadata."""

    dataset: str = "libero"
    benchmark: Optional[str] = None
    embodiment: str = "single_arm_ee_euler"
    robot_type: str = "franka"
    control_mode: str = "delta end-effector"
    prompt_fps: float = 10.0
    chunk_size: int = 10
    n_action_steps: int = 10
    camera_keys: Tuple[str, ...] = ("camera_top", "camera_wrist_left")
    camera_indices: Optional[Tuple[int, ...]] = None
    state_dim: int = 8
    state_slice: Optional[Tuple[Optional[int], ...]] = None
    state_euler_blocks: Tuple[Tuple[int, int], ...] = ()
    state_recenter_roll: bool = False
    action_dim: int = 7
    euler_rot_dims: Optional[Tuple[int, int]] = None
    per_task_stats: bool = False
    stats_keys: Tuple[str, ...] = ("shared",)
    gripper_flip_state: Tuple[int, ...] = ()
    gripper_flip_action: Tuple[int, ...] = ()

    @property
    def model_state_dim(self) -> int:
        return len(self.state_slice) if self.state_slice is not None else self.state_dim

    @property
    def resolved_camera_indices(self) -> Tuple[int, ...]:
        if self.camera_indices is not None:
            return self.camera_indices
        return tuple(range(len(self.camera_keys)))

    @classmethod
    def from_checkpoint(cls, ckpt_dir: Optional[Path]) -> Optional["RekiInferenceSpec"]:
        if ckpt_dir is None:
            return None
        spec_p = ckpt_dir / "reki_inference.json"
        if not spec_p.is_file():
            return None
        raw = json.loads(spec_p.read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"Malformed Reki inference spec in {spec_p}")
        ds_name = str(raw["dataset"])
        flip_st, flip_act = DATASET_GRIPPER_FLIPS.get(ds_name, ((), ()))
        if "gripper_flip_state" in raw and raw["gripper_flip_state"] is not None:
            flip_st = tuple(int(i) for i in raw["gripper_flip_state"])
        if "gripper_flip_action" in raw and raw["gripper_flip_action"] is not None:
            flip_act = tuple(int(i) for i in raw["gripper_flip_action"])

        raw_slice = raw.get("state_slice")
        st_slice = (
            tuple(None if v is None else int(v) for v in raw_slice)
            if isinstance(raw_slice, Sequence)
            else None
        )
        raw_blocks = raw.get("state_euler_blocks") or ()
        st_blocks = tuple((int(b[0]), int(b[1])) for b in raw_blocks)
        raw_erot = raw.get("euler_rot_dims")
        erot = (int(raw_erot[0]), int(raw_erot[1])) if isinstance(raw_erot, Sequence) and len(raw_erot) == 2 else None
        raw_cidx = raw.get("camera_indices")
        cidx = tuple(int(c) for c in raw_cidx) if isinstance(raw_cidx, Sequence) else None

        return cls(
            dataset=ds_name,
            benchmark=str(raw["benchmark"]) if raw.get("benchmark") is not None else None,
            embodiment=str(raw["embodiment"]),
            robot_type=str(raw["robot_type"]),
            control_mode=str(raw["control_mode"]),
            prompt_fps=float(raw["prompt_fps"]),
            chunk_size=int(raw["chunk_size"]),
            n_action_steps=int(raw["n_action_steps"]),
            camera_keys=tuple(str(k) for k in raw["camera_keys"]),
            camera_indices=cidx,
            state_dim=int(raw["state_dim"]),
            state_slice=st_slice,
            state_euler_blocks=st_blocks,
            state_recenter_roll=bool(raw.get("state_recenter_roll", False)),
            action_dim=int(raw["action_dim"]),
            euler_rot_dims=erot,
            per_task_stats=bool(raw.get("per_task_stats", False)),
            stats_keys=tuple(str(k) for k in raw.get("stats_keys", ("shared",))),
            gripper_flip_state=flip_st,
            gripper_flip_action=flip_act,
        )


class RekiStatsStore:
    """Loads ``reki_stats.safetensors`` and performs ``qk01/qk99`` state/action normalization."""

    def __init__(self, spec: RekiInferenceSpec, stats_by_key: Dict[str, Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]]) -> None:
        self.spec = spec
        self.stats_by_key = stats_by_key

    @classmethod
    def from_checkpoint(cls, ckpt_dir: Path, spec: RekiInferenceSpec) -> "RekiStatsStore":
        stats_p = ckpt_dir / "reki_stats.safetensors"
        if not stats_p.is_file():
            raise FileNotFoundError(f"Reki checkpoint {ckpt_dir} is missing required reki_stats.safetensors")
        flat: Dict[str, torch.Tensor] = {}
        with safe_open(str(stats_p), framework="pt", device="cpu") as f:
            for k in f.keys():
                flat[k] = f.get_tensor(k).to(dtype=torch.float32)

        if spec.per_task_stats == (list(spec.stats_keys) == ["shared"]):
            raise ValueError(
                f"Reki spec per_task_stats={spec.per_task_stats} contradicts stats_keys={spec.stats_keys}"
            )
        parsed: Dict[str, Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]] = {}
        for key in spec.stats_keys:
            st_d: Dict[str, torch.Tensor] = {}
            ac_d: Dict[str, torch.Tensor] = {}
            for name, tensor in flat.items():
                k_part, part, stat_name = name.rsplit("/", 2)
                if k_part == key:
                    if part == "state":
                        st_d[stat_name] = tensor
                    elif part == "action":
                        ac_d[stat_name] = tensor
            if "qk01" not in st_d or "qk99" not in st_d or "qk01" not in ac_d or "qk99" not in ac_d:
                raise KeyError(f"Reki stats for {key!r} in {stats_p} are missing qk01/qk99 quantile bands")
            parsed[key] = (st_d, ac_d)
        return cls(spec, parsed)

    def select(self, stats_key: Optional[str] = None) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        if not self.spec.per_task_stats:
            if stats_key is not None:
                raise ValueError(f"Checkpoint uses shared stats; do not pass stats_key={stats_key!r}")
            return self.stats_by_key["shared"]
        if stats_key is None:
            raise ValueError(f"Checkpoint requires stats_key in {sorted(self.stats_by_key)[:5]}")
        if stats_key not in self.stats_by_key:
            raise KeyError(f"Unknown Reki stats_key={stats_key!r}; expected one of {sorted(self.stats_by_key)[:5]}")
        return self.stats_by_key[stats_key]

    def transform_and_normalize_state(
        self,
        raw_state: torch.Tensor,
        *,
        stats_key: Optional[str] = None,
    ) -> torch.Tensor:
        x = raw_state.to(dtype=torch.float32).flatten()
        if x.numel() != self.spec.state_dim:
            raise ValueError(f"Reki expected raw state width {self.spec.state_dim}, got {x.numel()}")
        if not torch.isfinite(x).all():
            raise ValueError("Reki state contains non-finite values")

        if self.spec.state_slice is not None:
            gathered = torch.zeros((len(self.spec.state_slice),), dtype=torch.float32, device=x.device)
            for dst_i, src_i in enumerate(self.spec.state_slice):
                if src_i is not None:
                    gathered[dst_i] = x[src_i]
            x = gathered
        if self.spec.state_euler_blocks:
            x = x.clone()
            for lo, hi in self.spec.state_euler_blocks:
                x[lo:hi] = rotvec_to_euler_xyz(x[lo:hi])
                if self.spec.state_recenter_roll:
                    x[lo] = torch.remainder(x[lo], 2.0 * math.pi) - math.pi

        st_stats, _ = self.select(stats_key)
        q01 = st_stats["qk01"].to(device=x.device, dtype=torch.float32)
        q99 = st_stats["qk99"].to(device=x.device, dtype=torch.float32)
        denom = q99 - q01
        denom = torch.where(denom.abs() < 1e-8, torch.ones_like(denom), denom)
        out = (2.0 * (x - q01) / denom - 1.0).clamp(-1.0, 1.0)
        for idx in self.spec.gripper_flip_state:
            if idx < out.numel():
                out[idx] = -out[idx]
        return out

    def decode_actions(
        self,
        action_norm: torch.Tensor,
        *,
        stats_key: Optional[str] = None,
    ) -> torch.Tensor:
        act = action_norm[..., : self.spec.action_dim].to(dtype=torch.float32).clone()
        for idx in self.spec.gripper_flip_action:
            if idx < act.size(-1):
                act[..., idx] = -act[..., idx]
        _, ac_stats = self.select(stats_key)
        q01 = ac_stats["qk01"].to(device=act.device, dtype=torch.float32)
        q99 = ac_stats["qk99"].to(device=act.device, dtype=torch.float32)
        centered = (act.clamp(-1.0, 1.0) + 1.0) * 0.5
        out = centered * (q99 - q01) + q01
        if self.spec.euler_rot_dims is not None:
            lo, hi = self.spec.euler_rot_dims
            out[..., lo:hi] = euler_xyz_to_rotvec(out[..., lo:hi])
        return out


@dataclass(frozen=True)
class RekiConfig:
    """Architecture and static CUDA-Graph layout for Kyutai Reki (Qwen3.5 + Register ActionExpert)."""

    # Vision Tower (Qwen3.5 folded temporal_patch_size=1)
    vision_width: int = 1024
    vision_mlp_dim: int = 4096
    vision_layers: int = 24
    vision_heads: int = 16
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 1
    num_vision_pos_embeds: int = 2304
    camera_resolutions: Tuple[Tuple[int, int], ...] = ((256, 256), (256, 256))
    min_pixels: int = 65536
    max_pixels: int = 200704

    # Qwen3.5 Language Backbone
    vlm_hidden_size: int = 2048
    vlm_intermediate_size: int = 6144
    num_layers: int = 24
    vlm_num_heads: int = 8
    vlm_num_kv_heads: int = 2
    vlm_head_dim: int = 256
    linear_num_k_heads: int = 16
    linear_num_v_heads: int = 16
    linear_head_k_dim: int = 128
    linear_head_v_dim: int = 128
    linear_conv_kernel_dim: int = 4
    layer_types: Tuple[str, ...] = (
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ) * 6
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    mrope_section: Tuple[int, int, int] = (11, 11, 10)
    vocab_size: int = 248320
    pad_token_id: int = _QWEN3_5_PAD_ID
    im_start_token_id: int = _QWEN3_5_IM_START_ID
    im_end_token_id: int = _QWEN3_5_IM_END_ID
    vision_start_token_id: int = _QWEN3_5_VISION_START_ID
    vision_end_token_id: int = _QWEN3_5_VISION_END_ID
    image_token_id: int = _QWEN3_5_IMAGE_PAD_ID

    # Reki Action Expert + Register Memory + State MLP Bank
    expert_hidden_size: int = 768
    expert_intermediate_size: int = 3072
    expert_num_layers: int = 10
    expert_num_heads: int = 12
    num_registers: int = 32
    history_k: int = 3
    max_action_dim: int = 32
    action_dim: int = 7
    chunk_size: int = 10
    n_action_steps: int = 10
    num_inference_steps: int = 10
    time_embedding_min_period: float = 4e-3
    time_embedding_max_period: float = 4.0
    state_encoding: str = "adaln"
    state_mlp_embodiments: Tuple[Tuple[str, int], ...] = (("single_arm_ee_euler", 8),)
    active_embodiment: str = "single_arm_ee_euler"
    use_camera_role_tokens: bool = True
    camera_indices: Tuple[int, ...] = (0, 1)
    prompt_verbosity: int = 1
    robot_type: str = "franka"
    control_mode: str = "delta end-effector"
    prompt_fps: float = 10.0
    prompt_len: int = 128
    max_streams: int = 64
    rtc_conditioning_supported: bool = False
    vlm_model_id: str = "Qwen/Qwen3.5-2B"
    fast_precision: str = "bf16"

    def __post_init__(self) -> None:
        validate_fast_precision(self.fast_precision)
        if self.state_encoding not in ("adaln", "none"):
            raise ValueError(f"Reki DuoRT plugin supports state_encoding in ('adaln', 'none'), got {self.state_encoding!r}")
        if self.expert_hidden_size % self.expert_num_heads != 0:
            raise ValueError("expert_hidden_size must be divisible by expert_num_heads")
        rot_dim = int(self.vlm_head_dim * self.partial_rotary_factor)
        exp_head_dim = self.expert_hidden_size // self.expert_num_heads
        if exp_head_dim < rot_dim:
            raise ValueError(f"ActionExpert head_dim ({exp_head_dim}) must be >= VLM rotary_dim ({rot_dim})")
        if self.num_registers < 1:
            raise ValueError(f"num_registers must be >= 1, got {self.num_registers}")
        if self.history_k < 1:
            raise ValueError(f"history_k must be >= 1, got {self.history_k}")
        if not (1 <= self.action_dim <= self.max_action_dim):
            raise ValueError(f"action_dim ({self.action_dim}) must lie in [1, {self.max_action_dim}]")
        if self.chunk_size < 1 or self.n_action_steps < 1 or self.n_action_steps > self.chunk_size:
            raise ValueError(f"Invalid (n_action_steps={self.n_action_steps}, chunk_size={self.chunk_size})")
        if self.num_inference_steps < 1:
            raise ValueError(f"num_inference_steps must be >= 1, got {self.num_inference_steps}")
        if not self.camera_resolutions:
            raise ValueError("camera_resolutions must contain at least one (H, W) entry")
        factor = self.patch_size * self.spatial_merge_size
        for h, w in self.camera_resolutions:
            if h <= 0 or w <= 0 or h % factor != 0 or w % factor != 0:
                raise ValueError(f"Camera resolution {(h, w)} must be positive multiples of {factor}")
        if len(self.camera_indices) != len(self.camera_resolutions):
            raise ValueError("camera_indices length must match camera_resolutions length")
        if self.prompt_len < 8:
            raise ValueError(f"prompt_len must be >= 8, got {self.prompt_len}")
        if not (1 <= self.max_streams <= 16384):
            raise ValueError(f"max_streams ({self.max_streams}) must lie in [1, 16384]")
        if self.state_encoding == "adaln":
            emb_map = dict(self.state_mlp_embodiments)
            if self.active_embodiment not in emb_map:
                raise ValueError(
                    f"active_embodiment={self.active_embodiment!r} not in state_mlp_embodiments {sorted(emb_map)}"
                )

    @property
    def num_cameras(self) -> int:
        return len(self.camera_resolutions)

    @property
    def max_camera_hw(self) -> Tuple[int, int]:
        return (
            max(h for h, _ in self.camera_resolutions),
            max(w for _, w in self.camera_resolutions),
        )

    def camera_grid_hw(self, cam_idx: int) -> Tuple[int, int]:
        factor = self.patch_size * self.spatial_merge_size
        h, w = self.camera_resolutions[cam_idx]
        return h // factor, w // factor

    def camera_merged_tokens(self, cam_idx: int) -> int:
        mh, mw = self.camera_grid_hw(cam_idx)
        return mh * mw

    @property
    def total_vision_tokens(self) -> int:
        return sum(self.camera_merged_tokens(i) for i in range(self.num_cameras))

    @property
    def main_seq_len(self) -> int:
        # user header/footer + per-camera (role? + <|vision_start|> + vis_tokens + <|vision_end|>) + prompt_len
        raw = 8 + self.num_cameras * 3 + self.total_vision_tokens + self.prompt_len
        return ((raw + 63) // 64) * 64

    @property
    def channel_seq_len(self) -> int:
        # main_seq_len VLM output rows + 7 metadata rows (1 mask/meta + 6 base-128 3D MRoPE rows)
        if self.main_seq_len + 8 > self.vlm_hidden_size:
            raise ValueError(
                f"main_seq_len + 8 ({self.main_seq_len + 8}) exceeds vlm_hidden_size ({self.vlm_hidden_size})"
            )
        return self.main_seq_len + 7

    @property
    def model_state_dim(self) -> int:
        if self.state_encoding == "adaln":
            return dict(self.state_mlp_embodiments)[self.active_embodiment]
        return 1

    @property
    def register_capacity(self) -> int:
        return max(1, self.history_k)

    @property
    def expert_head_dim(self) -> int:
        return self.expert_hidden_size // self.expert_num_heads

    @classmethod
    def from_dict(
        cls,
        config: Mapping[str, Any],
        *,
        checkpoint_dir: Optional[Path] = None,
        spec: Optional[RekiInferenceSpec] = None,
        embodiment_tag: Optional[str] = None,
        chunk_size: Optional[int] = None,
        num_cameras: Optional[int] = None,
        camera_resolutions: Optional[Sequence[Tuple[int, int]]] = None,
        image_size: Optional[Union[int, Tuple[int, int]]] = None,
        num_inference_steps: Optional[int] = None,
        prompt_len: Optional[int] = None,
        fast_precision: str = "bf16",
        rtc_conditioning_supported: Optional[bool] = None,
        **overrides: Any,
    ) -> "RekiConfig":
        merged_cfg: Dict[str, Any] = {}
        yaml_p = _find_reki_train_config_yaml(checkpoint_dir)
        if yaml_p is not None:
            import yaml

            yaml_data = yaml.safe_load(yaml_p.read_text(encoding="utf-8"))
            if isinstance(yaml_data, Mapping):
                merged_cfg.update(yaml_data)
        merged_cfg.update(config)
        config = merged_cfg

        inf_spec = spec if spec is not None else RekiInferenceSpec.from_checkpoint(checkpoint_dir)

        raw_embs = config.get("state_mlp_embodiments")
        if isinstance(raw_embs, Mapping) and raw_embs:
            emb_pairs = tuple((str(k), int(v)) for k, v in sorted(raw_embs.items()))
        else:
            default_bank: Dict[str, int] = {
                "airbot_mmk2": 24,
                "agilex": 14,
                "aloha": 14,
                "aloha_mirrored": 14,
                "bimanual_dexterous": 26,
                "bimanual_joint": 16,
                "franka": 8,
                "g2a": 24,
                "gr1": 29,
                "panda_omron": 16,
                "panda_omron_mirrored": 16,
                "r1lite": 17,
                "single_arm_ee_euler": 8,
                "single_arm_ee_euler_mirrored": 8,
                "single_arm_ee_quat": 8,
                "unitree_g1": 28,
                "ur5e": 7,
                "yam": 14,
            }
            if inf_spec is not None:
                default_bank[inf_spec.embodiment] = inf_spec.model_state_dim
            elif "state_dim" in config:
                default_bank["single_arm_ee_euler"] = int(config["state_dim"])
            emb_pairs = tuple(sorted(default_bank.items()))
        emb_dict = dict(emb_pairs)

        if embodiment_tag is not None and str(embodiment_tag).strip():
            act_emb = str(embodiment_tag).strip()
        elif inf_spec is not None:
            act_emb = inf_spec.embodiment
        elif config.get("active_embodiment") is not None:
            act_emb = str(config["active_embodiment"])
        else:
            act_emb = emb_pairs[0][0]

        state_enc = str(config.get("state_encoding", "adaln"))
        if state_enc == "adaln" and act_emb not in emb_dict:
            raise ValueError(f"Unknown Reki embodiment {act_emb!r}; available: {sorted(emb_dict)}")

        patch_sz = int(overrides.pop("patch_size", config.get("patch_size", 16)))
        merge_sz = int(overrides.pop("spatial_merge_size", config.get("spatial_merge_size", 2)))
        factor = patch_sz * merge_sz
        cfg_img_sz = int(config.get("image_size", 448))
        max_px = cfg_img_sz * cfg_img_sz
        min_px = int(config.get("min_pixels", 65536))

        eff_n_cams = (
            int(num_cameras)
            if num_cameras is not None
            else (len(inf_spec.camera_keys) if inf_spec is not None else int(config.get("num_cameras", 2)))
        )
        if camera_resolutions is not None:
            cam_res = tuple((int(h), int(w)) for h, w in camera_resolutions)
            eff_n_cams = len(cam_res)
        elif image_size is not None:
            if isinstance(image_size, int):
                hw = reki_smart_resize(image_size, image_size, factor=factor, min_pixels=min(min_px, image_size * image_size), max_pixels=max(max_px, image_size * image_size))
            else:
                hw = reki_smart_resize(int(image_size[0]), int(image_size[1]), factor=factor, min_pixels=min(min_px, int(image_size[0]) * int(image_size[1])), max_pixels=max(max_px, int(image_size[0]) * int(image_size[1])))
            cam_res = (hw,) * eff_n_cams
        else:
            cam_res_from_features: List[Tuple[int, int]] = []
            cam_map = config.get("camera_map")
            in_feats = config.get("input_features")
            if (
                inf_spec is not None
                and isinstance(cam_map, Mapping)
                and isinstance(in_feats, Mapping)
            ):
                inv_map = {str(v): str(k) for k, v in cam_map.items()}
                for ck in inf_spec.camera_keys:
                    fk = inv_map.get(ck)
                    feat = in_feats.get(fk) if fk is not None else None
                    shape = feat.get("shape") if isinstance(feat, Mapping) else None
                    if isinstance(shape, Sequence) and len(shape) == 3:
                        sh0, sh1, sh2 = int(shape[0]), int(shape[1]), int(shape[2])
                        raw_h, raw_w = (sh1, sh2) if sh0 == 3 else (sh0, sh1)
                        cam_res_from_features.append(
                            reki_smart_resize(raw_h, raw_w, factor=factor, min_pixels=min_px, max_pixels=max_px)
                        )
            if len(cam_res_from_features) == eff_n_cams and eff_n_cams > 0:
                cam_res = tuple(cam_res_from_features)
            else:
                def_side = min(256, cfg_img_sz)
                def_side = max(factor, (def_side // factor) * factor)
                cam_res = ((def_side, def_side),) * eff_n_cams

        if inf_spec is not None and len(inf_spec.resolved_camera_indices) == len(cam_res):
            cam_idxs = inf_spec.resolved_camera_indices
        elif isinstance(config.get("camera_indices"), Sequence):
            raw_ci = tuple(int(c) for c in config["camera_indices"])
            cam_idxs = raw_ci if len(raw_ci) == len(cam_res) else tuple(range(len(cam_res)))
        else:
            cam_idxs = tuple(range(len(cam_res)))

        # CRITICAL: reki_inference.json overrides train_config chunk_size (e.g. 50 -> 10 on LIBERO)
        spec_chunk = inf_spec.chunk_size if inf_spec is not None else int(config.get("chunk_size", 10))
        eff_chunk = int(chunk_size) if chunk_size is not None else spec_chunk
        spec_n_act = inf_spec.n_action_steps if inf_spec is not None else int(config.get("n_action_steps", eff_chunk))
        eff_n_act = min(eff_chunk, int(overrides.pop("n_action_steps", spec_n_act)))
        eff_act_dim = int(
            overrides.pop(
                "action_dim",
                inf_spec.action_dim if inf_spec is not None else config.get("action_dim", config.get("max_action_dim", 32)),
            )
        )
        max_act_dim = int(config.get("max_action_dim", max(32, eff_act_dim)))

        num_layers = int(overrides.pop("num_layers", config.get("num_layers", 24)))
        raw_ltypes = overrides.pop("layer_types", config.get("layer_types"))
        if isinstance(raw_ltypes, Sequence) and not isinstance(raw_ltypes, (str, bytes)):
            ltypes = tuple(str(x) for x in raw_ltypes)
        else:
            ltypes = tuple(
                "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
                for i in range(num_layers)
            )

        raw_mrope = overrides.pop("mrope_section", config.get("mrope_section", (11, 11, 10)))
        mrope_sec = (int(raw_mrope[0]), int(raw_mrope[1]), int(raw_mrope[2]))

        kwargs: Dict[str, Any] = {
            "vision_width": int(overrides.pop("vision_width", config.get("vision_width", 1024))),
            "vision_mlp_dim": int(overrides.pop("vision_mlp_dim", config.get("vision_mlp_dim", 4096))),
            "vision_layers": int(overrides.pop("vision_layers", config.get("vision_layers", 24))),
            "vision_heads": int(overrides.pop("vision_heads", config.get("vision_heads", 16))),
            "patch_size": patch_sz,
            "spatial_merge_size": merge_sz,
            "temporal_patch_size": int(overrides.pop("temporal_patch_size", config.get("temporal_patch_size", 1))),
            "num_vision_pos_embeds": int(overrides.pop("num_vision_pos_embeds", config.get("num_vision_pos_embeds", 2304))),
            "camera_resolutions": cam_res,
            "min_pixels": min_px,
            "max_pixels": max_px,
            "vlm_hidden_size": int(overrides.pop("vlm_hidden_size", config.get("vlm_hidden_size", 2048))),
            "vlm_intermediate_size": int(overrides.pop("vlm_intermediate_size", config.get("vlm_intermediate_size", 6144))),
            "num_layers": num_layers,
            "vlm_num_heads": int(overrides.pop("vlm_num_heads", config.get("vlm_num_heads", 8))),
            "vlm_num_kv_heads": int(overrides.pop("vlm_num_kv_heads", config.get("vlm_num_kv_heads", 2))),
            "vlm_head_dim": int(overrides.pop("vlm_head_dim", config.get("vlm_head_dim", 256))),
            "linear_num_k_heads": int(overrides.pop("linear_num_k_heads", config.get("linear_num_k_heads", 16))),
            "linear_num_v_heads": int(overrides.pop("linear_num_v_heads", config.get("linear_num_v_heads", 16))),
            "linear_head_k_dim": int(overrides.pop("linear_head_k_dim", config.get("linear_head_k_dim", 128))),
            "linear_head_v_dim": int(overrides.pop("linear_head_v_dim", config.get("linear_head_v_dim", 128))),
            "linear_conv_kernel_dim": int(overrides.pop("linear_conv_kernel_dim", config.get("linear_conv_kernel_dim", 4))),
            "layer_types": ltypes,
            "rms_norm_eps": float(overrides.pop("rms_norm_eps", config.get("rms_norm_eps", 1e-6))),
            "rope_theta": float(overrides.pop("rope_theta", config.get("rope_theta", 10_000_000.0))),
            "partial_rotary_factor": float(overrides.pop("partial_rotary_factor", config.get("partial_rotary_factor", 0.25))),
            "mrope_section": mrope_sec,
            "vocab_size": int(overrides.pop("vocab_size", config.get("vocab_size", 248320))),
            "pad_token_id": int(overrides.pop("pad_token_id", config.get("pad_token_id", _QWEN3_5_PAD_ID))),
            "im_start_token_id": int(overrides.pop("im_start_token_id", config.get("im_start_token_id", _QWEN3_5_IM_START_ID))),
            "im_end_token_id": int(overrides.pop("im_end_token_id", config.get("im_end_token_id", _QWEN3_5_IM_END_ID))),
            "vision_start_token_id": int(
                overrides.pop("vision_start_token_id", config.get("vision_start_token_id", _QWEN3_5_VISION_START_ID))
            ),
            "vision_end_token_id": int(
                overrides.pop("vision_end_token_id", config.get("vision_end_token_id", _QWEN3_5_VISION_END_ID))
            ),
            "image_token_id": int(overrides.pop("image_token_id", config.get("image_token_id", _QWEN3_5_IMAGE_PAD_ID))),
            "expert_hidden_size": int(config.get("action_expert_hidden_size", config.get("expert_hidden_size", 768))),
            "expert_intermediate_size": int(
                config.get("action_expert_intermediate_size", config.get("expert_intermediate_size", 3072))
            ),
            "expert_num_layers": int(config.get("action_expert_num_layers", config.get("expert_num_layers", 10))),
            "expert_num_heads": int(config.get("action_expert_num_heads", config.get("expert_num_heads", 12))),
            "num_registers": int(config.get("action_expert_num_registers", config.get("num_registers", 32))),
            "history_k": int(config.get("history_k", 3)),
            "max_action_dim": max_act_dim,
            "action_dim": eff_act_dim,
            "chunk_size": eff_chunk,
            "n_action_steps": eff_n_act,
            "num_inference_steps": int(
                num_inference_steps if num_inference_steps is not None else config.get("num_inference_steps", 10)
            ),
            "time_embedding_min_period": float(config.get("time_embedding_min_period", 4e-3)),
            "time_embedding_max_period": float(config.get("time_embedding_max_period", 4.0)),
            "state_encoding": state_enc,
            "state_mlp_embodiments": emb_pairs,
            "active_embodiment": act_emb,
            "use_camera_role_tokens": bool(config.get("use_camera_role_tokens", True)),
            "camera_indices": cam_idxs,
            "prompt_verbosity": int(config.get("prompt_verbosity", 1)),
            "robot_type": inf_spec.robot_type if inf_spec is not None else str(config.get("robot_type", "franka")),
            "control_mode": inf_spec.control_mode if inf_spec is not None else str(config.get("control_mode", "")),
            "prompt_fps": inf_spec.prompt_fps if inf_spec is not None else float(config.get("prompt_fps", 10.0)),
            "prompt_len": int(prompt_len if prompt_len is not None else config.get("prompt_len", 128)),
            "rtc_conditioning_supported": bool(
                rtc_conditioning_supported
                if rtc_conditioning_supported is not None
                else config.get("rtc_conditioning_supported", False)
            ),
            "vlm_model_id": str(config.get("vlm_model_id", "Qwen/Qwen3.5-2B")),
            "fast_precision": fast_precision,
        }
        kwargs.update(overrides)
        return cls(**kwargs)
