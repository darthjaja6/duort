from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..hub import load_hf_tokenizer
from ..processing import LeRobotPolicyProcessor
from .config import (
    DEFAULT_LINGBOT_CAMERAS,
    LingBotConfig,
    discover_lingbot_post_train_files,
    encode_lingbot_prompt_ids,
    has_lingbot_visual_input_features,
    parse_lingbot_yaml_kv_list,
    resolve_lingbot_tokenizer_repo,
)

_SUPPORTED_NORM_TYPES = frozenset(
    {
        "identity",
        "meanstd",
        "std",
        "bounds_98",
        "bounds_98_woclip",
        "bounds_99",
        "bounds_99_woclip",
        "minmax",
        "minmax_woclip",
        "sincos",
    }
)


def _parse_origin_slices(spec: Dict[str, Any], feature_key: str, *, expected_source: str) -> Tuple[Tuple[int, int], ...]:
    orig = spec.get("origin_keys")
    if not isinstance(orig, list) or not orig:
        raise NotImplementedError(
            f"LingBot FeatureTransform requires slice-list origin_keys for {feature_key!r}, got {orig!r}"
        )
    slices: List[Tuple[int, int]] = []
    for item in orig:
        if not isinstance(item, dict) or len(item) != 1:
            raise ValueError(f"Invalid origin_keys entry in {feature_key!r}: {item!r}")
        src_name, bounds = next(iter(item.items()))
        if str(src_name) != expected_source:
            raise NotImplementedError(
                f"Expected origin source {expected_source!r} for {feature_key!r}, got {src_name!r}"
            )
        if not isinstance(bounds, dict) or "start" not in bounds or "end" not in bounds:
            raise ValueError(f"Missing start/end bounds in {feature_key!r}: {bounds!r}")
        s = int(bounds["start"])
        e = int(bounds["end"])
        if s < 0 or e <= s:
            raise ValueError(f"Invalid slice [{s}:{e}] in {feature_key!r}")
        slices.append((s, e))
    return tuple(slices)


@dataclass(frozen=True)
class _JointGroupTransform:
    feature_key: str
    slices: Tuple[Tuple[int, int], ...]
    raw_dim: int
    out_dim: int
    norm_mode: str
    a: Optional[torch.Tensor] = None
    b: Optional[torch.Tensor] = None
    horizon_indexed: bool = False

    def _align_stat(self, stat: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
        if stat.ndim == 2 and val.ndim == 2:
            if val.size(0) > stat.size(0):
                raise ValueError(
                    f"Action horizon {val.size(0)} exceeds horizon-indexed stat shape {tuple(stat.shape)} "
                    f"for {self.feature_key!r}"
                )
            return stat[: val.size(0)]
        return stat

    def normalize(self, val: torch.Tensor) -> torch.Tensor:
        mode = self.norm_mode
        if mode == "identity":
            return val
        if mode == "sincos":
            return torch.cat([torch.cos(val), torch.sin(val)], dim=-1)
        assert self.a is not None
        a = self._align_stat(self.a, val)
        if mode == "std":
            return val / (a + 1e-6)
        assert self.b is not None
        b = self._align_stat(self.b, val)
        if mode == "meanstd":
            return (val - a) / (b + 1e-6)
        scaled = (val - a) / (b - a + 1e-6) * 2.0 - 1.0
        if mode in ("bounds_98", "bounds_99"):
            return scaled.clamp(-1.5, 1.5)
        if mode == "minmax":
            return scaled.clamp(-1.0, 1.0)
        return scaled

    def unnormalize(self, val: torch.Tensor) -> torch.Tensor:
        mode = self.norm_mode
        if mode == "identity":
            return val
        assert self.a is not None
        a = self._align_stat(self.a, val)
        if mode == "std":
            return val * (a + 1e-6)
        assert self.b is not None
        b = self._align_stat(self.b, val)
        if mode == "meanstd":
            return val * (b + 1e-6) + a
        return ((val + 1.0) / 2.0) * (b - a + 1e-6) + a


def _load_group_stats(
    stats_map: Dict[str, Any],
    feature_key: str,
    norm_mode: str,
    expected_dim: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], bool]:
    if norm_mode not in _SUPPORTED_NORM_TYPES:
        raise ValueError(f"Unsupported LingBot norm_type {norm_mode!r} for {feature_key!r}")
    if norm_mode in ("identity", "sincos"):
        return None, None, False
    if feature_key not in stats_map:
        raise KeyError(
            f"Missing normalization stats for {feature_key!r} (norm_type={norm_mode!r}) in LingBot norm_stats.json"
        )
    entry = stats_map[feature_key]
    if not isinstance(entry, dict):
        raise ValueError(f"Expected dict stats for {feature_key!r}, got {type(entry).__name__}")

    def _get(stat_name: str) -> Tuple[torch.Tensor, bool]:
        if stat_name not in entry:
            raise KeyError(f"Missing {feature_key}.{stat_name} in LingBot norm_stats.json")
        t = torch.tensor(entry[stat_name], dtype=torch.float32)
        if t.ndim == 0 or t.size(-1) != expected_dim:
            raise ValueError(
                f"Stat shape mismatch for {feature_key}.{stat_name}: "
                f"expected last dim {expected_dim}, got {tuple(t.shape)}"
            )
        if t.ndim == 2:
            if torch.allclose(t, t[:1]):
                return t[0].contiguous(), False
            return t.contiguous(), True
        if t.ndim != 1:
            raise ValueError(f"Unsupported stat rank {t.ndim} for {feature_key}.{stat_name}")
        return t.contiguous(), False

    if norm_mode == "std":
        s, h = _get("std")
        return s, None, h
    if norm_mode == "meanstd":
        k_a, k_b = "mean", "std"
    elif norm_mode in ("bounds_98", "bounds_98_woclip"):
        k_a, k_b = "q02", "q98"
    elif norm_mode in ("bounds_99", "bounds_99_woclip"):
        k_a, k_b = "q01", "q99"
    else:
        k_a, k_b = "min", "max"
    ta, ha = _get(k_a)
    tb, hb = _get(k_b)
    return ta, tb, (ha or hb)


class LingBotFeatureTransform:
    """Canonical 55D joint-group slot packer/unpacker matching upstream ``FeatureTransform``."""

    def __init__(
        self,
        *,
        data_cfg: Dict[str, Any],
        robot_cfg: Dict[str, Any],
        norm_stats_path: Path,
        max_state_dim: int,
        max_action_dim: int,
    ) -> None:
        joints_raw = data_cfg.get("joints")
        if not isinstance(joints_raw, (list, tuple)) or not joints_raw:
            raise ValueError("LingBot post-training data config is missing non-empty 'joints'")
        joints: List[Tuple[str, int]] = [
            (k, int(v)) for k, v in parse_lingbot_yaml_kv_list(joints_raw) if int(v) > 0
        ]
        joints_max_dim: Dict[str, int] = dict(joints)

        norm_type_raw = data_cfg.get("norm_type") or []
        joint_norm_types: Dict[str, str] = {
            k: str(v) for k, v in parse_lingbot_yaml_kv_list(norm_type_raw)
        }

        raw_ns = json.loads(norm_stats_path.read_text(encoding="utf-8"))
        stats_map = raw_ns.get("norm_stats", raw_ns) if isinstance(raw_ns, dict) else {}
        if not isinstance(stats_map, dict):
            raise ValueError(f"Invalid norm_stats structure in {norm_stats_path}")

        state_groups: Dict[str, _JointGroupTransform] = {}
        for entry in robot_cfg.get("states", []):
            if not isinstance(entry, dict) or len(entry) != 1:
                raise ValueError(f"Unsupported state mapping entry in robot config: {entry!r}")
            st_key, spec = next(iter(entry.items()))
            if not str(st_key).startswith("observation.state.") or not isinstance(spec, dict):
                raise ValueError(f"Expected 'observation.state.<joint>' mapping, got {st_key!r}")
            j_name = str(st_key)[len("observation.state.") :]
            if j_name not in joints_max_dim:
                raise ValueError(f"State joint {j_name!r} not declared in data.joints {list(joints_max_dim)}")
            if j_name not in joint_norm_types:
                raise KeyError(f"State joint {j_name!r} missing from data.norm_type")
            slices = _parse_origin_slices(spec, str(st_key), expected_source="observation.state")
            raw_dim = sum(e - s for s, e in slices)
            mode = joint_norm_types[j_name]
            out_dim = raw_dim * 2 if mode == "sincos" else raw_dim
            if out_dim > joints_max_dim[j_name]:
                raise ValueError(
                    f"State joint {j_name!r} normalized dim {out_dim} exceeds slot width {joints_max_dim[j_name]}"
                )
            ta, tb, h_idx = _load_group_stats(stats_map, str(st_key), mode, raw_dim)
            state_groups[j_name] = _JointGroupTransform(
                feature_key=str(st_key),
                slices=slices,
                raw_dim=raw_dim,
                out_dim=out_dim,
                norm_mode=mode,
                a=ta,
                b=tb,
                horizon_indexed=h_idx,
            )

        action_groups: Dict[str, _JointGroupTransform] = {}
        for entry in robot_cfg.get("actions", []):
            if not isinstance(entry, dict) or len(entry) != 1:
                raise ValueError(f"Unsupported action mapping entry in robot config: {entry!r}")
            ac_key, spec = next(iter(entry.items()))
            if not str(ac_key).startswith("action.") or not isinstance(spec, dict):
                raise ValueError(f"Expected 'action.<joint>' mapping, got {ac_key!r}")
            if spec.get("subtract_state", False) or spec.get("convert_from_state", False):
                raise NotImplementedError(
                    f"State-relative action transform ({ac_key!r}) is not supported in stateless postprocessing"
                )
            j_name = str(ac_key)[len("action.") :]
            if j_name not in joints_max_dim:
                raise ValueError(f"Action joint {j_name!r} not declared in data.joints {list(joints_max_dim)}")
            if j_name not in joint_norm_types:
                raise KeyError(f"Action joint {j_name!r} missing from data.norm_type")
            mode = joint_norm_types[j_name]
            if mode == "sincos":
                raise ValueError(f"sincos normalization is not valid for action feature {ac_key!r}")
            slices = _parse_origin_slices(spec, str(ac_key), expected_source="action")
            raw_dim = sum(e - s for s, e in slices)
            if raw_dim > joints_max_dim[j_name]:
                raise ValueError(
                    f"Action joint {j_name!r} dim {raw_dim} exceeds slot width {joints_max_dim[j_name]}"
                )
            ta, tb, h_idx = _load_group_stats(stats_map, str(ac_key), mode, raw_dim)
            action_groups[j_name] = _JointGroupTransform(
                feature_key=str(ac_key),
                slices=slices,
                raw_dim=raw_dim,
                out_dim=raw_dim,
                norm_mode=mode,
                a=ta,
                b=tb,
                horizon_indexed=h_idx,
            )

        state_ops: List[Tuple[int, int, _JointGroupTransform]] = []
        action_ops: List[Tuple[int, int, _JointGroupTransform, Tuple[Tuple[int, int, int, int], ...]]] = []
        offset = 0
        for j_name, slot_w in joints:
            st_grp = state_groups.get(j_name)
            if st_grp is not None:
                state_ops.append((offset, offset + st_grp.out_dim, st_grp))
            ac_grp = action_groups.get(j_name)
            if ac_grp is not None:
                scatter_segs: List[Tuple[int, int, int, int]] = []
                loc = 0
                for rs, re in ac_grp.slices:
                    w = re - rs
                    scatter_segs.append((rs, re, loc, loc + w))
                    loc += w
                action_ops.append((offset, offset + ac_grp.raw_dim, ac_grp, tuple(scatter_segs)))
            offset += slot_w

        if offset > max_state_dim or offset > max_action_dim:
            raise ValueError(
                f"Total LingBot joint slot width ({offset}) exceeds max_state_dim ({max_state_dim}) "
                f"or max_action_dim ({max_action_dim})"
            )
        if not action_ops:
            raise ValueError("LingBot robot config did not define any active action joint groups")

        all_raw_act = sorted((rs, re) for _, _, _, segs in action_ops for rs, re, _, _ in segs)
        cur_end = 0
        for rs, re in all_raw_act:
            if rs != cur_end:
                raise ValueError(f"Non-contiguous or overlapping raw action slices in robot config: {all_raw_act}")
            cur_end = re

        self.max_state_dim = int(max_state_dim)
        self.max_action_dim = int(max_action_dim)
        self.raw_state_dim = max((e for _, _, g in state_ops for _, e in g.slices), default=0)
        self.out_action_dim = cur_end
        self._min_canon_action_dim = max(c1 for _, c1, _, _ in action_ops)
        self._state_ops = tuple(state_ops)
        self._action_ops = tuple(action_ops)
        self.supports_stepwise_postprocess = not any(g.horizon_indexed for _, _, g, _ in action_ops)

    def normalize_state(self, raw_st: torch.Tensor) -> torch.Tensor:
        st = raw_st.float().flatten()
        if st.numel() < self.raw_state_dim:
            raise ValueError(
                f"LingBot FeatureTransform expects raw state with >= {self.raw_state_dim} dims, got {st.numel()}"
            )
        out = torch.zeros((self.max_state_dim,), dtype=torch.float32)
        for c0, c1, grp in self._state_ops:
            raw_vec = (
                st[grp.slices[0][0] : grp.slices[0][1]]
                if len(grp.slices) == 1
                else torch.cat([st[s:e] for s, e in grp.slices], dim=0)
            )
            out[c0:c1] = grp.normalize(raw_vec)
        return out

    def unnormalize_actions(self, chunk: torch.Tensor) -> torch.Tensor:
        if chunk.ndim != 2 or chunk.size(1) < self._min_canon_action_dim:
            raise ValueError(
                f"Expected 2D canonical action chunk with dim >= {self._min_canon_action_dim}, "
                f"got shape {tuple(chunk.shape)}"
            )
        out = torch.empty((chunk.size(0), self.out_action_dim), dtype=torch.float32)
        for c0, c1, grp, segs in self._action_ops:
            unnorm = grp.unnormalize(chunk[:, c0:c1])
            for rs, re, ls, le in segs:
                out[:, rs:re] = unnorm[:, ls:le]
        return out


class LingBotProcessor(LeRobotPolicyProcessor):
    """Observation preprocessor and state/action normalizer for LingBot-VLA 2.0 checkpoints."""

    default_discrete_state: bool = False
    default_slow_state_input: bool = False

    def __init__(
        self,
        config: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
    ) -> None:
        if discrete_state_override is True:
            raise ValueError("LingBot-VLA2 does not support discrete state prompt tokenization (--discrete-state)")
        super().__init__(
            config,
            ckpt_dir,
            discrete_state_override=discrete_state_override,
            embodiment_tag=embodiment_tag,
        )
        self.ckpt_dir = ckpt_dir
        self._raw_config = dict(config)
        self._post_train_meta = discover_lingbot_post_train_files(ckpt_dir)
        self._feature_transform: Optional[LingBotFeatureTransform] = None

        if self._post_train_meta.ensure_complete(ckpt_dir):
            assert self._post_train_meta.data_cfg is not None
            assert self._post_train_meta.robot_cfg is not None
            assert self._post_train_meta.norm_stats_path is not None
            self._feature_transform = LingBotFeatureTransform(
                data_cfg=self._post_train_meta.data_cfg,
                robot_cfg=self._post_train_meta.robot_cfg,
                norm_stats_path=self._post_train_meta.norm_stats_path,
                max_state_dim=int(config.get("max_state_dim", LingBotConfig.max_state_dim)),
                max_action_dim=int(config.get("max_action_dim", LingBotConfig.max_action_dim)),
            )
            self.out_action_dim = self._feature_transform.out_action_dim
            self.supports_stepwise_postprocess = self._feature_transform.supports_stepwise_postprocess

        if not self.camera_keys:
            cams = config.get("cameras")
            if isinstance(cams, (list, tuple)) and cams:
                self.camera_keys = tuple(str(c) for c in cams)
                self.expected_num_cameras = len(self.camera_keys)
            elif "num_cameras" in config:
                n_cams = int(config["num_cameras"])
                self.camera_keys = (
                    DEFAULT_LINGBOT_CAMERAS
                    if n_cams == len(DEFAULT_LINGBOT_CAMERAS)
                    else tuple(f"camera_{i}" for i in range(n_cams))
                )
                self.expected_num_cameras = n_cams
            elif self._post_train_meta.cameras is not None:
                self.camera_keys = self._post_train_meta.cameras
                self.expected_num_cameras = len(self.camera_keys)
            else:
                self.camera_keys = DEFAULT_LINGBOT_CAMERAS

        self.use_qwen3_chat_template = bool(config.get("use_qwen3_chat_template", True))
        self.base_prompt_len = int(
            config.get("tokenizer_max_length", config.get("prompt_len", LingBotConfig.prompt_len))
        )
        self.tokenizer_repo = resolve_lingbot_tokenizer_repo(config)
        self._tokenizer: Any = None

    @property
    def uses_canonical_action_space(self) -> bool:
        return self._feature_transform is not None

    @classmethod
    def validate_checkpoint_dir(cls, config: Dict[str, Any], ckpt_dir: Path) -> bool:
        if not super().validate_checkpoint_dir(config, ckpt_dir):
            return False
        meta = discover_lingbot_post_train_files(ckpt_dir)
        if meta.has_any_post_train_files and not meta.has_complete_post_train_files:
            return False
        return True

    def model_init_kwargs(self) -> Dict[str, Any]:
        kw = super().model_init_kwargs()
        if self._feature_transform is not None:
            kw["action_dim"] = self._feature_transform.max_action_dim
        if (
            self._post_train_meta.cameras is not None
            and not has_lingbot_visual_input_features(self._raw_config)
            and "cameras" not in self._raw_config
            and "num_cameras" not in self._raw_config
        ):
            kw["num_cameras"] = len(self._post_train_meta.cameras)
        if (
            self._post_train_meta.image_size is not None
            and "image_size" not in self._raw_config
            and "img_size" not in self._raw_config
        ):
            kw["image_size"] = self._post_train_meta.image_size
        return kw

    def normalize_state(self, st: torch.Tensor) -> torch.Tensor:
        if self._feature_transform is not None:
            return self._feature_transform.normalize_state(st)
        return super().normalize_state(st)

    def postprocess_actions(
        self,
        chunk: torch.Tensor,
        *,
        horizon: Optional[int] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        if self._feature_transform is not None:
            out = chunk.detach().cpu().float()
            eff_h = horizon if horizon is not None else self.default_action_horizon
            if eff_h is not None:
                out = out[:eff_h]
            return self._feature_transform.unnormalize_actions(out)
        return super().postprocess_actions(chunk, horizon=horizon, context=context)

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = load_hf_tokenizer(self.tokenizer_repo, checkpoint_dir=self.ckpt_dir)
        return self._tokenizer

    def prompt_capacity_for(self, instruction: str) -> int:
        tok = self._get_tokenizer()
        ids = encode_lingbot_prompt_ids(
            tok,
            instruction,
            use_qwen3_chat_template=self.use_qwen3_chat_template,
        )
        raw_len = len(ids) + 8
        return max(self.base_prompt_len, ((raw_len + 7) // 8) * 8)
