from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)
import urllib.request

from safetensors import safe_open
import torch
import torch.nn as nn


def _cache_root() -> Path:
    env_dir = os.environ.get("DUORT_CACHE_DIR")
    if env_dir:
        return Path(env_dir).expanduser()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "duort"
    return Path.home() / ".cache" / "duort" / "hub"


def _hf_headers() -> Dict[str, str]:
    headers = {"User-Agent": "duort/0.1"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _is_complete_safetensors_dir(path: Path) -> bool:
    from .base import ModelRegistry

    cfg_p = path / "config.json"
    if not cfg_p.is_file():
        return False
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(cfg, dict):
        return False

    idx_path = path / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            weight_map = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
        except Exception:
            return False
        shards = set(weight_map.values())
        if not shards or not all((path / str(s)).is_file() for s in shards):
            return False
    elif not (path / "model.safetensors").is_file():
        return False

    return ModelRegistry.validate_checkpoint_dir(cfg, path)


def download_hf_file(repo_id: str, filename: str, *, revision: str = "main") -> Path:
    """Downloads a single file from Hugging Face Hub with offline-first local caching."""
    safe_repo = repo_id.replace("/", "--")
    dest = _cache_root() / safe_repo / revision / filename
    if dest.is_file():
        return dest

    if importlib.util.find_spec("huggingface_hub") is not None:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        try:
            return Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision, local_files_only=True))
        except (LocalEntryNotFoundError, FileNotFoundError):
            return Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision))

    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"
    tmp = dest.with_suffix(dest.suffix + f".tmp.{os.getpid()}")
    req = urllib.request.Request(url, headers=_hf_headers())
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=16 * 1024 * 1024)
        tmp.replace(dest)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return dest


def _list_hf_tree(
    repo_id: str,
    *,
    prefix: str = "",
    revision: str = "main",
    recursive: bool = False,
) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    clean_prefix = prefix.strip("/")
    tree_sub = f"/{clean_prefix}" if clean_prefix else ""
    query = "?recursive=true" if recursive else ""
    next_url: Optional[str] = f"https://huggingface.co/api/models/{repo_id}/tree/{revision}{tree_sub}{query}"
    files: list[str] = []
    dirs: list[str] = []
    while next_url:
        req = urllib.request.Request(next_url, headers=_hf_headers())
        with urllib.request.urlopen(req, timeout=30) as resp:
            entries = json.loads(resp.read().decode("utf-8"))
            link_hdr = resp.headers.get("Link", "")
        for e in entries:
            if not isinstance(e, dict):
                continue
            p = str(e.get("path", ""))
            if e.get("type") == "file":
                files.append(p)
            elif e.get("type") == "directory":
                dirs.append(p)
        m = re.search(r'<([^>]+)>;\s*rel="next"', link_hdr)
        next_url = m.group(1) if m else None
    return tuple(files), tuple(dirs)


_HF_TRAINING_IGNORE_PATTERNS = (
    "*global_step*",
    "*optim_states*",
    "*rng_state_*.pth",
    "*scheduler.pt",
    "*training_args.bin",
    "*zero_to_fp32.py",
)


def _is_training_artifact(rel_path: str) -> bool:
    name = rel_path.rsplit("/", 1)[-1]
    return (
        "/global_step" in f"/{rel_path}"
        or "optim_states" in name
        or (name.startswith("rng_state_") and name.endswith(".pth"))
        or name in ("scheduler.pt", "training_args.bin", "zero_to_fp32.py")
    )


def _download_hf_prefix(repo_id: str, prefix: str = "", *, revision: str = "main") -> Path:
    from .base import ModelRegistry

    clean_prefix = prefix.strip("/")
    local_dir = _cache_root() / repo_id.replace("/", "--") / revision
    if clean_prefix:
        local_dir = local_dir / clean_prefix
    if (local_dir / ".duort_complete").is_file() and (
        _is_complete_safetensors_dir(local_dir) or ModelRegistry.is_convertible_checkpoint_dir(local_dir)
    ):
        return local_dir

    if importlib.util.find_spec("huggingface_hub") is not None:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        patterns = [f"{clean_prefix}/**", f"{clean_prefix}/*"] if clean_prefix else None
        ignore = list(_HF_TRAINING_IGNORE_PATTERNS)
        snap_local: Optional[Path] = None
        try:
            snap_local = Path(
                snapshot_download(
                    repo_id=repo_id,
                    revision=revision,
                    allow_patterns=patterns,
                    ignore_patterns=ignore,
                    local_files_only=True,
                )
            )
        except (LocalEntryNotFoundError, FileNotFoundError):
            snap_local = None

        if snap_local is not None:
            cand_sub = snap_local / clean_prefix if clean_prefix else snap_local
            if _is_complete_safetensors_dir(cand_sub) or ModelRegistry.is_convertible_checkpoint_dir(cand_sub):
                return cand_sub

        snap_root = Path(
            snapshot_download(
                repo_id=repo_id,
                revision=revision,
                allow_patterns=patterns,
                ignore_patterns=ignore,
            )
        )
        return snap_root / clean_prefix if clean_prefix else snap_root

    matched, _ = _list_hf_tree(repo_id, prefix=clean_prefix, revision=revision, recursive=True)
    matched = tuple(f for f in matched if not _is_training_artifact(f))
    if not matched:
        raise FileNotFoundError(f"No files found under '{clean_prefix}' in Hugging Face repo '{repo_id}'")
    for rel_file in matched:
        download_hf_file(repo_id, rel_file, revision=revision)
    local_dir.mkdir(parents=True, exist_ok=True)
    (local_dir / ".duort_complete").touch()
    return local_dir


def _load_or_convert_dir(cand: Path) -> Optional[Tuple[Dict[str, Any], Path]]:
    from .base import ModelRegistry

    cfg_path = cand / "config.json"
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text(encoding="utf-8")), cand
    conv_dir = ModelRegistry.convert_checkpoint_dir(cand, _cache_root())
    if conv_dir is not None:
        return json.loads((conv_dir / "config.json").read_text(encoding="utf-8")), conv_dir
    return None


def resolve_checkpoint(model_id_or_path: Union[str, Path]) -> Tuple[Dict[str, Any], Path]:
    """Resolves a local directory, Hugging Face repo ID, or ``repo_id:subpath`` to ``(config_dict, checkpoint_dir)``."""
    from .base import ModelRegistry

    raw_spec = str(model_id_or_path)
    cand = Path(raw_spec).expanduser()
    if cand.is_dir():
        resolved = _load_or_convert_dir(cand)
        if resolved is not None:
            return resolved
        raise FileNotFoundError(f"Missing config.json (and no registered external checkpoint format) in directory: {cand}")

    if ":" in raw_spec and not Path(raw_spec).drive:
        repo_id, subpath = raw_spec.split(":", 1)
        repo_id = repo_id.strip()
        subpath = subpath.strip("/")
        if not repo_id or not subpath:
            raise ValueError(f"Expected non-empty 'repo_id:subpath', got {raw_spec!r}")
        sub_dir = _download_hf_prefix(repo_id, subpath)
        resolved = _load_or_convert_dir(sub_dir)
        if resolved is not None:
            return resolved
        raise FileNotFoundError(f"Unsupported checkpoint layout in {repo_id}:{subpath} ({sub_dir})")

    repo_id = raw_spec
    local_cached = _cache_root() / repo_id.replace("/", "--") / "main"
    if (local_cached / ".duort_complete").is_file():
        if _is_complete_safetensors_dir(local_cached):
            return json.loads((local_cached / "config.json").read_text(encoding="utf-8")), local_cached
        conv_dir = ModelRegistry.convert_checkpoint_dir(local_cached, _cache_root())
        if conv_dir is not None:
            return json.loads((conv_dir / "config.json").read_text(encoding="utf-8")), conv_dir

    if importlib.util.find_spec("huggingface_hub") is not None:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        root_patterns = [
            "*.json",
            "*.safetensors",
            "*.txt",
            "*.model",
            "*.yaml",
            "*.yml",
            "*/*.json",
            "*/*.yaml",
            "*/*.yml",
        ]
        ignore = list(_HF_TRAINING_IGNORE_PATTERNS)
        snap_local: Optional[Path] = None
        try:
            snap_local = Path(
                snapshot_download(
                    repo_id=repo_id,
                    allow_patterns=root_patterns,
                    ignore_patterns=ignore,
                    local_files_only=True,
                )
            )
        except (LocalEntryNotFoundError, FileNotFoundError):
            snap_local = None

        if snap_local is not None:
            if _is_complete_safetensors_dir(snap_local):
                return json.loads((snap_local / "config.json").read_text(encoding="utf-8")), snap_local
            conv_dir = ModelRegistry.convert_checkpoint_dir(snap_local, _cache_root())
            if conv_dir is not None:
                return json.loads((conv_dir / "config.json").read_text(encoding="utf-8")), conv_dir

        snap_dir = Path(snapshot_download(repo_id=repo_id, allow_patterns=root_patterns, ignore_patterns=ignore))
        if _is_complete_safetensors_dir(snap_dir):
            return json.loads((snap_dir / "config.json").read_text(encoding="utf-8")), snap_dir
        if (snap_dir / "config.json").is_file():
            raise FileNotFoundError(f"Incomplete safetensors checkpoint metadata in snapshot: {snap_dir}")
        full_dir = _download_hf_prefix(repo_id)
        conv_dir = ModelRegistry.convert_checkpoint_dir(full_dir, _cache_root())
        if conv_dir is not None:
            return json.loads((conv_dir / "config.json").read_text(encoding="utf-8")), conv_dir
        raise FileNotFoundError(f"Missing config.json in snapshot: {snap_dir}")

    root_exts = (".json", ".safetensors", ".txt", ".model", ".yaml", ".yml")
    root_files, root_dirs = _list_hf_tree(repo_id, recursive=False)
    if "config.json" in root_files:
        for rel_file in root_files:
            if "/" not in rel_file and rel_file.endswith(root_exts):
                download_hf_file(repo_id, rel_file)
        conv_roots = ModelRegistry.converter_root_dirs()
        for sub_d in root_dirs:
            d_name = sub_d.rsplit("/", 1)[-1]
            if d_name.startswith(".") or d_name in conv_roots or _is_training_artifact(sub_d):
                continue
            sub_files, _ = _list_hf_tree(repo_id, prefix=sub_d, recursive=False)
            for rel_file in sub_files:
                if rel_file.endswith((".json", ".yaml", ".yml")):
                    download_hf_file(repo_id, rel_file)
        local_cached.mkdir(parents=True, exist_ok=True)
        if not _is_complete_safetensors_dir(local_cached):
            raise FileNotFoundError(f"Incomplete safetensors checkpoint metadata in {local_cached}")
        (local_cached / ".duort_complete").touch()
        return json.loads((local_cached / "config.json").read_text(encoding="utf-8")), local_cached

    if any(d.rsplit("/", 1)[-1] in ModelRegistry.converter_root_dirs() for d in root_dirs):
        full_dir = _download_hf_prefix(repo_id)
        conv_dir = ModelRegistry.convert_checkpoint_dir(full_dir, _cache_root())
        if conv_dir is not None:
            return json.loads((conv_dir / "config.json").read_text(encoding="utf-8")), conv_dir

    raise FileNotFoundError(f"Missing config.json in Hugging Face repo '{repo_id}'")


def load_hf_tokenizer(repo_or_path: Union[str, Path], *, checkpoint_dir: Optional[Path] = None):
    """Loads ``tokenizer.json`` from a local checkpoint directory or Hugging Face repo."""
    from tokenizers import Tokenizer

    if checkpoint_dir is not None:
        local_tok = Path(checkpoint_dir).expanduser() / "tokenizer.json"
        if local_tok.is_file():
            return Tokenizer.from_file(str(local_tok))

    cand = Path(repo_or_path).expanduser()
    if cand.is_file():
        return Tokenizer.from_file(str(cand))
    if cand.is_dir() and (cand / "tokenizer.json").is_file():
        return Tokenizer.from_file(str(cand / "tokenizer.json"))

    tok_path = download_hf_file(str(repo_or_path), "tokenizer.json")
    return Tokenizer.from_file(str(tok_path))


class SafetensorLoader:
    """Sequential ``(key, tensor)`` safetensors reader supporting single-file and sharded checkpoints."""

    def __init__(self, ckpt_dir: Union[str, Path]) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self._shard_keys: Dict[str, List[str]] = {}

        idx_path = self.ckpt_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            for k, shard_name in idx_data["weight_map"].items():
                self._shard_keys.setdefault(shard_name, []).append(k)
        else:
            single = self.ckpt_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"No model.safetensors or index found in {self.ckpt_dir}")
            with safe_open(str(single), framework="pt", device="cpu") as handle:
                self._shard_keys["model.safetensors"] = list(handle.keys())

    def keys(self) -> Set[str]:
        return {k for shard_keys in self._shard_keys.values() for k in shard_keys}

    def __iter__(self) -> Iterator[Tuple[str, torch.Tensor]]:
        for shard_name, shard_keys in self._shard_keys.items():
            shard_path = self.ckpt_dir / shard_name
            with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                for k in shard_keys:
                    yield k, handle.get_tensor(k)


def peek_checkpoint_keys(
    checkpoint_dir: Optional[Union[str, Path]],
    *,
    weights: Optional[Mapping[str, torch.Tensor]] = None,
    strict: bool = True,
) -> Optional[Set[str]]:
    """Returns complete checkpoint tensor key names from ``weights`` (when ``strict=True``) or safetensors headers."""
    if weights is not None:
        return set(weights.keys()) if (strict and weights) else None
    if checkpoint_dir is None:
        return None
    return SafetensorLoader(checkpoint_dir).keys()


@dataclass(frozen=True)
class WeightLoadResult:
    """Summary of a push-based weight load pass."""

    loaded_keys: int
    touched_tags: FrozenSet[str]


@dataclass
class _ParamBinding:
    slot_id: int
    tag: str
    primary_key: str
    target: torch.Tensor
    transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None


@dataclass
class _CpuSlotBinding:
    slot_id: int
    tag: str
    primary_key: str
    setter: Callable[[torch.Tensor], None]
    dtype: torch.dtype
    expected_shape: Optional[Tuple[int, ...]] = None
    expected_dim1: Optional[int] = None
    transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None


class _FusedWeightGroup:
    def __init__(
        self,
        slot_id: int,
        tag: str,
        keys: Tuple[str, ...],
        shapes: Tuple[Tuple[int, ...], ...],
        dtype: torch.dtype,
        device: torch.device,
        apply_fn: Callable[[List[torch.Tensor]], None],
    ) -> None:
        self.slot_id = slot_id
        self.tag = tag
        self.keys = keys
        self.shapes = shapes
        self.dtype = dtype
        self.device = device
        self.apply_fn = apply_fn
        self.staged: Dict[int, torch.Tensor] = {}

    def clear(self) -> None:
        self.staged.clear()


@dataclass(frozen=True)
class _KeyRoute:
    canon_key: str
    is_alias: bool
    kind: str  # "param" | "cpu" | "group"
    binding: Any
    shard_idx: int = 0


class WeightBinder:
    """Declarative parameter-binding builder mapping checkpoint keys to module tensors."""

    def __init__(
        self,
        weight_map: "DeploymentWeightMap",
        *,
        tag: str,
        prefix: str = "",
        _all_slots: Optional[List[int]] = None,
        _cpu_slots: Optional[List[int]] = None,
    ) -> None:
        self._map = weight_map
        self._tag = tag
        self._prefix = prefix
        self._all_slots: List[int] = [] if _all_slots is None else _all_slots
        self._cpu_slots: List[int] = [] if _cpu_slots is None else _cpu_slots

    def _qualify(self, key: str) -> str:
        if not self._prefix:
            return key
        if not key:
            return self._prefix
        return f"{self._prefix}.{key}"

    def scoped(self, prefix: str) -> "WeightBinder":
        return WeightBinder(
            self._map,
            tag=self._tag,
            prefix=self._qualify(prefix),
            _all_slots=self._all_slots,
            _cpu_slots=self._cpu_slots,
        )

    def prompt_watch_slots(self) -> Tuple[int, ...]:
        return tuple(self._cpu_slots if self._cpu_slots else self._all_slots)

    def param(
        self,
        key: str,
        target: torch.Tensor,
        *,
        aliases: Sequence[str] = (),
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        alias_transforms: Optional[Mapping[str, Optional[Callable[[torch.Tensor], torch.Tensor]]]] = None,
    ) -> int:
        full_key = self._qualify(key)
        full_aliases = tuple(self._qualify(a) for a in aliases)
        full_alias_tf = (
            {self._qualify(a): tf for a, tf in alias_transforms.items()}
            if alias_transforms is not None
            else None
        )
        sid = self._map._add_param(
            self._tag,
            full_key,
            target,
            aliases=full_aliases,
            transform=transform,
            alias_transforms=full_alias_tf,
        )
        self._all_slots.append(sid)
        return sid

    def cpu_tensor(
        self,
        key: str,
        setter: Callable[[torch.Tensor], None],
        *,
        dtype: torch.dtype = torch.bfloat16,
        expected_shape: Optional[Tuple[int, ...]] = None,
        expected_dim1: Optional[int] = None,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        aliases: Sequence[str] = (),
    ) -> int:
        full_key = self._qualify(key)
        full_aliases = tuple(self._qualify(a) for a in aliases)
        sid = self._map._add_cpu_slot(
            self._tag,
            full_key,
            setter,
            dtype=dtype,
            expected_shape=expected_shape,
            expected_dim1=expected_dim1,
            transform=transform,
            aliases=full_aliases,
        )
        self._all_slots.append(sid)
        self._cpu_slots.append(sid)
        return sid

    def fused_group(
        self,
        keys: Sequence[str],
        *,
        shapes: Sequence[Tuple[int, ...]],
        dtype: torch.dtype,
        device: Union[str, torch.device],
        apply_fn: Callable[[List[torch.Tensor]], None],
    ) -> int:
        full_keys = tuple(self._qualify(k) for k in keys)
        norm_shapes = tuple(tuple(int(d) for d in s) for s in shapes)
        if len(full_keys) != len(norm_shapes) or not full_keys:
            raise ValueError("fused_group requires matching non-empty keys and shapes")
        sid = self._map._add_fused_group(
            self._tag, full_keys, norm_shapes, dtype, torch.device(device), apply_fn
        )
        self._all_slots.append(sid)
        return sid

    def linear(self, prefix: str, mod: nn.Module) -> None:
        has_bias = getattr(mod, "bias", None) is not None
        if hasattr(mod, "set_weight") and getattr(mod, "use_fp8", False):
            out_f = int(getattr(mod, "out_features"))
            in_f = int(getattr(mod, "in_features"))
            dev = mod.w_fp8.device  # type: ignore[union-attr]
            self.fused_group(
                (f"{prefix}.weight",),
                shapes=((out_f, in_f),),
                dtype=torch.bfloat16,
                device=dev,
                apply_fn=lambda parts, m=mod: m.set_weight(parts[0]),  # type: ignore[operator]
            )
            if has_bias:
                self.param(f"{prefix}.bias", mod.bias)  # type: ignore[arg-type]
            return

        self.param(f"{prefix}.weight", mod.weight)  # type: ignore[arg-type]
        if has_bias:
            self.param(f"{prefix}.bias", mod.bias)  # type: ignore[arg-type]

    def fused_linear(
        self,
        prefixes: Sequence[str],
        mod: nn.Module,
        out_splits: Sequence[int],
    ) -> None:
        splits = [int(s) for s in out_splits]
        if len(prefixes) != len(splits) or not splits:
            raise ValueError("fused_linear requires matching non-empty prefixes and out_splits")
        has_bias = getattr(mod, "bias", None) is not None
        if has_bias:
            offset = 0
            for p, length in zip(prefixes, splits):
                self.param(f"{p}.bias", mod.bias[offset : offset + length])  # type: ignore[index]
                offset += length

        if hasattr(mod, "set_weight") and getattr(mod, "use_fp8", False):
            in_f = int(getattr(mod, "in_features"))
            dev = mod.w_fp8.device  # type: ignore[union-attr]
            self.fused_group(
                tuple(f"{p}.weight" for p in prefixes),
                shapes=tuple((length, in_f) for length in splits),
                dtype=torch.bfloat16,
                device=dev,
                apply_fn=lambda parts, m=mod: m.set_weight(torch.cat(parts, dim=0)),  # type: ignore[operator]
            )
        else:
            offset = 0
            for p, length in zip(prefixes, splits):
                self.param(f"{p}.weight", mod.weight[offset : offset + length])  # type: ignore[index]
                offset += length

    def _bind_module_tree(self, prefix: str, mod: nn.Module) -> None:
        scoped = self.scoped(prefix) if prefix else self
        for p_name, param in mod.named_parameters(recurse=False):
            scoped.param(p_name, param)
        for c_name, child in mod.named_children():
            scoped.sub(c_name, child)

    def sub(self, prefix: str, mod: nn.Module) -> None:
        if hasattr(mod, "set_weight"):
            self.linear(prefix, mod)
        elif hasattr(mod, "bind_weights"):
            mod.bind_weights(self.scoped(prefix))  # type: ignore[operator]
        else:
            self._bind_module_tree(prefix, mod)

    def post_load(self, fn: Callable[[], None], *, slots: Sequence[int]) -> None:
        slot_tuple = tuple(int(s) for s in slots)
        if not slot_tuple:
            raise ValueError("post_load requires at least one watched slot id")
        self._map._add_post_load(slot_tuple, fn)


def _alt_model_prefix(key: str) -> str:
    return key[6:] if key.startswith("model.") else f"model.{key}"


class DeploymentWeightMap:
    """Compiled push-based weight router for in-place full or partial weight loading."""

    def __init__(
        self,
        *,
        ignore_keys: Iterable[str] = (),
        ignore_prefixes: Iterable[str] = (),
    ) -> None:
        self._next_slot_id: int = 0
        self._slot_primary_key: Dict[int, str] = {}
        self._routes: Dict[str, List[_KeyRoute]] = {}
        self._groups: List[_FusedWeightGroup] = []
        self._post_hooks: List[Tuple[Tuple[int, ...], Callable[[], None]]] = []
        self._ignore_keys: Set[str] = set()
        for k in ignore_keys:
            self._ignore_keys.add(k)
            self._ignore_keys.add(_alt_model_prefix(k))
        ign_p: List[str] = []
        for p in ignore_prefixes:
            ign_p.append(p)
            ign_p.append(_alt_model_prefix(p))
        self._ignore_prefixes: Tuple[str, ...] = tuple(dict.fromkeys(ign_p))

    def _alloc_slot(self, primary_key: str) -> int:
        sid = self._next_slot_id
        self._next_slot_id += 1
        self._slot_primary_key[sid] = primary_key
        return sid

    def _add_param(
        self,
        tag: str,
        primary_key: str,
        target: torch.Tensor,
        *,
        aliases: Tuple[str, ...],
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]],
        alias_transforms: Optional[Mapping[str, Optional[Callable[[torch.Tensor], torch.Tensor]]]] = None,
    ) -> int:
        sid = self._alloc_slot(primary_key)
        b = _ParamBinding(sid, tag, primary_key, target, transform=transform)
        self._routes.setdefault(primary_key, []).append(_KeyRoute(primary_key, False, "param", b))
        for a in aliases:
            if a != primary_key:
                if alias_transforms is not None and a in alias_transforms:
                    ab = _ParamBinding(sid, tag, primary_key, target, transform=alias_transforms[a])
                else:
                    ab = b
                self._routes.setdefault(a, []).append(_KeyRoute(a, True, "param", ab))
        return sid

    def _add_cpu_slot(
        self,
        tag: str,
        primary_key: str,
        setter: Callable[[torch.Tensor], None],
        *,
        dtype: torch.dtype,
        expected_shape: Optional[Tuple[int, ...]],
        expected_dim1: Optional[int],
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]],
        aliases: Tuple[str, ...],
    ) -> int:
        sid = self._alloc_slot(primary_key)
        b = _CpuSlotBinding(
            sid,
            tag,
            primary_key,
            setter,
            dtype=dtype,
            expected_shape=expected_shape,
            expected_dim1=expected_dim1,
            transform=transform,
        )
        self._routes.setdefault(primary_key, []).append(_KeyRoute(primary_key, False, "cpu", b))
        for a in aliases:
            if a != primary_key:
                self._routes.setdefault(a, []).append(_KeyRoute(a, True, "cpu", b))
        return sid

    def _add_fused_group(
        self,
        tag: str,
        keys: Tuple[str, ...],
        shapes: Tuple[Tuple[int, ...], ...],
        dtype: torch.dtype,
        device: torch.device,
        apply_fn: Callable[[List[torch.Tensor]], None],
    ) -> int:
        sid = self._alloc_slot(keys[0])
        grp = _FusedWeightGroup(sid, tag, keys, shapes, dtype, device, apply_fn)
        self._groups.append(grp)
        for idx, k in enumerate(keys):
            self._routes.setdefault(k, []).append(_KeyRoute(k, False, "group", grp, shard_idx=idx))
        return sid

    def _add_post_load(self, slots: Tuple[int, ...], fn: Callable[[], None]) -> None:
        self._post_hooks.append((slots, fn))

    def _resolve_routes(self, key: str) -> Optional[List[_KeyRoute]]:
        direct = self._routes.get(key)
        if direct is not None:
            return direct
        return self._routes.get(_alt_model_prefix(key))

    def _is_ignored(self, key: str) -> bool:
        return key in self._ignore_keys or key.startswith(self._ignore_prefixes)

    @staticmethod
    def _prepare_param_tensor(b: _ParamBinding, raw: torch.Tensor, key_label: str) -> torch.Tensor:
        val = raw.detach()
        if val.device != b.target.device or val.dtype != b.target.dtype:
            val = val.to(device=b.target.device, dtype=b.target.dtype)
        if b.transform is not None:
            val = b.transform(val)
        if tuple(val.shape) != tuple(b.target.shape):
            raise ValueError(
                f"Shape mismatch for '{key_label}': expected {tuple(b.target.shape)}, got {tuple(val.shape)}"
            )
        return val

    @staticmethod
    def _prepare_cpu_tensor(
        b: _CpuSlotBinding,
        raw: torch.Tensor,
        key_label: str,
        cache: Dict[Tuple[torch.dtype, int], torch.Tensor],
    ) -> torch.Tensor:
        cache_key = (b.dtype, id(b.transform) if b.transform is not None else 0)
        cached = cache.get(cache_key)
        if cached is None:
            val = raw.detach()
            if val.device.type != "cpu" or val.dtype != b.dtype:
                val = val.to(device="cpu", dtype=b.dtype)
            if b.transform is not None:
                val = b.transform(val).to(device="cpu", dtype=b.dtype)
            cached = val.contiguous()
            if cached.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr():
                cached = cached.clone()
            cache[cache_key] = cached
        if b.expected_shape is not None and tuple(cached.shape) != tuple(b.expected_shape):
            raise ValueError(
                f"Shape mismatch for '{key_label}': expected {tuple(b.expected_shape)}, got {tuple(cached.shape)}"
            )
        if b.expected_dim1 is not None and (
            cached.ndim != 2 or cached.size(0) < 1 or int(cached.size(1)) != int(b.expected_dim1)
        ):
            raise ValueError(
                f"Expected 2D tensor [>=1, {b.expected_dim1}] for '{key_label}', got {tuple(cached.shape)}"
            )
        return cached

    @staticmethod
    def _prepare_group_shard(
        grp: _FusedWeightGroup, shard_idx: int, raw: torch.Tensor, key_label: str
    ) -> torch.Tensor:
        exp_shape = grp.shapes[shard_idx]
        val = raw.detach()
        if tuple(val.shape) != exp_shape:
            raise ValueError(
                f"Shape mismatch for '{key_label}': expected {exp_shape}, got {tuple(val.shape)}"
            )
        if val.device != grp.device or val.dtype != grp.dtype:
            val = val.to(device=grp.device, dtype=grp.dtype)
        return val.contiguous()

    def load(
        self,
        weights: Union[Mapping[str, torch.Tensor], Iterable[Tuple[str, torch.Tensor]]],
        *,
        key_map: Optional[Callable[[str], str]] = None,
        strict_unexpected: bool = True,
        require_complete: bool = True,
        source_label: str = "in-memory state_dict",
    ) -> WeightLoadResult:
        if isinstance(weights, Mapping):
            return self._load_mapping(
                weights,
                key_map=key_map,
                strict_unexpected=strict_unexpected,
                require_complete=require_complete,
                source_label=source_label,
            )
        return self._load_stream(
            weights,
            key_map=key_map,
            strict_unexpected=strict_unexpected,
            require_complete=require_complete,
            source_label=source_label,
        )

    @staticmethod
    def _validated_transformed_shape(
        raw: torch.Tensor,
        target_dtype: torch.dtype,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]],
        cache: Dict[Tuple[torch.dtype, int], Tuple[int, ...]],
    ) -> Tuple[int, ...]:
        if transform is None:
            return tuple(raw.shape)
        ck = (target_dtype, id(transform))
        cached = cache.get(ck)
        if cached is None:
            cand = raw.detach()
            if cand.dtype != target_dtype:
                cand = cand.to(dtype=target_dtype)
            cached = tuple(transform(cand).shape)
            cache[ck] = cached
        return cached

    def _load_mapping(
        self,
        weights: Mapping[str, torch.Tensor],
        *,
        key_map: Optional[Callable[[str], str]],
        strict_unexpected: bool,
        require_complete: bool,
        source_label: str,
    ) -> WeightLoadResult:
        mapped_items: List[Tuple[str, torch.Tensor]] = []
        seen_mapped: Set[str] = set()
        seen_canon: Set[str] = set()
        for raw_k, val in weights.items():
            if not isinstance(val, torch.Tensor):
                raise TypeError(f"Weight '{raw_k}' must be a torch.Tensor, got {type(val).__name__}")
            mk = key_map(raw_k) if key_map is not None else raw_k
            if mk in seen_mapped:
                raise ValueError(f"Duplicate mapped weight key '{mk}' in {source_label}")
            seen_mapped.add(mk)
            mapped_items.append((mk, val))

        unconsumed: List[str] = []
        primary_slots_seen: Set[int] = set()
        all_slots_seen: Set[int] = set()
        group_shards_present: Dict[int, Set[int]] = {}
        matched_items: List[Tuple[str, torch.Tensor, List[_KeyRoute]]] = []

        # Phase 1: Validate all keys, completeness, and tensor shapes before mutating any parameter.
        for mk, val in mapped_items:
            routes = self._resolve_routes(mk)
            if routes is None:
                if not self._is_ignored(mk):
                    unconsumed.append(mk)
                continue
            canon_k = routes[0].canon_key
            if canon_k in seen_canon:
                raise ValueError(f"Ambiguous duplicate weight key '{mk}' targeting '{canon_k}'")
            seen_canon.add(canon_k)
            matched_items.append((mk, val, routes))
            shape_cache: Dict[Tuple[torch.dtype, int], Tuple[int, ...]] = {}
            for rt in routes:
                if rt.kind == "group":
                    grp: _FusedWeightGroup = rt.binding
                    if tuple(val.shape) != grp.shapes[rt.shard_idx]:
                        raise ValueError(
                            f"Shape mismatch for '{mk}': expected {grp.shapes[rt.shard_idx]}, got {tuple(val.shape)}"
                        )
                    group_shards_present.setdefault(grp.slot_id, set()).add(rt.shard_idx)
                elif rt.kind == "param":
                    pb: _ParamBinding = rt.binding
                    got_shape = self._validated_transformed_shape(
                        val, pb.target.dtype, pb.transform, shape_cache
                    )
                    if got_shape != tuple(pb.target.shape):
                        raise ValueError(
                            f"Shape mismatch for '{mk}': expected {tuple(pb.target.shape)}, got {got_shape}"
                        )
                    all_slots_seen.add(pb.slot_id)
                    if not rt.is_alias:
                        primary_slots_seen.add(pb.slot_id)
                elif rt.kind == "cpu":
                    cb: _CpuSlotBinding = rt.binding
                    got_c_shape = self._validated_transformed_shape(
                        val, cb.dtype, cb.transform, shape_cache
                    )
                    if cb.expected_shape is not None and got_c_shape != tuple(cb.expected_shape):
                        raise ValueError(
                            f"Shape mismatch for '{mk}': expected {tuple(cb.expected_shape)}, got {got_c_shape}"
                        )
                    if cb.expected_dim1 is not None and (
                        len(got_c_shape) != 2 or got_c_shape[0] < 1 or int(got_c_shape[1]) != int(cb.expected_dim1)
                    ):
                        raise ValueError(
                            f"Expected 2D tensor [>=1, {cb.expected_dim1}] for '{mk}', got {got_c_shape}"
                        )
                    all_slots_seen.add(cb.slot_id)
                    if not rt.is_alias:
                        primary_slots_seen.add(cb.slot_id)

        for grp in self._groups:
            present = group_shards_present.get(grp.slot_id)
            if present is not None:
                if len(present) != len(grp.keys):
                    missing = [grp.keys[i] for i in range(len(grp.keys)) if i not in present]
                    raise KeyError(f"Missing fused projection slice(s) {missing} in {source_label}")
                all_slots_seen.add(grp.slot_id)

        if require_complete:
            for sid, p_key in self._slot_primary_key.items():
                if sid not in all_slots_seen:
                    raise KeyError(f"Missing weight tensor '{p_key}' in {source_label}")

        if strict_unexpected and unconsumed:
            unconsumed.sort()
            sample = ", ".join(unconsumed[:8])
            raise RuntimeError(
                f"{len(unconsumed)} tensor(s) in {source_label} were not loaded: {sample}"
            )

        # Phase 2: Commit in-place writes atomically after all validations succeeded.
        touched_tags: Set[str] = set()
        active_groups: Dict[int, _FusedWeightGroup] = {}
        try:
            with torch.no_grad():
                for mk, val, routes in matched_items:
                    cpu_cache: Dict[Tuple[torch.dtype, int], torch.Tensor] = {}
                    for rt in routes:
                        if rt.is_alias and rt.binding.slot_id in primary_slots_seen:
                            touched_tags.add(rt.binding.tag)
                            continue
                        if rt.kind == "param":
                            pb = rt.binding
                            pb.target.copy_(self._prepare_param_tensor(pb, val, mk))
                            touched_tags.add(pb.tag)
                        elif rt.kind == "cpu":
                            cb = rt.binding
                            cb.setter(self._prepare_cpu_tensor(cb, val, mk, cpu_cache))
                            touched_tags.add(cb.tag)
                        elif rt.kind == "group":
                            grp = rt.binding
                            grp.staged[rt.shard_idx] = self._prepare_group_shard(grp, rt.shard_idx, val, mk)
                            touched_tags.add(grp.tag)
                            if len(grp.staged) == len(grp.keys):
                                parts = [grp.staged[i] for i in range(len(grp.keys))]
                                grp.clear()
                                active_groups.pop(grp.slot_id, None)
                                grp.apply_fn(parts)
                            else:
                                active_groups[grp.slot_id] = grp
        finally:
            for grp in active_groups.values():
                grp.clear()

        for watch_slots, hook_fn in self._post_hooks:
            if any(s in all_slots_seen for s in watch_slots):
                hook_fn()

        return WeightLoadResult(loaded_keys=len(matched_items), touched_tags=frozenset(touched_tags))

    def _load_stream(
        self,
        weights: Iterable[Tuple[str, torch.Tensor]],
        *,
        key_map: Optional[Callable[[str], str]],
        strict_unexpected: bool,
        require_complete: bool,
        source_label: str,
    ) -> WeightLoadResult:
        unconsumed: List[str] = []
        seen_mapped: Set[str] = set()
        seen_canon: Set[str] = set()
        primary_slots_written: Set[int] = set()
        all_slots_written: Set[int] = set()
        touched_tags: Set[str] = set()
        pending_groups: Dict[int, _FusedWeightGroup] = {}
        loaded_keys = 0

        try:
            with torch.no_grad():
                for raw_k, val in weights:
                    if not isinstance(val, torch.Tensor):
                        raise TypeError(f"Weight '{raw_k}' must be a torch.Tensor, got {type(val).__name__}")
                    mk = key_map(raw_k) if key_map is not None else raw_k
                    if mk in seen_mapped:
                        raise ValueError(f"Duplicate mapped weight key '{mk}' in {source_label}")
                    seen_mapped.add(mk)

                    routes = self._resolve_routes(mk)
                    if routes is None:
                        if not self._is_ignored(mk):
                            unconsumed.append(mk)
                        continue
                    canon_k = routes[0].canon_key
                    if canon_k in seen_canon:
                        raise ValueError(f"Ambiguous duplicate weight key '{mk}' targeting '{canon_k}'")
                    seen_canon.add(canon_k)
                    loaded_keys += 1

                    cpu_cache: Dict[Tuple[torch.dtype, int], torch.Tensor] = {}
                    for rt in routes:
                        if rt.kind == "param":
                            pb: _ParamBinding = rt.binding
                            if rt.is_alias and pb.slot_id in primary_slots_written:
                                touched_tags.add(pb.tag)
                                continue
                            pb.target.copy_(self._prepare_param_tensor(pb, val, mk))
                            all_slots_written.add(pb.slot_id)
                            if not rt.is_alias:
                                primary_slots_written.add(pb.slot_id)
                            touched_tags.add(pb.tag)
                        elif rt.kind == "cpu":
                            cb: _CpuSlotBinding = rt.binding
                            if rt.is_alias and cb.slot_id in primary_slots_written:
                                touched_tags.add(cb.tag)
                                continue
                            cb.setter(self._prepare_cpu_tensor(cb, val, mk, cpu_cache))
                            all_slots_written.add(cb.slot_id)
                            if not rt.is_alias:
                                primary_slots_written.add(cb.slot_id)
                            touched_tags.add(cb.tag)
                        elif rt.kind == "group":
                            grp: _FusedWeightGroup = rt.binding
                            grp.staged[rt.shard_idx] = self._prepare_group_shard(grp, rt.shard_idx, val, mk)
                            touched_tags.add(grp.tag)
                            if len(grp.staged) == len(grp.keys):
                                parts = [grp.staged[i] for i in range(len(grp.keys))]
                                grp.clear()
                                pending_groups.pop(grp.slot_id, None)
                                grp.apply_fn(parts)
                                all_slots_written.add(grp.slot_id)
                            else:
                                pending_groups[grp.slot_id] = grp

                if pending_groups:
                    first_inc = next(iter(pending_groups.values()))
                    missing = [
                        first_inc.keys[i]
                        for i in range(len(first_inc.keys))
                        if i not in first_inc.staged
                    ]
                    raise KeyError(f"Missing fused projection slice(s) {missing} in {source_label}")

                if require_complete:
                    for sid, p_key in self._slot_primary_key.items():
                        if sid not in all_slots_written:
                            raise KeyError(f"Missing weight tensor '{p_key}' in {source_label}")

                if strict_unexpected and unconsumed:
                    unconsumed.sort()
                    sample = ", ".join(unconsumed[:8])
                    raise RuntimeError(
                        f"{len(unconsumed)} tensor(s) in {source_label} were not loaded: {sample}"
                    )
        finally:
            for grp in pending_groups.values():
                grp.clear()

        for watch_slots, hook_fn in self._post_hooks:
            if any(s in all_slots_written for s in watch_slots):
                hook_fn()

        return WeightLoadResult(loaded_keys=loaded_keys, touched_tags=frozenset(touched_tags))
