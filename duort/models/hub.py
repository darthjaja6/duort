from __future__ import annotations

from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Dict, Iterable, Optional, Set, Tuple, Union
import urllib.request

from safetensors import safe_open
import torch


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


def is_gr00t_n17_config(d: Dict[str, Any]) -> bool:
    mt = str(d.get("model_type", "")).lower()
    if "n1d7" in mt or "n1_7" in mt or "n1.7" in mt:
        return True
    archs = d.get("architectures")
    if isinstance(archs, list) and any("n1d7" in str(a).lower() or "n1_7" in str(a).lower() for a in archs):
        return True
    mname = str(d.get("model_name", ""))
    return "Cosmos-Reason2" in mname or "Qwen3-VL" in mname


def resolve_gr00t_processor_dir(ckpt_dir: Path) -> Path:
    if (ckpt_dir / "processor_config.json").is_file() or (ckpt_dir / "statistics.json").is_file():
        return ckpt_dir
    proc_sub = ckpt_dir / "processor"
    if proc_sub.is_dir():
        return proc_sub
    return ckpt_dir


def _is_complete_safetensors_dir(path: Path) -> bool:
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

    if is_gr00t_n17_config(cfg):
        proc_dir = resolve_gr00t_processor_dir(path)
        if not all((proc_dir / f).is_file() for f in ("processor_config.json", "statistics.json")):
            return False

    for proc_name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        proc_p = path / proc_name
        if proc_p.is_file():
            try:
                steps = json.loads(proc_p.read_text(encoding="utf-8")).get("steps", [])
            except Exception:
                return False
            for step in steps:
                if isinstance(step, dict) and step.get("state_file"):
                    if not (path / str(step["state_file"])).is_file():
                        return False
    return True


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
    from .orbax import is_orbax_checkpoint_dir

    clean_prefix = prefix.strip("/")
    local_dir = _cache_root() / repo_id.replace("/", "--") / revision
    if clean_prefix:
        local_dir = local_dir / clean_prefix
    if (local_dir / ".duort_complete").is_file() and (
        _is_complete_safetensors_dir(local_dir) or is_orbax_checkpoint_dir(local_dir)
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
            if _is_complete_safetensors_dir(cand_sub) or is_orbax_checkpoint_dir(cand_sub):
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


def resolve_checkpoint(model_id_or_path: Union[str, Path]) -> Tuple[Dict[str, Any], Path]:
    """Resolves a local directory, Hugging Face repo ID, or ``repo_id:subpath`` (safetensors or Orbax) to ``(config_dict, checkpoint_dir)``."""
    from .orbax import convert_orbax_pi05_checkpoint, is_orbax_checkpoint_dir

    raw_spec = str(model_id_or_path)
    cand = Path(raw_spec).expanduser()
    if cand.is_dir():
        cfg_path = cand / "config.json"
        if cfg_path.is_file():
            return json.loads(cfg_path.read_text(encoding="utf-8")), cand
        if is_orbax_checkpoint_dir(cand):
            conv_dir = convert_orbax_pi05_checkpoint(cand, _cache_root())
            return json.loads((conv_dir / "config.json").read_text(encoding="utf-8")), conv_dir
        raise FileNotFoundError(f"Missing config.json (and no Orbax params/_METADATA) in directory: {cand}")

    if ":" in raw_spec and not Path(raw_spec).drive:
        repo_id, subpath = raw_spec.split(":", 1)
        repo_id = repo_id.strip()
        subpath = subpath.strip("/")
        if not repo_id or not subpath:
            raise ValueError(f"Expected non-empty 'repo_id:subpath', got {raw_spec!r}")
        sub_dir = _download_hf_prefix(repo_id, subpath)
        cfg_path = sub_dir / "config.json"
        if cfg_path.is_file():
            return json.loads(cfg_path.read_text(encoding="utf-8")), sub_dir
        if is_orbax_checkpoint_dir(sub_dir):
            conv_dir = convert_orbax_pi05_checkpoint(sub_dir, _cache_root())
            return json.loads((conv_dir / "config.json").read_text(encoding="utf-8")), conv_dir
        raise FileNotFoundError(f"Unsupported checkpoint layout in {repo_id}:{subpath} ({sub_dir})")

    repo_id = raw_spec
    local_cached = _cache_root() / repo_id.replace("/", "--") / "main"
    if (local_cached / ".duort_complete").is_file():
        if _is_complete_safetensors_dir(local_cached):
            return json.loads((local_cached / "config.json").read_text(encoding="utf-8")), local_cached
        if is_orbax_checkpoint_dir(local_cached):
            conv_dir = convert_orbax_pi05_checkpoint(local_cached, _cache_root())
            return json.loads((conv_dir / "config.json").read_text(encoding="utf-8")), conv_dir

    if importlib.util.find_spec("huggingface_hub") is not None:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        root_patterns = ["*.json", "*.safetensors", "*.txt", "*.model", "processor/*.json"]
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
            if is_orbax_checkpoint_dir(snap_local):
                conv_dir = convert_orbax_pi05_checkpoint(snap_local, _cache_root())
                return json.loads((conv_dir / "config.json").read_text(encoding="utf-8")), conv_dir

        snap_dir = Path(snapshot_download(repo_id=repo_id, allow_patterns=root_patterns, ignore_patterns=ignore))
        if _is_complete_safetensors_dir(snap_dir):
            return json.loads((snap_dir / "config.json").read_text(encoding="utf-8")), snap_dir
        if (snap_dir / "config.json").is_file():
            raise FileNotFoundError(f"Incomplete safetensors checkpoint metadata in snapshot: {snap_dir}")
        orbax_dir = _download_hf_prefix(repo_id)
        if is_orbax_checkpoint_dir(orbax_dir):
            conv_dir = convert_orbax_pi05_checkpoint(orbax_dir, _cache_root())
            return json.loads((conv_dir / "config.json").read_text(encoding="utf-8")), conv_dir
        raise FileNotFoundError(f"Missing config.json (and no Orbax params/_METADATA) in snapshot: {snap_dir}")

    allowed_exts = (".json", ".safetensors", ".txt", ".model")
    root_files, root_dirs = _list_hf_tree(repo_id, recursive=False)
    if "config.json" in root_files:
        for rel_file in root_files:
            if "/" not in rel_file and rel_file.endswith(allowed_exts):
                download_hf_file(repo_id, rel_file)
        if "processor" in root_dirs:
            proc_files, _ = _list_hf_tree(repo_id, prefix="processor", recursive=False)
            for rel_file in proc_files:
                if rel_file.endswith(".json"):
                    download_hf_file(repo_id, rel_file)
        local_cached.mkdir(parents=True, exist_ok=True)
        (local_cached / ".duort_complete").touch()
        return json.loads((local_cached / "config.json").read_text(encoding="utf-8")), local_cached

    if "params" in root_dirs:
        orbax_dir = _download_hf_prefix(repo_id)
        if is_orbax_checkpoint_dir(orbax_dir):
            conv_dir = convert_orbax_pi05_checkpoint(orbax_dir, _cache_root())
            return json.loads((conv_dir / "config.json").read_text(encoding="utf-8")), conv_dir

    raise FileNotFoundError(f"Missing config.json (and no Orbax params/_METADATA) in Hugging Face repo '{repo_id}'")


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
    """Safetensors reader supporting single-file and sharded checkpoints."""

    def __init__(self, ckpt_dir: Union[str, Path]) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self._stack = ExitStack()
        self._handles: Dict[str, Any] = {}
        self._key_to_file: Dict[str, str] = {}
        self.consumed: Set[str] = set()

        idx_path = self.ckpt_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            for k, shard_name in idx_data["weight_map"].items():
                self._key_to_file[k] = shard_name
        else:
            single = self.ckpt_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"No model.safetensors or index found in {self.ckpt_dir}")
            handle = self._stack.enter_context(safe_open(str(single), framework="pt", device="cpu"))
            self._handles["model.safetensors"] = handle
            for k in handle.keys():
                self._key_to_file[k] = "model.safetensors"

    def close(self) -> None:
        self._stack.close()
        self._handles.clear()

    def __enter__(self) -> "SafetensorLoader":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def keys(self) -> Set[str]:
        return set(self._key_to_file.keys())

    def has(self, key: str) -> bool:
        return key in self._key_to_file

    def _handle_for(self, key: str):
        shard = self._key_to_file.get(key)
        if shard is None:
            raise KeyError(f"Missing weight tensor '{key}' in {self.ckpt_dir}")
        handle = self._handles.get(shard)
        if handle is None:
            shard_path = self.ckpt_dir / shard
            handle = self._stack.enter_context(safe_open(str(shard_path), framework="pt", device="cpu"))
            self._handles[shard] = handle
        return handle

    def tensor(
        self,
        key: str,
        *,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = torch.bfloat16,
    ) -> torch.Tensor:
        t = self._handle_for(key).get_tensor(key)
        self.consumed.add(key)
        if device is not None or (dtype is not None and t.dtype != dtype):
            t = t.to(device=device if device is not None else t.device, dtype=dtype if dtype is not None else t.dtype)
        return t.contiguous()

    def load_linear(
        self,
        mod: torch.nn.Linear,
        prefix: str,
        *,
        device: Union[str, torch.device],
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        with torch.no_grad():
            w = self.tensor(f"{prefix}.weight", device=device, dtype=dtype)
            if w.shape != mod.weight.shape:
                raise ValueError(
                    f"Shape mismatch for '{prefix}.weight': expected {tuple(mod.weight.shape)}, got {tuple(w.shape)}"
                )
            mod.weight.copy_(w)
            if mod.bias is not None:
                b = self.tensor(f"{prefix}.bias", device=device, dtype=dtype)
                if b.shape != mod.bias.shape:
                    raise ValueError(
                        f"Shape mismatch for '{prefix}.bias': expected {tuple(mod.bias.shape)}, got {tuple(b.shape)}"
                    )
                mod.bias.copy_(b)

    def verify_all_consumed(self, *, ignore_keys: Iterable[str] = (), ignore_prefixes: Iterable[str] = ()) -> None:
        ignored = set(ignore_keys)
        prefixes = tuple(ignore_prefixes)
        unconsumed = sorted(
            k
            for k in self._key_to_file
            if k not in self.consumed and k not in ignored and not k.startswith(prefixes)
        )
        if unconsumed:
            sample = ", ".join(unconsumed[:8])
            raise RuntimeError(
                f"{len(unconsumed)} checkpoint tensor(s) in {self.ckpt_dir} were not loaded: {sample}"
            )
