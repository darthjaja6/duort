import importlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

from ..base import ModelRegistry


_LINGBOT_KEY_PREFIXES = ("model.qwenvl_with_expert.", "qwenvl_with_expert.")


def _match_lingbot_checkpoint(config: Dict[str, Any], ckpt_dir: Optional[Path]) -> bool:
    """Matches upstream LingBot-VLA2 checkpoints whose ``config.json`` omits ``model_type``."""
    if config.get("vlm_family") != "qwen3_vl":
        return False
    if ckpt_dir is not None:
        idx_path = ckpt_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            weight_map = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
            return any(str(k).startswith(_LINGBOT_KEY_PREFIXES) for k in weight_map)
        single_path = ckpt_dir / "model.safetensors"
        if single_path.is_file():
            from safetensors import safe_open

            with safe_open(str(single_path), framework="pt", device="cpu") as f:
                return any(str(k).startswith(_LINGBOT_KEY_PREFIXES) for k in f.keys())
        return False
    return "model_type" not in config and "architectures" not in config


ModelRegistry.register_plugin(
    "lingbot_vla_v2",
    "lingbotvla",
    "LingbotVlaV2Policy",
    "lingbot",
    builder=f"{__name__}.modeling:build_lingbot",
    processor=f"{__name__}.processor:LingBotProcessor",
    match=_match_lingbot_checkpoint,
)

_LAZY_EXPORTS = {
    "LingBotConfig": ".config",
    "encode_lingbot_prompt_ids": ".config",
    "LingBotAdaRMSNorm": ".modeling",
    "LingBotExpertLayer": ".modeling",
    "LingBotFastHead": ".modeling",
    "LingBotSlowBackbone": ".modeling",
    "LingBotSlowStage": ".modeling",
    "LingBotSparseMoE": ".modeling",
    "Qwen3VLDecoderLayer": ".modeling",
    "build_lingbot": ".modeling",
    "LingBotProcessor": ".processor",
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    mod_rel = _LAZY_EXPORTS.get(name)
    if mod_rel is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_rel, __name__)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
