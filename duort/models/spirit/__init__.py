from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from ..base import ModelRegistry


def _is_spirit_config(config: Dict[str, Any], ckpt_dir: Optional[Path] = None) -> bool:
    del ckpt_dir
    if config.get("type") == "spirit_qwen_dit_mot_cotrain":
        return True
    if config.get("format_version") == 1 and isinstance(config.get("backbone_config"), Mapping):
        return config["backbone_config"].get("model_type") == "qwen3_vl" and "expert_layers" in config
    return False


ModelRegistry.register_plugin(
    "spirit",
    "spirit-v1.8",
    "spirit_qwen_dit_mot_cotrain",
    builder=f"{__name__}.modeling:build_spirit",
    processor=f"{__name__}.processor:SpiritProcessor",
    match=_is_spirit_config,
)

_LAZY_EXPORTS = {
    "SpiritConfig": ".config",
    "discretize_spirit_state_text": ".config",
    "spirit_smart_resize": ".config",
    "SpiritFastHead": ".modeling",
    "SpiritSlowBackbone": ".modeling",
    "SpiritSlowStage": ".modeling",
    "build_spirit": ".modeling",
    "SpiritProcessor": ".processor",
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
