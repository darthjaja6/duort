from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from ..base import ModelRegistry


def _match_lambda0_config(config: Dict[str, Any], ckpt_dir: Optional[Path] = None) -> bool:
    del ckpt_dir
    return isinstance(config.get("qwen_config"), Mapping)


ModelRegistry.register_plugin(
    "lambda0",
    "Lambda0",
    builder=f"{__name__}.modeling:build_lambda0",
    processor=f"{__name__}.processor:Lambda0Processor",
    match=_match_lambda0_config,
)

_LAZY_EXPORTS = {
    "Lambda0ActionSpaceSpec": ".config",
    "Lambda0Config": ".config",
    "Lambda0DatasetNormalizer": ".config",
    "discretize_lambda0_state_text": ".config",
    "lambda0_smart_resize": ".config",
    "Lambda0FastHead": ".modeling",
    "Lambda0SlowBackbone": ".modeling",
    "Lambda0SlowStage": ".modeling",
    "build_lambda0": ".modeling",
    "Lambda0Processor": ".processor",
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
