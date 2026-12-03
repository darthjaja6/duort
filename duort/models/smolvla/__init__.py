import importlib
from typing import Any

from ..base import ModelRegistry

ModelRegistry.register_plugin(
    "smolvla",
    builder=f"{__name__}.modeling:build_smolvla",
    processor=f"{__name__}.processor:SmolVLAProcessor",
)

_LAZY_EXPORTS = {
    "SmolVLAConfig": ".config",
    "SmolVLAExpertLayer": ".modeling",
    "SmolVLAFastHead": ".modeling",
    "SmolVLASlowBackbone": ".modeling",
    "SmolVLASlowStage": ".modeling",
    "SmolVLMSlowLayer": ".modeling",
    "build_smolvla": ".modeling",
    "SmolVLAProcessor": ".processor",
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
