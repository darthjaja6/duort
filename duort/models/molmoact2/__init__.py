import importlib
from typing import Any

from ..base import ModelRegistry

ModelRegistry.register_plugin(
    "molmoact2",
    "MolmoAct2ForConditionalGeneration",
    "MolmoAct2Model",
    builder=f"{__name__}.modeling:build_molmoact2",
    processor=f"{__name__}.processor:MolmoAct2Processor",
)

_LAZY_EXPORTS = {
    "MolmoAct2Config": ".config",
    "MolmoAct2FeatureNormalizer": ".config",
    "MolmoAct2RobotStats": ".config",
    "resolve_molmoact2_checkpoint": ".config",
    "MolmoAct2FastHead": ".modeling",
    "MolmoAct2SlowBackbone": ".modeling",
    "MolmoAct2SlowStage": ".modeling",
    "build_molmoact2": ".modeling",
    "MolmoAct2Processor": ".processor",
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
