import importlib
from typing import Any

from ..base import ModelRegistry

ModelRegistry.register_plugin(
    "pi05",
    builder=f"{__name__}.modeling:build_pi05",
    processor=f"{__name__}.processor:Pi05Processor",
)
ModelRegistry.register_checkpoint_converter(
    f"{__name__}.orbax:is_orbax_checkpoint_dir",
    f"{__name__}.orbax:convert_orbax_pi05_checkpoint",
    root_dir_hints=("params",),
)

_LAZY_EXPORTS = {
    "Pi05Config": ".config",
    "discretize_pi05_state": ".config",
    "encode_pi05_prompt_ids": ".config",
    "Pi05FastHead": ".modeling",
    "Pi05GemmaLayer": ".modeling",
    "Pi05SlowBackbone": ".modeling",
    "Pi05SlowStage": ".modeling",
    "build_pi05": ".modeling",
    "convert_orbax_pi05_checkpoint": ".orbax",
    "is_orbax_checkpoint_dir": ".orbax",
    "Pi05Processor": ".processor",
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
