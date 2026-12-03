import importlib
from typing import Any

from ..base import ModelRegistry

ModelRegistry.register_plugin(
    "gr00t_n1_7",
    "Gr00tN1d7",
    "gr00t_n1d7",
    "gr00t_n1_5",
    "GR00T_N1_5",
    "gr00t",
    builder=f"{__name__}.modeling:build_gr00t",
    processor=f"{__name__}.processor:GR00TProcessor",
)

_LAZY_EXPORTS = {
    "GR00TConfig": ".config",
    "canonicalize_gr00t_embodiment_tag": ".config",
    "is_gr00t_n17_config": ".config",
    "resolve_gr00t_embodiment": ".config",
    "resolve_gr00t_processor_dir": ".config",
    "CategoryLinear": ".modeling",
    "GR00TDiTBlock": ".modeling",
    "GR00TFastHead": ".modeling",
    "GR00TSlowBackbone": ".modeling",
    "GR00TSlowStage": ".modeling",
    "Qwen3DecoderLayer": ".modeling",
    "VLSelfAttnBlock": ".modeling",
    "build_gr00t": ".modeling",
    "GR00TProcessor": ".processor",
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
