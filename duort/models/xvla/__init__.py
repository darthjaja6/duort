import importlib
from typing import Any

from ..base import ModelRegistry

ModelRegistry.register_plugin(
    "xvla",
    "XVLA",
    "x-vla",
    builder=f"{__name__}.modeling:build_xvla",
    processor=f"{__name__}.processor:XVLAProcessor",
)

_LAZY_EXPORTS = {
    "XVLAConfig": ".config",
    "resolve_xvla_domain_id": ".config",
    "DomainAwareLinear": ".modeling",
    "Florence2DaViT": ".modeling",
    "Florence2EncoderLayer": ".modeling",
    "XVLAFastHead": ".modeling",
    "XVLASlowBackbone": ".modeling",
    "XVLASlowStage": ".modeling",
    "XVLATransformerBlock": ".modeling",
    "build_xvla": ".modeling",
    "XVLAProcessor": ".processor",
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
