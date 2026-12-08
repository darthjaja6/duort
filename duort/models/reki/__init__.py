from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Dict, Optional

from ..base import ModelRegistry


def _match_reki_config(config: Dict[str, Any], ckpt_dir: Optional[Path] = None) -> bool:
    if "vlm_model_id" in config and "action_expert_hidden_size" in config:
        return True
    if ckpt_dir is not None and (ckpt_dir / "reki_inference.json").is_file():
        return True
    return False


ModelRegistry.register_plugin(
    "reki",
    "Reki",
    "RekiPolicy",
    builder=f"{__name__}.modeling:build_reki",
    processor=f"{__name__}.processor:RekiProcessor",
    match=_match_reki_config,
)
ModelRegistry.register_checkpoint_converter(
    detect_fn=f"{__name__}.config:detect_reki_raw_checkpoint",
    convert_fn=f"{__name__}.config:convert_reki_raw_checkpoint",
)

_LAZY_EXPORTS = {
    "CAMERA_ROLE_TOKEN_IDS": ".config",
    "RekiConfig": ".config",
    "RekiInferenceSpec": ".config",
    "RekiStatsStore": ".config",
    "euler_xyz_to_rotvec": ".config",
    "format_reki_prompt_text": ".config",
    "is_reki_config": ".config",
    "rotvec_to_euler_xyz": ".config",
    "RekiFastHead": ".modeling",
    "RekiSlowBackbone": ".modeling",
    "RekiSlowStage": ".modeling",
    "build_reki": ".modeling",
    "RekiProcessor": ".processor",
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
