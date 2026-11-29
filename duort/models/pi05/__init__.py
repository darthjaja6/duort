from ..base import ModelRegistry
from .config import Pi05Config, discretize_pi05_state, encode_pi05_prompt_ids
from .modeling import Pi05FastHead, Pi05GemmaLayer, Pi05SlowBackbone, Pi05SlowStage, build_pi05
from .orbax import convert_orbax_pi05_checkpoint, is_orbax_checkpoint_dir
from .processor import Pi05Processor

ModelRegistry.register_checkpoint_converter(
    is_orbax_checkpoint_dir,
    convert_orbax_pi05_checkpoint,
    root_dir_hints=("params",),
)

__all__ = [
    "Pi05Config",
    "Pi05FastHead",
    "Pi05GemmaLayer",
    "Pi05Processor",
    "Pi05SlowBackbone",
    "Pi05SlowStage",
    "build_pi05",
    "convert_orbax_pi05_checkpoint",
    "discretize_pi05_state",
    "encode_pi05_prompt_ids",
    "is_orbax_checkpoint_dir",
]
