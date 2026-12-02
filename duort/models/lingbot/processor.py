from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from ..hub import load_hf_tokenizer
from ..processing import LeRobotPolicyProcessor
from .config import (
    DEFAULT_LINGBOT_CAMERAS,
    LingBotConfig,
    encode_lingbot_prompt_ids,
    resolve_lingbot_tokenizer_repo,
)


class LingBotProcessor(LeRobotPolicyProcessor):
    """Observation preprocessor and state/action normalizer for LingBot-VLA 2.0 checkpoints."""

    default_discrete_state: bool = False
    default_slow_state_input: bool = False

    def __init__(
        self,
        config: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
    ) -> None:
        if discrete_state_override is True:
            raise ValueError("LingBot-VLA2 does not support discrete state prompt tokenization (--discrete-state)")
        super().__init__(
            config,
            ckpt_dir,
            discrete_state_override=discrete_state_override,
            embodiment_tag=embodiment_tag,
        )
        if not self.camera_keys:
            cams = config.get("cameras")
            if isinstance(cams, (list, tuple)) and cams:
                self.camera_keys = tuple(str(c) for c in cams)
            else:
                self.camera_keys = DEFAULT_LINGBOT_CAMERAS
        self.ckpt_dir = ckpt_dir
        self.use_qwen3_chat_template = bool(config.get("use_qwen3_chat_template", True))
        self.base_prompt_len = int(config.get("tokenizer_max_length", config.get("prompt_len", LingBotConfig.prompt_len)))
        self.tokenizer_repo = resolve_lingbot_tokenizer_repo(config)
        self._tokenizer: Any = None

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = load_hf_tokenizer(self.tokenizer_repo, checkpoint_dir=self.ckpt_dir)
        return self._tokenizer

    def prompt_capacity_for(self, instruction: str) -> int:
        tok = self._get_tokenizer()
        ids = encode_lingbot_prompt_ids(
            tok,
            instruction,
            use_qwen3_chat_template=self.use_qwen3_chat_template,
        )
        raw_len = len(ids) + 8
        return max(self.base_prompt_len, ((raw_len + 7) // 8) * 8)
