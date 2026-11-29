from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from ..hub import load_hf_tokenizer
from ..processing import LeRobotPolicyProcessor
from .config import SmolVLAConfig, _SMOLVLM_TOKENIZER_REPO


class SmolVLAProcessor(LeRobotPolicyProcessor):
    """Observation preprocessor and state/action normalizer for Hugging Face SmolVLA checkpoints."""

    default_discrete_state: bool = False
    default_slow_state_input: bool = True

    def __init__(
        self,
        config: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
    ) -> None:
        if discrete_state_override is True:
            raise ValueError("SmolVLA does not support discrete state prompt tokenization (--discrete-state)")
        super().__init__(
            config,
            ckpt_dir,
            discrete_state_override=discrete_state_override,
            embodiment_tag=embodiment_tag,
        )
        self.ckpt_dir = ckpt_dir
        self.tokenizer_repo = str(config.get("tokenizer_repo", _SMOLVLM_TOKENIZER_REPO))
        self._tokenizer: Any = None

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = load_hf_tokenizer(self.tokenizer_repo, checkpoint_dir=self.ckpt_dir)
        return self._tokenizer

    def prompt_capacity_for(self, instruction: str) -> int:
        tok = self._get_tokenizer()
        raw_len = len(tok.encode(instruction).ids) + 8
        return max(SmolVLAConfig.prompt_len, ((raw_len + 7) // 8) * 8)
