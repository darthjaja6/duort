from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch

from ..hub import load_hf_tokenizer
from ..processing import LeRobotPolicyProcessor
from .config import _PALIGEMMA_TOKENIZER_REPO, discretize_pi05_state, encode_pi05_prompt_ids


class Pi05Processor(LeRobotPolicyProcessor):
    """Observation preprocessor and state/action normalizer for LeRobot & OpenPI pi0.5 checkpoints."""

    default_discrete_state: bool = True
    default_slow_state_input: bool = False

    def __init__(
        self,
        config: Dict[str, Any],
        ckpt_dir: Path,
        *,
        discrete_state_override: Optional[bool] = None,
        embodiment_tag: Optional[str] = None,
    ) -> None:
        super().__init__(
            config,
            ckpt_dir,
            discrete_state_override=discrete_state_override,
            embodiment_tag=embodiment_tag,
        )
        self.ckpt_dir = ckpt_dir
        in_feats = config.get("input_features", {})
        state_feat = in_feats.get("observation.state", {}) if isinstance(in_feats, dict) else {}
        self.max_state_dim = (
            int(state_feat["shape"][0])
            if isinstance(state_feat, dict) and "shape" in state_feat and state_feat["shape"]
            else int(config.get("max_state_dim", 32))
        )
        self.tokenizer_repo = str(config.get("tokenizer_repo", _PALIGEMMA_TOKENIZER_REPO))
        self._tokenizer: Any = None

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = load_hf_tokenizer(self.tokenizer_repo, checkpoint_dir=self.ckpt_dir)
        return self._tokenizer

    def prompt_capacity_for(self, instruction: str) -> int:
        tok = self._get_tokenizer()
        cleaned = instruction.strip().replace("_", " ").replace("\n", " ")
        if self.discrete_state_input:
            worst_norm_st = torch.full((self.max_state_dim,), 2.0, dtype=torch.float32)
            text = f"Task: {cleaned}, State: {discretize_pi05_state(worst_norm_st, self.max_state_dim)};\nAction: "
        else:
            text = f"{cleaned}\n"
        raw_len = len(encode_pi05_prompt_ids(tok, text)) + 8
        return ((raw_len + 7) // 8) * 8
