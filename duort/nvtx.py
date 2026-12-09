"""Lightweight, TorchDynamo-safe NVTX range instrumentation for DuoRT."""

from __future__ import annotations

from contextlib import contextmanager
import os
from typing import Iterator

import torch

_NVTX_ENABLED: bool = os.environ.get("DUORT_NVTX", "1").strip().lower() not in ("0", "false", "no", "off")


def is_nvtx_enabled() -> bool:
    """Returns True when NVTX range markers are active."""
    return _NVTX_ENABLED


def set_nvtx_enabled(enabled: bool) -> None:
    """Enables or disables Python-level NVTX range markers at runtime."""
    global _NVTX_ENABLED
    _NVTX_ENABLED = bool(enabled)


@contextmanager
def nvtx_range(name: str) -> Iterator[None]:
    """Emits an NVTX range when CUDA is available and Dynamo is not tracing."""
    if not _NVTX_ENABLED or not torch.cuda.is_available() or torch.compiler.is_compiling():
        yield
        return
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()
