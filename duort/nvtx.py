"""Lightweight, TorchDynamo-safe NVTX range instrumentation for DuoRT."""

from __future__ import annotations

import os

import torch

_NVTX_ENABLED: bool = os.environ.get("DUORT_NVTX", "1").strip().lower() not in ("0", "false", "no", "off")


def is_nvtx_enabled() -> bool:
    """Returns True when NVTX range markers are active."""
    return _NVTX_ENABLED


def set_nvtx_enabled(enabled: bool) -> None:
    """Enables or disables Python-level NVTX range markers at runtime."""
    global _NVTX_ENABLED
    _NVTX_ENABLED = bool(enabled)


class _NvtxRange:
    __slots__ = ("_name", "_pushed")

    def __init__(self, name: str) -> None:
        self._name = name
        self._pushed = False

    def __enter__(self) -> None:
        if _NVTX_ENABLED and torch.cuda.is_available() and not torch.compiler.is_compiling():
            torch.cuda.nvtx.range_push(self._name)
            self._pushed = True

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> bool:
        if self._pushed:
            torch.cuda.nvtx.range_pop()
            self._pushed = False
        return False


def nvtx_range(name: str) -> _NvtxRange:
    """Emits an NVTX range when CUDA is available and Dynamo is not tracing."""
    return _NvtxRange(name)
