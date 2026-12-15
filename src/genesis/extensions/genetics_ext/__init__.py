"""Two-class 128-bit DFE extension (`genetics_ext`, ext_id = 4, priority = 200)."""

from __future__ import annotations

from genesis.extensions.genetics_ext.config import GeneticsExtConfig, GeneticsExtKernelParams
from genesis.extensions.genetics_ext.extension import GeneticsExtExtension

__all__ = ["GeneticsExtConfig", "GeneticsExtExtension", "GeneticsExtKernelParams"]
