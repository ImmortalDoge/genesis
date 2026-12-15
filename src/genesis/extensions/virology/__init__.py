"""Virology extension (`virology`, ext_id = 1, priority = 300): V1-V3 non-living replicator & MHC."""

from __future__ import annotations

from genesis.extensions.virology.config import VirologyConfig, VirologyKernelParams
from genesis.extensions.virology.extension import VirologyExtension

__all__ = ["VirologyConfig", "VirologyExtension", "VirologyKernelParams"]
