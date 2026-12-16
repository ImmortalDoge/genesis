"""Backward-compatible alias to `genesis.platform.analytics` (exact same module object)."""

from __future__ import annotations

import sys

import genesis.platform.analytics as _platform_analytics

sys.modules[__name__] = _platform_analytics
