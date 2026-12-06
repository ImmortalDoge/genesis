"""Parameterized EventEngine for scientific shocks (drought, blight)."""

from __future__ import annotations

from typing import Any

import numpy as np

from genesis.config import EventSpec
from genesis.core.state import WorldState


def build_region_mask(region: dict[str, Any], width: int, height: int) -> np.ndarray:
    """Convert an EventSpec.region dictionary into a boolean mask [H, W]."""
    kind = region.get("kind", "all")
    if kind == "all":
        return np.ones((height, width), dtype=np.bool_)
    if kind == "circle":
        cx = float(region["cx"])
        cy = float(region["cy"])
        radius = float(region["radius"])
        yy, xx = np.ogrid[:height, :width]
        return ((xx - cx) ** 2 + (yy - cy) ** 2) <= (radius**2)
    if kind == "rect":
        x0 = max(0, int(region["x0"]))
        x1 = min(width, int(region["x1"]))
        y0 = max(0, int(region["y0"]))
        y1 = min(height, int(region["y1"]))
        mask = np.zeros((height, width), dtype=np.bool_)
        mask[y0:y1, x0:x1] = True
        return mask
    raise ValueError(f"Unsupported region kind: {kind!r}")


class EventEngine:
    """Applies scheduled events deterministically at the start of each tick."""

    def __init__(self, events: list[EventSpec], width: int, height: int) -> None:
        self.events = list(events)
        self._masks: dict[str, np.ndarray] = {
            ev.id: build_region_mask(ev.region, width, height) for ev in self.events
        }

    def apply_for_tick(
        self, state: WorldState
    ) -> tuple[np.ndarray, np.ndarray, float, list[str], list[str]]:
        """Compute (m_r_map, m_k_map, shock_loss, started_events, ended_events) for state.tick."""
        h, w = state.height, state.width
        m_r_map = np.ones((h, w), dtype=np.float64)
        m_k_map = np.ones((h, w), dtype=np.float64)
        shock_loss = 0.0
        started: list[str] = []
        ended: list[str] = []

        t = state.tick
        for ev in self.events:
            mask = self._masks[ev.id]
            if ev.type == "drought":
                end_tick = ev.start_tick + ev.duration
                if t == ev.start_tick:
                    started.append(ev.id)
                if ev.start_tick <= t < end_tick:
                    m_r = float(ev.params.get("m_r", 0.3))
                    m_k = float(ev.params.get("m_K", 0.6))
                    m_r_map[mask] *= m_r
                    m_k_map[mask] *= m_k
                elif t == end_tick:
                    ended.append(ev.id)
            elif ev.type == "blight":
                if t == ev.start_tick and ev.id not in state.applied_one_shot_events:
                    frac = float(ev.params.get("destroy_fraction", 0.5))
                    destroyed = state.food[mask] * frac
                    shock_loss += float(np.sum(destroyed))
                    state.food[mask] -= destroyed
                    state.applied_one_shot_events.append(ev.id)
                    started.append(ev.id)
                    ended.append(ev.id)

        return m_r_map, m_k_map, shock_loss, started, ended
