"""Parameterized EventEngine for scientific shocks (drought, blight, climate_shift) with m_ones caching."""

from __future__ import annotations

from typing import Any

import numpy as np

from genesis.config import ClimateConfig, EventSpec
from genesis.core.environment import (
    CLIMATE_MODE_TO_CODE,
    compute_climate_multipliers_kernel,
)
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


def _climate_shift_weight(ev: EventSpec, t: int) -> tuple[float, bool, bool]:
    """Return (weight in [0, 1], started_now, ended_now) for a climate_shift event at tick t."""
    start = ev.start_tick
    ramp = int(ev.params.get("ramp_ticks", 0))
    rec = int(ev.params.get("recovery_ticks", 0))
    permanent = bool(ev.params.get("permanent", False))

    started = t == start
    if t < start:
        return 0.0, False, False

    if permanent:
        if ramp > 0 and (t - start + 1) < ramp:
            w = float(t - start + 1) / float(ramp)
        else:
            w = 1.0
        return w, started, False

    plateau_end = start + ev.duration
    rec_end = plateau_end + rec

    if t < plateau_end:
        if ramp > 0 and (t - start + 1) < ramp:
            w = float(t - start + 1) / float(ramp)
        else:
            w = 1.0
        return w, started, False

    if rec > 0 and t < rec_end:
        peak_w = float(ev.duration) / float(ramp) if (ramp > 0 and ev.duration < ramp) else 1.0
        w = peak_w * float(rec_end - t) / float(rec + 1)
        return w, False, False

    ended = t == rec_end
    return 0.0, False, ended


class EventEngine:
    """Applies scheduled events deterministically at the start of each tick with P1a m_ones caching."""

    def __init__(self, events: list[EventSpec], width: int, height: int) -> None:
        self.events = list(events)
        self.width = width
        self.height = height
        self._masks: dict[str, np.ndarray] = {
            ev.id: build_region_mask(ev.region, width, height) for ev in self.events
        }
        # Cached read-only ones matrix for zero-allocation fast path when no events are active (P1a)
        self._m_ones = np.ones((height, width), dtype=np.float64)
        self._m_ones.setflags(write=False)
        self._clim_m_r = np.ones((height, width), dtype=np.float64)
        self._clim_m_k = np.ones((height, width), dtype=np.float64)
        self._delta_t_buf = np.zeros((height, width), dtype=np.float64)
        self._delta_m_buf = np.zeros((height, width), dtype=np.float64)
        # Read-only diagnostics for ReplayRecorder (always reset at start of apply_for_tick)
        self._last_has_climate_shift: bool = False
        self._last_has_k_eff_mod: bool = False
        self._last_active_event_mask: int = 0
        self._last_started_events: list[str] = []
        self._last_ended_events: list[str] = []

    @property
    def last_climate_maps(self) -> tuple[bool, bool, np.ndarray, np.ndarray, int]:
        """Read-only snapshot of last tick's (has_climate_shift, has_k_eff_mod, delta_t, m_r_clim, active_mask)."""
        return (
            self._last_has_climate_shift,
            self._last_has_k_eff_mod,
            self._delta_t_buf,
            self._clim_m_r,
            self._last_active_event_mask,
        )

    @property
    def last_event_transitions(self) -> tuple[list[str], list[str]]:
        """Read-only (started_events, ended_events) from the most recent apply_for_tick call."""
        return self._last_started_events, self._last_ended_events

    def apply_for_tick(
        self, state: WorldState
    ) -> tuple[np.ndarray, np.ndarray, float, float, list[str], list[str]]:
        """Compute (m_r_map, m_k_map, shock_loss, mean_delta_t, started_events, ended_events)."""
        # Mandatory reset before any early return so stale shock buffers never leak after events end
        self._last_has_climate_shift = False
        self._last_has_k_eff_mod = False
        self._last_active_event_mask = 0
        self._last_started_events = []
        self._last_ended_events = []

        if not self.events:
            return self._m_ones, self._m_ones, 0.0, 0.0, [], []

        t = state.tick
        m_r_map: np.ndarray | None = None
        m_k_map: np.ndarray | None = None
        shock_loss = 0.0
        started: list[str] = []
        ended: list[str] = []

        has_climate_shift = False
        has_k_eff_mod = False
        active_mask = 0
        climate_mode_override: str | None = None

        for ev_idx, ev in enumerate(self.events):
            mask = self._masks[ev.id]
            bit = (1 << ev_idx) if ev_idx < 16 else 0
            if ev.type == "drought":
                end_tick = ev.start_tick + ev.duration
                if t == ev.start_tick:
                    started.append(ev.id)
                if ev.start_tick <= t < end_tick:
                    if m_r_map is None:
                        m_r_map = np.ones((self.height, self.width), dtype=np.float64)
                        m_k_map = np.ones((self.height, self.width), dtype=np.float64)
                    m_r = float(ev.params.get("m_r", 0.3))
                    m_k = float(ev.params.get("m_K", 0.6))
                    m_r_map[mask] *= m_r
                    m_k_map[mask] *= m_k
                    has_k_eff_mod = True
                    active_mask |= bit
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
                    active_mask |= bit

            elif ev.type == "climate_shift":
                w, ev_start, ev_end = _climate_shift_weight(ev, t)
                if ev_start:
                    started.append(ev.id)
                if ev_end:
                    ended.append(ev.id)
                if w > 0.0:
                    if not has_climate_shift:
                        self._delta_t_buf.fill(0.0)
                        self._delta_m_buf.fill(0.0)
                        has_climate_shift = True
                    has_k_eff_mod = True
                    active_mask |= bit
                    dt_val = float(ev.params.get("delta_t", 0.0)) * w
                    dm_val = float(ev.params.get("delta_m", 0.0)) * w
                    if dt_val != 0.0:
                        self._delta_t_buf[mask] += dt_val
                    if dm_val != 0.0:
                        self._delta_m_buf[mask] += dm_val
                    if "mode" in ev.params:
                        climate_mode_override = str(ev.params["mode"])

        mean_delta_t = 0.0
        if has_climate_shift:
            clim_cfg: ClimateConfig = state.config.climate
            mode_name = climate_mode_override or clim_cfg.mode
            mode_code = CLIMATE_MODE_TO_CODE[mode_name]
            compute_climate_multipliers_kernel(
                state.temperature_base,
                state.moisture,
                state.passable,
                self._delta_t_buf,
                self._delta_m_buf,
                mode_code,
                clim_cfg.t_opt,
                clim_cfg.sigma_cold,
                clim_cfg.sigma_warm,
                clim_cfg.phi_floor,
                clim_cfg.m_min,
                clim_cfg.m_max,
                clim_cfg.beta_w,
                clim_cfg.kappa_vpd,
                clim_cfg.kappa_m,
                clim_cfg.alpha_r,
                clim_cfg.alpha_k,
                clim_cfg.k_warm,
                clim_cfg.k_cold,
                self._clim_m_r,
                self._clim_m_k,
            )
            if m_r_map is None:
                m_r_map = self._clim_m_r
                m_k_map = self._clim_m_k
            else:
                m_r_map *= self._clim_m_r
                m_k_map *= self._clim_m_k

            if np.any(state.passable):
                mean_delta_t = float(np.mean(self._delta_t_buf[state.passable]))

        self._last_has_climate_shift = has_climate_shift
        self._last_has_k_eff_mod = has_k_eff_mod
        self._last_active_event_mask = active_mask
        self._last_started_events = started
        self._last_ended_events = ended

        if m_r_map is None:
            return self._m_ones, self._m_ones, shock_loss, mean_delta_t, started, ended
        assert m_k_map is not None
        return m_r_map, m_k_map, shock_loss, mean_delta_t, started, ended
