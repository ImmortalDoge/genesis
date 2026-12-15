"""Parameterized EventEngine for scientific shocks (drought, blight, climate_shift) with m_ones caching."""

from __future__ import annotations

from typing import Any

import numpy as np

from genesis.config import ClimateConfig, EventSpec
from genesis.core.environment import (
    CLIMATE_MODE_TO_CODE,
    compute_climate_multipliers_kernel,
)
from genesis.core.rng import RNG_EVENTS, rng_randint
from genesis.core.state import WorldState
from genesis.extensions.base import ClimateContext


def resolve_component_mask(
    target: str | int,
    component_id: np.ndarray,
    passable: np.ndarray,
) -> np.ndarray:
    """Resolve `region: {kind: component, target: 'mainland'|'island'|<int>}` into a [H, W] bool mask."""
    valid_ids = component_id[passable & (component_id > 0)]
    if valid_ids.size == 0:
        raise ValueError(f"Map has no passable connected components; cannot resolve target={target!r}.")
    uniq, counts = np.unique(valid_ids, return_counts=True)
    # Sort strictly by descending area, breaking ties by ascending component_id
    order = sorted(range(uniq.size), key=lambda i: (-int(counts[i]), int(uniq[i])))
    sorted_ids = [int(uniq[i]) for i in order]

    if isinstance(target, str):
        if target == "mainland":
            chosen = sorted_ids[0]
        elif target == "island":
            if len(sorted_ids) < 2:
                raise ValueError("Component target 'island' requires at least 2 passable components.")
            chosen = sorted_ids[1]
        else:
            raise ValueError(f"Unsupported component target string: {target!r}")
    else:
        chosen = int(target)
        if chosen not in sorted_ids:
            raise ValueError(f"Component id {chosen} not found on map (available: {sorted_ids}).")
    return passable & (component_id == chosen)


def build_region_mask(
    region: dict[str, Any],
    width: int,
    height: int,
    *,
    component_id: np.ndarray | None = None,
    passable: np.ndarray | None = None,
) -> np.ndarray:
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
    if kind == "component":
        if component_id is None or passable is None:
            raise ValueError("Component region resolution requires WorldState component_id and passable arrays.")
        return resolve_component_mask(region["target"], component_id, passable)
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
        # Lazy mask resolution for region.kind == 'component' (resolved on first apply_for_tick)
        self._masks: dict[str, np.ndarray | None] = {}
        self._target_masks: dict[str, np.ndarray | None] = {}
        for ev in self.events:
            if ev.region.get("kind", "all") == "component":
                self._masks[ev.id] = None
            else:
                self._masks[ev.id] = build_region_mask(ev.region, width, height)
            if ev.type == "migration":
                treg = ev.params["target_region"]
                if treg.get("kind", "all") == "component":
                    self._target_masks[ev.id] = None
                else:
                    self._target_masks[ev.id] = build_region_mask(treg, width, height)
        # Cached read-only ones/zeros matrices for zero-allocation fast path when no events are active (P1a)
        self._m_ones = np.ones((height, width), dtype=np.float64)
        self._m_ones.setflags(write=False)
        self._zero_map = np.zeros((height, width), dtype=np.float64)
        self._zero_map.setflags(write=False)
        self._clim_m_r = np.ones((height, width), dtype=np.float64)
        self._clim_m_k = np.ones((height, width), dtype=np.float64)
        self._delta_t_buf = np.zeros((height, width), dtype=np.float64)
        self._delta_m_buf = np.zeros((height, width), dtype=np.float64)
        self._delta_t_ro = self._delta_t_buf.view()
        self._delta_t_ro.setflags(write=False)
        self._delta_m_ro = self._delta_m_buf.view()
        self._delta_m_ro.setflags(write=False)
        # Read-only diagnostics for ReplayRecorder & ADR-0003 extensions (always reset in apply_for_tick)
        self._last_has_climate_shift: bool = False
        self._last_has_k_eff_mod: bool = False
        self._last_active_event_mask: int = 0
        self._last_started_events: list[str] = []
        self._last_ended_events: list[str] = []
        self._last_ext_events: dict[str, list[tuple[int, EventSpec, np.ndarray]]] = {}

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
    def last_climate_delta_maps(self) -> tuple[bool, np.ndarray, np.ndarray]:
        """Read-only snapshot of last tick's (has_climate_shift, delta_t_map, delta_m_map) for extensions."""
        if not self._last_has_climate_shift:
            return (False, self._zero_map, self._zero_map)
        return (True, self._delta_t_ro, self._delta_m_ro)

    @property
    def last_climate_context(self) -> ClimateContext:
        """Read-only ClimateContext passed to Hook 1 on_pre_environment (ADR-0003 §3.3)."""
        if not self._last_has_climate_shift:
            return ClimateContext(
                has_climate_shift=False,
                delta_t_map=self._zero_map,
                delta_m_map=self._zero_map,
            )
        return ClimateContext(
            has_climate_shift=True,
            delta_t_map=self._delta_t_ro,
            delta_m_map=self._delta_m_ro,
        )

    @property
    def last_ext_events(self) -> dict[str, list[tuple[int, EventSpec, np.ndarray]]]:
        """Routed `ext:<name>:<kind>` events active on the current tick: name -> [(ev_idx, ev, mask)]."""
        return self._last_ext_events

    def _get_mask(self, ev: EventSpec, state: WorldState) -> np.ndarray:
        mask = self._masks[ev.id]
        if mask is None:
            mask = build_region_mask(
                ev.region,
                self.width,
                self.height,
                component_id=state.component_id,
                passable=state.passable,
            )
            self._masks[ev.id] = mask
        return mask

    def _get_target_mask(self, ev: EventSpec, state: WorldState) -> np.ndarray:
        mask = self._target_masks[ev.id]
        if mask is None:
            mask = build_region_mask(
                ev.params["target_region"],
                self.width,
                self.height,
                component_id=state.component_id,
                passable=state.passable,
            )
            self._target_masks[ev.id] = mask
        return mask

    def _apply_migration(
        self,
        ev: EventSpec,
        state: WorldState,
        src_mask: np.ndarray,
        dst_mask: np.ndarray,
    ) -> int:
        """One-shot migration of up to `count` alive agents from src_mask to free cells in dst_mask (V0)."""
        count = int(ev.params["count"])
        only_healthy = bool(ev.params.get("only_healthy", False))
        healthy_mask: np.ndarray | None = None
        if only_healthy:
            if state._ext_runtime is not None and state._ext_runtime.active:
                healthy_mask = state._ext_runtime.compute_healthy_mask(state)
            elif state.extensions:
                from genesis.extensions.registry import REGISTRY

                healthy_mask = np.ones(state.cap, dtype=np.bool_)
                for name in sorted(state.extensions.keys()):
                    ext_state = state.extensions[name]
                    ext_obj = REGISTRY.get(name)
                    raw_cfg = (state.config.extensions or {}).get(name, {})
                    cfg_body = (
                        {k: v for k, v in raw_cfg.items() if k not in ("enabled", "class_path")}
                        if isinstance(raw_cfg, dict)
                        else {}
                    )
                    ext_obj.filter_healthy_agents(state, ext_state, ext_obj.parse_config(cfg_body), healthy_mask)

        # Candidates ordered strictly by ascending agent_id (alive_by_id[:n_alive])
        cands: list[int] = []
        for i in range(state.n_alive):
            s = int(state.alive_by_id[i])
            if not state.alive[s]:
                continue
            if not src_mask[int(state.y[s]), int(state.x[s])]:
                continue
            if healthy_mask is not None and not healthy_mask[s]:
                continue
            cands.append(s)

        if not cands:
            return 0

        # Free passable destination cells ordered deterministically (row-major y, x)
        free_ys, free_xs = np.nonzero(dst_mask & state.passable & (state.agent_count < state.max_density))
        if free_ys.size == 0:
            return 0
        free_cells = [(int(free_xs[i]), int(free_ys[i])) for i in range(free_ys.size)]

        n_move = min(count, len(cands))
        moved = 0
        # Partial Fisher-Yates without replacement via RNG_EVENTS
        for k in range(n_move):
            if not free_cells:
                break
            j = rng_randint(state.rng_states, RNG_EVENTS, k, len(cands))
            cands[k], cands[j] = cands[j], cands[k]
            slot = cands[k]

            # Pick a random currently-free destination cell
            c_idx = rng_randint(state.rng_states, RNG_EVENTS, 0, len(free_cells))
            nx, ny = free_cells[c_idx]
            ox = int(state.x[slot])
            oy = int(state.y[slot])

            state.agent_count[oy, ox] -= 1
            state.agent_count[ny, nx] += 1
            state.x[slot] = np.int16(nx)
            state.y[slot] = np.int16(ny)
            state.mem_x[slot] = np.int16(-1)
            state.mem_y[slot] = np.int16(-1)
            state.mem_food[slot] = 0.0
            state.mem_tick[slot] = np.int32(-1)
            moved += 1

            if int(state.agent_count[ny, nx]) >= int(state.max_density[ny, nx]):
                free_cells[c_idx] = free_cells[-1]
                free_cells.pop()
        return moved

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
        self._last_ext_events = {}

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
            mask = self._get_mask(ev, state)
            bit = (1 << ev_idx) if ev_idx < 16 else 0
            if ev.type.startswith("ext:"):
                ext_name = ev.type.split(":", 2)[1]
                if ev.duration <= 1:
                    if t == ev.start_tick and ev.id not in state.applied_one_shot_events:
                        self._last_ext_events.setdefault(ext_name, []).append((ev_idx, ev, mask))
                        started.append(ev.id)
                        ended.append(ev.id)
                        active_mask |= bit
                else:
                    end_tick = ev.start_tick + ev.duration
                    if t == ev.start_tick:
                        started.append(ev.id)
                    if ev.start_tick <= t < end_tick:
                        self._last_ext_events.setdefault(ext_name, []).append((ev_idx, ev, mask))
                        active_mask |= bit
                    elif t == end_tick:
                        ended.append(ev.id)
                continue

            if ev.type == "migration":
                if t == ev.start_tick and ev.id not in state.applied_one_shot_events:
                    dst_mask = self._get_target_mask(ev, state)
                    self._apply_migration(ev, state, mask, dst_mask)
                    state.applied_one_shot_events.append(ev.id)
                    started.append(ev.id)
                    ended.append(ev.id)
                    active_mask |= bit
                continue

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
