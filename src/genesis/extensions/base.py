"""ADR-0003 v1.1 core extension contracts: NamedTuple ports, TickLifecycleBuffers, ExtensionState, ExtensionRuntime."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import numba as nb
import numpy as np

if TYPE_CHECKING:
    from genesis.config import EventSpec, SimConfig
    from genesis.core.state import WorldState
    from genesis.events import EventEngine

# Phase 3 death cause codes stored in TickLifecycleBuffers.died_cause
CAUSE_STARV = np.uint8(0)
CAUSE_AGE = np.uint8(1)
CAUSE_LOAD = np.uint8(2)
CAUSE_EXT = np.uint8(3)


class EnvPorts(NamedTuple):
    """Per-cell environment multipliers passed into step_environment_kernel_ext."""

    ext_r_mult: np.ndarray  # float64[H, W]
    ext_k_mult: np.ndarray  # float64[H, W]


class ClimateContext(NamedTuple):
    """Read-only climate_shift context passed to Hook 1 on_pre_environment (ADR-0003 §3.3)."""

    has_climate_shift: bool
    delta_t_map: np.ndarray  # float64[H, W], read-only view
    delta_m_map: np.ndarray  # float64[H, W], read-only view


class MetabolismPorts(NamedTuple):
    """Per-agent Phase 3 coupling buffers passed into _step_aging_and_metabolism_kernel."""

    ext_met_mult: np.ndarray      # float64[cap], neutral 1.0, compose *=
    ext_energy_drain: np.ndarray  # float64[cap], neutral 0.0, compose +=
    ext_mort_hazard: np.ndarray   # float64[cap], neutral 0.0, compose h_old + h_i * (1 - h_old)


class ActionPorts(NamedTuple):
    """Per-agent Phase 5 coupling buffers passed into _step_agents_kernel."""

    ext_harvest_mult: np.ndarray    # float64[cap], neutral 1.0, compose *=
    ext_move_cost_mult: np.ndarray  # float64[cap], neutral 1.0, compose *=


class TickLifecycleBuffers(NamedTuple):
    """Pre-allocated @njit batch log of Phase 3 deaths and Phase 5 births (ADR-0003 §3.2)."""

    # Filled in Phase 3 (_step_aging_and_metabolism_kernel), returns died_count: int
    died_slot: np.ndarray           # int32[cap]
    died_agent_id: np.ndarray       # int64[cap]
    died_cause: np.ndarray          # uint8[cap] (STARV=0, AGE=1, LOAD=2, EXT=3)
    died_x: np.ndarray              # int16[cap]
    died_y: np.ndarray              # int16[cap]
    # Filled in Phase 5 (_step_agents_kernel), returns born_count: int
    born_slot: np.ndarray           # int32[cap]
    born_agent_id: np.ndarray       # int64[cap]
    born_parent_a_slot: np.ndarray  # int32[cap] (strictly mother m_slot in sexual mode!)
    born_parent_b_slot: np.ndarray  # int32[cap] (strictly father f_slot in sexual mode; -1 asexual)


# 0-element singleton buffers for zero-overhead fast-path when has_extensions == False (ADR-0003 §3.8)
# Writable flag kept True so Numba types the same array signature as active buffers without readonly TypingError
_EMPTY_F64_1D = np.empty(0, dtype=np.float64)
_EMPTY_F64_2D = np.empty((0, 0), dtype=np.float64)
_EMPTY_I32_1D = np.empty(0, dtype=np.int32)
_EMPTY_I64_1D = np.empty(0, dtype=np.int64)
_EMPTY_I16_1D = np.empty(0, dtype=np.int16)
_EMPTY_U8_1D = np.empty(0, dtype=np.uint8)
_EMPTY_BOOL_1D = np.empty(0, dtype=np.bool_)

EMPTY_ENV_PORTS = EnvPorts(ext_r_mult=_EMPTY_F64_2D, ext_k_mult=_EMPTY_F64_2D)
EMPTY_MET_PORTS = MetabolismPorts(
    ext_met_mult=_EMPTY_F64_1D,
    ext_energy_drain=_EMPTY_F64_1D,
    ext_mort_hazard=_EMPTY_F64_1D,
)
EMPTY_ACTION_PORTS = ActionPorts(
    ext_harvest_mult=_EMPTY_F64_1D,
    ext_move_cost_mult=_EMPTY_F64_1D,
)
EMPTY_MATE_ELIGIBLE = _EMPTY_BOOL_1D
EMPTY_LIFECYCLE_BUFS = TickLifecycleBuffers(
    died_slot=_EMPTY_I32_1D,
    died_agent_id=_EMPTY_I64_1D,
    died_cause=_EMPTY_U8_1D,
    died_x=_EMPTY_I16_1D,
    died_y=_EMPTY_I16_1D,
    born_slot=_EMPTY_I32_1D,
    born_agent_id=_EMPTY_I64_1D,
    born_parent_a_slot=_EMPTY_I32_1D,
    born_parent_b_slot=_EMPTY_I32_1D,
)


@nb.njit(fastmath=False, parallel=False, cache=True)
def compose_hazard_prob(h_old: float, h_new: float) -> float:
    """Numerically stable commutative survival composition without IEEE-754 cancellation (ADR-0003 §3.4)."""
    if h_new <= 0.0:
        return h_old
    if h_new >= 1.0 or h_old >= 1.0:
        return 1.0
    out = h_old + h_new * (1.0 - h_old)
    return 1.0 if out > 1.0 else out


@dataclass
class TickLifecycleView:
    """Lightweight read-only view of Phase 3 deaths and Phase 5 births for hooks 3 and 5."""

    bufs: TickLifecycleBuffers
    died_count: int = 0
    born_count: int = 0


class CouplingPorts:
    """Pre-allocated owner of all ADR-0003 coupling port buffers and ledger deltas for one WorldState."""

    def __init__(self, height: int, width: int, cap: int) -> None:
        self.height = int(height)
        self.width = int(width)
        self.cap = int(cap)
        self.ext_r_mult = np.ones((self.height, self.width), dtype=np.float64)
        self.ext_k_mult = np.ones((self.height, self.width), dtype=np.float64)
        self.env = EnvPorts(ext_r_mult=self.ext_r_mult, ext_k_mult=self.ext_k_mult)

        self.ext_met_mult = np.ones(self.cap, dtype=np.float64)
        self.ext_energy_drain = np.zeros(self.cap, dtype=np.float64)
        self.ext_mort_hazard = np.zeros(self.cap, dtype=np.float64)
        self.met = MetabolismPorts(
            ext_met_mult=self.ext_met_mult,
            ext_energy_drain=self.ext_energy_drain,
            ext_mort_hazard=self.ext_mort_hazard,
        )
        self.ext_mate_eligible = np.ones(self.cap, dtype=np.bool_)

        self.ext_harvest_mult = np.ones(self.cap, dtype=np.float64)
        self.ext_move_cost_mult = np.ones(self.cap, dtype=np.float64)
        self.act = ActionPorts(
            ext_harvest_mult=self.ext_harvest_mult,
            ext_move_cost_mult=self.ext_move_cost_mult,
        )
        # Scalar food ledger deltas accumulated across hooks 1, 3, and 5
        self.food_inflow: float = 0.0
        self.food_outflow: float = 0.0

    def reset_tick_food_deltas(self) -> None:
        self.food_inflow = 0.0
        self.food_outflow = 0.0

    def reset_env(self) -> None:
        self.ext_r_mult.fill(1.0)
        self.ext_k_mult.fill(1.0)

    def reset_metabolism(self) -> None:
        self.ext_met_mult.fill(1.0)
        self.ext_energy_drain.fill(0.0)
        self.ext_mort_hazard.fill(0.0)

    def reset_matching(self) -> None:
        self.ext_mate_eligible.fill(True)

    def reset_actions(self) -> None:
        self.ext_harvest_mult.fill(1.0)
        self.ext_move_cost_mult.fill(1.0)

    def resize_agents(self, new_cap: int) -> None:
        new_cap = int(new_cap)
        if new_cap == self.cap:
            return
        self.cap = new_cap
        self.ext_met_mult = np.ones(new_cap, dtype=np.float64)
        self.ext_energy_drain = np.zeros(new_cap, dtype=np.float64)
        self.ext_mort_hazard = np.zeros(new_cap, dtype=np.float64)
        self.met = MetabolismPorts(
            ext_met_mult=self.ext_met_mult,
            ext_energy_drain=self.ext_energy_drain,
            ext_mort_hazard=self.ext_mort_hazard,
        )
        self.ext_mate_eligible = np.ones(new_cap, dtype=np.bool_)
        self.ext_harvest_mult = np.ones(new_cap, dtype=np.float64)
        self.ext_move_cost_mult = np.ones(new_cap, dtype=np.float64)
        self.act = ActionPorts(
            ext_harvest_mult=self.ext_harvest_mult,
            ext_move_cost_mult=self.ext_move_cost_mult,
        )

    def validate_env(self, state: WorldState | None = None) -> None:
        if not (np.all(np.isfinite(self.ext_r_mult)) and np.all(self.ext_r_mult >= 0.0)):
            raise ValueError("Invalid ports.ext_r_mult: must be finite and >= 0.")
        if not (np.all(np.isfinite(self.ext_k_mult)) and np.all(self.ext_k_mult >= 0.0)):
            raise ValueError("Invalid ports.ext_k_mult: must be finite and >= 0.")
        self.validate_food_deltas(state)

    def validate_food_deltas(self, state: WorldState | None = None) -> None:
        if not (np.isfinite(self.food_inflow) and self.food_inflow >= 0.0):
            raise ValueError(f"Invalid ports.food_inflow: {self.food_inflow!r}")
        if not (np.isfinite(self.food_outflow) and self.food_outflow >= 0.0):
            raise ValueError(f"Invalid ports.food_outflow: {self.food_outflow!r}")
        if state is not None:
            if not (np.all(np.isfinite(state.food)) and np.all(state.food >= 0.0)):
                raise ValueError("Invalid state.food after extension hook: must be finite and >= 0.")
            if np.any(state.food[~state.passable] != 0.0):
                raise ValueError("Invalid state.food after extension hook: non-zero food on impassable cell.")

    def validate_metabolism(self) -> None:
        if not (np.all(np.isfinite(self.ext_met_mult)) and np.all(self.ext_met_mult >= 0.0)):
            raise ValueError("Invalid ports.ext_met_mult: must be finite and >= 0.")
        if not (np.all(np.isfinite(self.ext_energy_drain)) and np.all(self.ext_energy_drain >= 0.0)):
            raise ValueError("Invalid ports.ext_energy_drain: must be finite and >= 0.")
        if not (
            np.all(np.isfinite(self.ext_mort_hazard))
            and np.all(self.ext_mort_hazard >= 0.0)
            and np.all(self.ext_mort_hazard <= 1.0)
        ):
            raise ValueError("Invalid ports.ext_mort_hazard: must be finite and in [0, 1].")

    def validate_actions(self) -> None:
        if not (np.all(np.isfinite(self.ext_harvest_mult)) and np.all(self.ext_harvest_mult >= 0.0)):
            raise ValueError("Invalid ports.ext_harvest_mult: must be finite and >= 0.")
        if not (np.all(np.isfinite(self.ext_move_cost_mult)) and np.all(self.ext_move_cost_mult > 0.0)):
            raise ValueError("Invalid ports.ext_move_cost_mult: must be finite and > 0.")


def allocate_lifecycle_buffers(cap: int) -> TickLifecycleBuffers:
    cap = int(cap)
    return TickLifecycleBuffers(
        died_slot=np.empty(cap, dtype=np.int32),
        died_agent_id=np.empty(cap, dtype=np.int64),
        died_cause=np.empty(cap, dtype=np.uint8),
        died_x=np.empty(cap, dtype=np.int16),
        died_y=np.empty(cap, dtype=np.int16),
        born_slot=np.empty(cap, dtype=np.int32),
        born_agent_id=np.empty(cap, dtype=np.int64),
        born_parent_a_slot=np.empty(cap, dtype=np.int32),
        born_parent_b_slot=np.empty(cap, dtype=np.int32),
    )


@dataclass
class ExtensionState:
    """Persistent + scratch SoA state owned by one active extension on WorldState."""

    name: str
    ext_id: int
    version: str
    state_schema_version: str
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    agent_array_defaults: dict[str, int | float | bool] = field(default_factory=dict)
    scratch: dict[str, np.ndarray] = field(default_factory=dict)
    scratch_agent_defaults: dict[str, int | float | bool] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if "__" in self.name:
            raise ValueError(f"Extension name must not contain '__': {self.name!r}")
        for key in self.arrays:
            if "__" in key:
                raise ValueError(f"Extension array key must not contain '__': {key!r}")

    def grow_agent_arrays(self, old_cap: int, new_cap: int) -> None:
        """Resize all declared persistent and scratch per-agent arrays of shape (cap, *trailing_dims)."""
        old_cap = int(old_cap)
        new_cap = int(new_cap)
        if new_cap <= old_cap:
            return
        for key, fill_val in self.agent_array_defaults.items():
            if key not in self.arrays:
                raise KeyError(f"Extension {self.name!r} agent_array_defaults key {key!r} missing from arrays.")
            arr = self.arrays[key]
            if arr.ndim < 1 or arr.shape[0] != old_cap:
                raise ValueError(
                    f"Extension {self.name!r} array {key!r} expected leading dim {old_cap}, got {arr.shape}."
                )
            new_shape = (new_cap, *arr.shape[1:])
            out = np.full(new_shape, fill_val, dtype=arr.dtype)
            out[:old_cap] = arr
            self.arrays[key] = out

        for key, fill_val in self.scratch_agent_defaults.items():
            if key not in self.scratch:
                continue
            arr = self.scratch[key]
            if arr.ndim < 1 or arr.shape[0] != old_cap:
                raise ValueError(
                    f"Extension {self.name!r} scratch {key!r} expected leading dim {old_cap}, got {arr.shape}."
                )
            new_shape = (new_cap, *arr.shape[1:])
            out = np.full(new_shape, fill_val, dtype=arr.dtype)
            out[:old_cap] = arr
            self.scratch[key] = out

    def validate_agent_lengths(self, cap: int) -> None:
        for key in self.agent_array_defaults:
            arr = self.arrays[key]
            if arr.ndim < 1 or arr.shape[0] != cap:
                raise ValueError(
                    f"Extension {self.name!r} array {key!r} leading dim {arr.shape[0]} != pool cap {cap}."
                )
        for key in self.scratch_agent_defaults:
            if key in self.scratch:
                arr = self.scratch[key]
                if arr.ndim < 1 or arr.shape[0] != cap:
                    raise ValueError(
                        f"Extension {self.name!r} scratch {key!r} leading dim {arr.shape[0]} != pool cap {cap}."
                    )


class SimulationExtension:
    """Base protocol for Epoch 1 Phase Extensions (ADR-0003 v1.1)."""

    name: str = ""
    ext_id: int = 0
    priority: int = 500
    version: str = "0.1.0"
    state_schema_version: str = "1.0"
    depends_on: tuple[str, ...] = ()
    conflicts_with: tuple[str, ...] = ()

    def parse_config(self, raw: dict[str, Any]) -> Any:
        """Parse and validate raw YAML dict for this extension (excluding 'enabled' or including it)."""
        return dict(raw)

    def validate_config(self, sim_cfg: SimConfig, ext_cfg: Any) -> None:
        """Cross-validate extension config against full SimConfig (ADR-0003 §3.7)."""

    def config_to_dict(self, ext_cfg: Any) -> dict[str, Any]:
        """Serialize parsed extension config into a JSON-compatible dictionary."""
        if isinstance(ext_cfg, dict):
            return dict(ext_cfg)
        from dataclasses import asdict, is_dataclass

        if is_dataclass(ext_cfg):
            return asdict(ext_cfg)
        raise TypeError(f"Extension {self.name!r} must implement config_to_dict for {type(ext_cfg)!r}.")

    def supported_event_kinds(self) -> tuple[str, ...]:
        """Event kinds allowed for `ext:<name>:<kind>`."""
        return ()

    def validate_event(self, ev: EventSpec, sim_cfg: SimConfig, ext_cfg: Any) -> None:
        """Validate an EventSpec of type `ext:<name>:<kind>`."""
        parts = ev.type.split(":")
        if len(parts) != 3 or parts[0] != "ext" or parts[1] != self.name:
            raise ValueError(f"Event {ev.id!r} type {ev.type!r} does not belong to extension {self.name!r}.")
        kind = parts[2]
        allowed = self.supported_event_kinds()
        if kind not in allowed:
            raise ValueError(
                f"Extension {self.name!r} does not support event kind {kind!r}; expected one of {allowed}."
            )

    def create_state(self, state: WorldState, ext_cfg: Any) -> ExtensionState:
        """Allocate fresh persistent + scratch ExtensionState buffers for WorldState."""
        return ExtensionState(
            name=self.name,
            ext_id=int(self.ext_id),
            version=self.version,
            state_schema_version=self.state_schema_version,
        )

    def restore_scratch(self, state: WorldState, ext_state: ExtensionState, ext_cfg: Any) -> None:
        """Rebuild non-serialized scratch buffers after loading a snapshot."""

    def on_init(self, state: WorldState, ext_state: ExtensionState, ext_cfg: Any) -> None:
        """Tick-0 initialization after _spawn_initial_population (must NOT mutate food/energy)."""

    def on_branch_attach(self, state: WorldState, ext_state: ExtensionState, ext_cfg: Any) -> None:
        """Attach extension to an existing tick-T snapshot during A/B branching (must NOT mutate food/energy)."""

    def on_pool_grow(self, ext_state: ExtensionState, old_cap: int, new_cap: int) -> None:
        """Synchronously resize per-agent buffers when WorldState expands its SoA pool."""
        ext_state.grow_agent_arrays(old_cap, new_cap)

    def on_pre_environment(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ports: CouplingPorts,
        ext_events: list[tuple[int, EventSpec, np.ndarray]],
        climate_ctx: ClimateContext,
        ext_cfg: Any,
    ) -> None:
        """Hook 1: process ext:<name>:* events, extracellular fields, ext_r_mult/ext_k_mult."""

    def filter_healthy_agents(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ext_cfg: Any,
        healthy_mask: np.ndarray,
    ) -> None:
        """Optional hook for `migration` (`only_healthy=True`): set `healthy_mask[slot] = False` for unhealthy agents."""

    def on_pre_metabolism(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ports: CouplingPorts,
        ext_cfg: Any,
    ) -> None:
        """Hook 2: within-host dynamics, ext_met_mult / ext_energy_drain / ext_mort_hazard."""

    def on_post_metabolism(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        lifecycle: TickLifecycleView,
        ports: CouplingPorts,
        ext_cfg: Any,
    ) -> None:
        """Hook 3: Phase 3 death cleanup/necro-effects + ext_mate_eligible before Phase 4b."""

    def on_pre_actions(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ports: CouplingPorts,
        ext_cfg: Any,
    ) -> None:
        """Hook 4: ext_harvest_mult / ext_move_cost_mult before Phase 5 Utility AI."""

    def on_post_actions(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        lifecycle: TickLifecycleView,
        ports: CouplingPorts,
        ext_cfg: Any,
    ) -> None:
        """Hook 5: Phase 5 birth inheritance + post-move spatial interactions."""

    def metric_columns(self) -> tuple[str, ...]:
        """Static tuple of unprefixed metric keys (auto-prefixed `ext_{name}_*`)."""
        return ()

    def collect_metrics(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ext_cfg: Any,
    ) -> dict[str, float | int]:
        """Return exact scalar metrics matching metric_columns()."""
        return {}

    def export_grid_overlays(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ext_cfg: Any,
    ) -> dict[str, np.ndarray]:
        """Optional 2D [H, W] float32/float64 grid overlays for sidecar ext_replay."""
        return {}

    def export_agent_overlays(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ext_cfg: Any,
    ) -> dict[str, np.ndarray]:
        """Optional 1D [n_alive] agent overlays aligned to alive_by_id[:n_alive]."""
        return {}

    def export_handover(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ext_cfg: Any,
    ) -> dict[str, np.ndarray]:
        """Optional Epoch 1 -> Epoch 2 handover arrays (default empty)."""
        return {}


class ExtensionRuntime:
    """Per-WorldState orchestrator holding active ordered extensions and pre-allocated buffers (ADR-0003 §3.2)."""

    def __init__(
        self,
        entries: list[tuple[SimulationExtension, Any]],
        height: int,
        width: int,
        cap: int,
        *,
        debug_validate: bool = False,
        bound_config: SimConfig | None = None,
    ) -> None:
        # Deterministic ordering by (priority, name)
        self.entries: list[tuple[SimulationExtension, Any]] = sorted(
            entries, key=lambda pair: (int(pair[0].priority), str(pair[0].name))
        )
        self.ports = CouplingPorts(height=height, width=width, cap=cap)
        self.lifecycle_bufs = allocate_lifecycle_buffers(cap)
        self.lifecycle_view = TickLifecycleView(bufs=self.lifecycle_bufs, died_count=0, born_count=0)
        self.debug_validate = bool(debug_validate)
        self._bound_config: SimConfig | None = bound_config
        self._metric_columns_prefixed: tuple[str, ...] = tuple(
            f"ext_{ext.name}_{col}"
            for ext, _ in self.entries
            for col in ext.metric_columns()
        )

    @property
    def active(self) -> bool:
        return bool(self.entries)

    def metric_column_names(self) -> tuple[str, ...]:
        return self._metric_columns_prefixed

    def active_extensions_manifest(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ext, ext_cfg in self.entries:
            payload = json.dumps(
                ext.config_to_dict(ext_cfg),
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
            out.append(
                {
                    "name": ext.name,
                    "ext_id": int(ext.ext_id),
                    "version": ext.version,
                    "state_schema_version": ext.state_schema_version,
                    "config_sha256": hashlib.sha256(payload).hexdigest(),
                }
            )
        return out

    def on_pool_grow(self, state: WorldState, old_cap: int, new_cap: int) -> None:
        self.ports.resize_agents(new_cap)
        self.lifecycle_bufs = allocate_lifecycle_buffers(new_cap)
        self.lifecycle_view = TickLifecycleView(bufs=self.lifecycle_bufs, died_count=0, born_count=0)
        for ext, _ in self.entries:
            ext_state = state.extensions[ext.name]
            # Avoid double-growing if ext_state was already resized externally to new_cap
            needs_grow = False
            for k in ext_state.agent_array_defaults:
                if ext_state.arrays[k].shape[0] != new_cap:
                    needs_grow = True
                    break
            if not needs_grow:
                for k in ext_state.scratch_agent_defaults:
                    if k in ext_state.scratch and ext_state.scratch[k].shape[0] != new_cap:
                        needs_grow = True
                        break
            if needs_grow:
                ext.on_pool_grow(ext_state, old_cap, new_cap)
            if self.debug_validate:
                ext_state.validate_agent_lengths(new_cap)

    def compute_healthy_mask(self, state: WorldState) -> np.ndarray:
        """Build a boolean [cap] mask where active extensions may exclude unhealthy agents (e.g. migration)."""
        mask = np.ones(state.cap, dtype=np.bool_)
        for ext, ext_cfg in self.entries:
            ext_state = state.extensions[ext.name]
            ext.filter_healthy_agents(state, ext_state, ext_cfg, mask)
        return mask

    def _validate_hook_food_conservation(
        self,
        hook_name: str,
        state: WorldState,
        food_before: float,
        in_before: float,
        out_before: float,
    ) -> None:
        self.ports.validate_food_deltas(state)
        actual_df = float(np.sum(state.food)) - food_before
        expected_df = (self.ports.food_inflow - in_before) - (self.ports.food_outflow - out_before)
        if not np.isclose(actual_df, expected_df, rtol=1e-10, atol=1e-8):
            raise ValueError(
                f"Food conservation violation in {hook_name}: actual delta={actual_df}, "
                f"ports delta={expected_df} (inflow+={self.ports.food_inflow - in_before}, "
                f"outflow+={self.ports.food_outflow - out_before})."
            )

    def run_pre_environment(
        self,
        state: WorldState,
        ext_events_by_name: dict[str, list[tuple[int, EventSpec, np.ndarray]]],
        climate_ctx: ClimateContext,
    ) -> None:
        self.ports.reset_tick_food_deltas()
        self.ports.reset_env()
        food_before = float(np.sum(state.food)) if self.debug_validate else 0.0
        for ext, ext_cfg in self.entries:
            ext_state = state.extensions[ext.name]
            evs = ext_events_by_name.get(ext.name, [])
            ext.on_pre_environment(state, ext_state, self.ports, evs, climate_ctx, ext_cfg)
        if self.debug_validate:
            self.ports.validate_env(state)
            self._validate_hook_food_conservation("on_pre_environment", state, food_before, 0.0, 0.0)

    def run_pre_metabolism(self, state: WorldState) -> None:
        self.ports.reset_metabolism()
        in_before = self.ports.food_inflow
        out_before = self.ports.food_outflow
        for ext, ext_cfg in self.entries:
            ext_state = state.extensions[ext.name]
            ext.on_pre_metabolism(state, ext_state, self.ports, ext_cfg)
        if self.debug_validate:
            self.ports.validate_metabolism()
            if self.ports.food_inflow != in_before or self.ports.food_outflow != out_before:
                raise ValueError("on_pre_metabolism must not mutate ports.food_inflow/food_outflow.")

    def run_post_metabolism(self, state: WorldState, died_count: int) -> None:
        self.lifecycle_view.died_count = int(died_count)
        self.lifecycle_view.born_count = 0
        self.ports.reset_matching()
        food_before = float(np.sum(state.food)) if self.debug_validate else 0.0
        in_before = self.ports.food_inflow
        out_before = self.ports.food_outflow
        for ext, ext_cfg in self.entries:
            ext_state = state.extensions[ext.name]
            ext.on_post_metabolism(state, ext_state, self.lifecycle_view, self.ports, ext_cfg)
        if self.debug_validate:
            self._validate_hook_food_conservation("on_post_metabolism", state, food_before, in_before, out_before)

    def run_pre_actions(self, state: WorldState) -> None:
        self.ports.reset_actions()
        in_before = self.ports.food_inflow
        out_before = self.ports.food_outflow
        for ext, ext_cfg in self.entries:
            ext_state = state.extensions[ext.name]
            ext.on_pre_actions(state, ext_state, self.ports, ext_cfg)
        if self.debug_validate:
            self.ports.validate_actions()
            if self.ports.food_inflow != in_before or self.ports.food_outflow != out_before:
                raise ValueError("on_pre_actions must not mutate ports.food_inflow/food_outflow.")

    def run_post_actions(self, state: WorldState, born_count: int) -> None:
        self.lifecycle_view.born_count = int(born_count)
        food_before = float(np.sum(state.food)) if self.debug_validate else 0.0
        in_before = self.ports.food_inflow
        out_before = self.ports.food_outflow
        for ext, ext_cfg in self.entries:
            ext_state = state.extensions[ext.name]
            ext.on_post_actions(state, ext_state, self.lifecycle_view, self.ports, ext_cfg)
        if self.debug_validate:
            self._validate_hook_food_conservation("on_post_actions", state, food_before, in_before, out_before)

    def collect_all_metrics(self, state: WorldState) -> dict[str, float | int]:
        out: dict[str, float | int] = {}
        for ext, ext_cfg in self.entries:
            cols = ext.metric_columns()
            if not cols:
                continue
            ext_state = state.extensions[ext.name]
            raw = ext.collect_metrics(state, ext_state, ext_cfg)
            for col in cols:
                if col not in raw:
                    raise KeyError(
                        f"Extension {ext.name!r} collect_metrics missing declared column {col!r}."
                    )
                out[f"ext_{ext.name}_{col}"] = raw[col]
        return out

    def collect_replay_overlays(
        self, state: WorldState
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """Collect prefixed grid (`[H, W]`) and agent (`[n_alive]`) overlays from all active extensions."""
        grids: dict[str, np.ndarray] = {}
        agents: dict[str, np.ndarray] = {}
        for ext, ext_cfg in self.entries:
            ext_state = state.extensions[ext.name]
            for k, arr in ext.export_grid_overlays(state, ext_state, ext_cfg).items():
                grids[f"{ext.name}.{k}"] = arr
            for k, arr in ext.export_agent_overlays(state, ext_state, ext_cfg).items():
                agents[f"{ext.name}.{k}"] = arr
        return grids, agents
