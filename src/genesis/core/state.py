"""WorldState (SoA pool, ascending free-slot heap, ledgers, canonical state hash)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numba as nb
import numpy as np

from genesis.config import SimConfig
from genesis.core.genetics import (
    GENE_STORAGE,
    NUM_GENES,
    energy_max_from_gene,
    reflect_01,
)
from genesis.core.rng import RNG_AGENTS, init_rng_streams, rng_normal, rng_randint
from genesis.worldgen.presets import MapData, generate_preset_map

ACTION_FORAGE = 0
ACTION_MOVE = 1
ACTION_REPRODUCE = 2
ACTION_REST = 3
ACTION_NONE = 255

# 8 Moore directions ordered clockwise (N, NE, E, SE, S, SW, W, NW) so +/-1 mod 8 is +/-45 deg
DX_8 = np.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=np.int16)
DY_8 = np.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=np.int16)


@nb.njit(fastmath=False, parallel=False)
def heap_pop_min(heap: np.ndarray, size: int) -> tuple[int, int]:
    """Pop minimum free slot index from binary min-heap in O(log cap)."""
    top = int(heap[0])
    size -= 1
    if size > 0:
        last = heap[size]
        idx = 0
        while True:
            left = 2 * idx + 1
            if left >= size:
                break
            right = left + 1
            smallest = left
            if right < size and heap[right] < heap[left]:
                smallest = right
            if heap[smallest] < last:
                heap[idx] = heap[smallest]
                idx = smallest
            else:
                break
        heap[idx] = last
    return top, size


@nb.njit(fastmath=False, parallel=False)
def heap_push(heap: np.ndarray, size: int, val: int) -> int:
    """Push freed slot index into binary min-heap in O(log cap)."""
    idx = size
    size += 1
    while idx > 0:
        parent = (idx - 1) >> 1
        if val < heap[parent]:
            heap[idx] = heap[parent]
            idx = parent
        else:
            break
    heap[idx] = np.int32(val)
    return size


@dataclass
class FoodLedger:
    # Last tick deltas
    tick_regen: float = 0.0
    tick_harvested: float = 0.0
    tick_cap_clip_loss: float = 0.0
    tick_shock_loss: float = 0.0
    # Cumulative totals
    cum_regen: float = 0.0
    cum_harvested: float = 0.0
    cum_cap_clip_loss: float = 0.0
    cum_shock_loss: float = 0.0

    def record_tick(
        self,
        regen: float,
        harvested: float,
        cap_clip_loss: float,
        shock_loss: float,
    ) -> None:
        self.tick_regen = float(regen)
        self.tick_harvested = float(harvested)
        self.tick_cap_clip_loss = float(cap_clip_loss)
        self.tick_shock_loss = float(shock_loss)
        self.cum_regen += self.tick_regen
        self.cum_harvested += self.tick_harvested
        self.cum_cap_clip_loss += self.tick_cap_clip_loss
        self.cum_shock_loss += self.tick_shock_loss

    def to_array(self) -> np.ndarray:
        return np.array(
            [
                self.tick_regen,
                self.tick_harvested,
                self.tick_cap_clip_loss,
                self.tick_shock_loss,
                self.cum_regen,
                self.cum_harvested,
                self.cum_cap_clip_loss,
                self.cum_shock_loss,
            ],
            dtype=np.float64,
        )


@dataclass
class EnergyLedger:
    # Last tick deltas
    tick_harvested_energy: float = 0.0
    tick_assimilation_loss: float = 0.0
    tick_external_inflow: float = 0.0
    tick_metabolism_burn: float = 0.0
    tick_move_burn: float = 0.0
    tick_repro_overhead: float = 0.0
    tick_death_loss: float = 0.0
    # Cumulative totals
    cum_harvested_energy: float = 0.0
    cum_assimilation_loss: float = 0.0
    cum_external_inflow: float = 0.0
    cum_metabolism_burn: float = 0.0
    cum_move_burn: float = 0.0
    cum_repro_overhead: float = 0.0
    cum_death_loss: float = 0.0

    def record_tick(
        self,
        harvested_energy: float,
        assimilation_loss: float,
        external_inflow: float,
        metabolism_burn: float,
        move_burn: float,
        repro_overhead: float,
        death_loss: float,
    ) -> None:
        self.tick_harvested_energy = float(harvested_energy)
        self.tick_assimilation_loss = float(assimilation_loss)
        self.tick_external_inflow = float(external_inflow)
        self.tick_metabolism_burn = float(metabolism_burn)
        self.tick_move_burn = float(move_burn)
        self.tick_repro_overhead = float(repro_overhead)
        self.tick_death_loss = float(death_loss)
        self.cum_harvested_energy += self.tick_harvested_energy
        self.cum_assimilation_loss += self.tick_assimilation_loss
        self.cum_external_inflow += self.tick_external_inflow
        self.cum_metabolism_burn += self.tick_metabolism_burn
        self.cum_move_burn += self.tick_move_burn
        self.cum_repro_overhead += self.tick_repro_overhead
        self.cum_death_loss += self.tick_death_loss

    def to_array(self) -> np.ndarray:
        return np.array(
            [
                self.tick_harvested_energy,
                self.tick_assimilation_loss,
                self.tick_external_inflow,
                self.tick_metabolism_burn,
                self.tick_move_burn,
                self.tick_repro_overhead,
                self.tick_death_loss,
                self.cum_harvested_energy,
                self.cum_assimilation_loss,
                self.cum_external_inflow,
                self.cum_metabolism_burn,
                self.cum_move_burn,
                self.cum_repro_overhead,
                self.cum_death_loss,
            ],
            dtype=np.float64,
        )


@dataclass
class TickStats:
    tick: int = 0
    n_alive: int = 0
    births: int = 0
    deaths_starvation: int = 0
    deaths_age: int = 0
    act_forage: int = 0
    act_move: int = 0
    act_reproduce: int = 0
    act_rest: int = 0
    total_food: float = 0.0
    total_energy: float = 0.0
    mean_energy: float = 0.0
    mean_age: float = 0.0
    mean_generation: float = 0.0
    death_age_sum: int = 0
    active_lineages: int = 0
    pool_full_hit: bool = False


@dataclass
class WorldState:
    config: SimConfig
    tick: int
    width: int
    height: int
    # Static map fields
    biome_id: np.ndarray        # uint8[H, W]
    k_base: np.ndarray          # float64[H, W]
    r_base: np.ndarray          # float64[H, W]
    max_density: np.ndarray     # int32[H, W]
    move_cost_mult: np.ndarray  # float64[H, W]
    passable: np.ndarray        # bool[H, W]
    # Dynamic map fields
    food: np.ndarray            # float64[H, W]
    k_eff: np.ndarray           # float64[H, W]
    r_eff: np.ndarray           # float64[H, W]
    agent_count: np.ndarray     # int32[H, W]
    # Agent SoA pool (fixed length cap)
    agent_id: np.ndarray        # int64[cap]
    alive: np.ndarray           # bool[cap]
    x: np.ndarray               # int16[cap]
    y: np.ndarray               # int16[cap]
    energy: np.ndarray          # float64[cap]
    age: np.ndarray             # int32[cap]
    last_action: np.ndarray     # uint8[cap]
    heading: np.ndarray         # int8[cap]
    mem_x: np.ndarray           # int16[cap]
    mem_y: np.ndarray           # int16[cap]
    mem_food: np.ndarray        # float64[cap]
    mem_tick: np.ndarray        # int32[cap]
    genome: np.ndarray          # float64[cap, 5]
    lineage_id: np.ndarray      # int64[cap]
    parent_id: np.ndarray       # int64[cap]
    generation: np.ndarray      # int32[cap]
    birth_tick: np.ndarray      # int32[cap]
    birth_x: np.ndarray         # int16[cap]
    birth_y: np.ndarray         # int16[cap]
    birth_biome: np.ndarray     # uint8[cap]
    # Pool bookkeeping
    free_slots: np.ndarray      # int32[cap] min-heap in [:n_free]
    n_free: int
    n_alive: int
    next_agent_id: int
    # 4 independent xoshiro256** PRNG streams
    rng_states: np.ndarray      # uint64[4, 4]
    # Closed accounting ledgers
    food_ledger: FoodLedger = field(default_factory=FoodLedger)
    energy_ledger: EnergyLedger = field(default_factory=EnergyLedger)
    # Bookkeeping for one-shot events (e.g. blight)
    applied_one_shot_events: list[str] = field(default_factory=list)
    # Initial food total for cumulative verification
    initial_food_total: float = 0.0

    @property
    def cap(self) -> int:
        return int(self.alive.shape[0])

    def total_food(self) -> float:
        return float(np.sum(self.food))

    def total_energy(self) -> float:
        return float(np.sum(self.energy[self.alive]))


def _spawn_initial_population(state: WorldState, map_data: MapData) -> float:
    """Spawn N0 initial agents via RNG_AGENTS into spawn_groups respecting max_density."""
    cfg = state.config
    n0 = cfg.population.initial_count
    if n0 == 0:
        return 0.0

    groups = map_data.spawn_groups
    n_groups = len(groups)
    total_e0 = 0.0

    g_cfg = cfg.genetics
    for idx in range(n0):
        group_coords = groups[idx % n_groups]
        m = group_coords.shape[0]
        # Find a cell in this spawn group with agent_count < max_density
        chosen_y = -1
        chosen_x = -1
        for _ in range(256):
            pick = int(rng_randint(state.rng_states, RNG_AGENTS, 0, m))
            cy = int(group_coords[pick, 0])
            cx = int(group_coords[pick, 1])
            if state.agent_count[cy, cx] < state.max_density[cy, cx]:
                chosen_y, chosen_x = cy, cx
                break
        if chosen_y < 0:
            # Deterministic fallback scan over group cells, then any passable cell
            for pick in range(m):
                cy = int(group_coords[pick, 0])
                cx = int(group_coords[pick, 1])
                if state.agent_count[cy, cx] < state.max_density[cy, cx]:
                    chosen_y, chosen_x = cy, cx
                    break
        if chosen_y < 0:
            for cy in range(state.height):
                for cx in range(state.width):
                    if state.passable[cy, cx] and state.agent_count[cy, cx] < state.max_density[cy, cx]:
                        chosen_y, chosen_x = cy, cx
                        break
                if chosen_y >= 0:
                    break
        if chosen_y < 0:
            raise RuntimeError(
                f"Cannot spawn initial agent {idx}/{n0}: map density capacity exhausted."
            )

        slot, state.n_free = heap_pop_min(state.free_slots, state.n_free)
        aid = state.next_agent_id
        state.next_agent_id += 1

        # Draw 5 independent genes ~ N(init_mean, init_std) reflected into [0, 1]
        for k in range(NUM_GENES):
            val = g_cfg.init_mean + g_cfg.init_std * float(
                rng_normal(state.rng_states, RNG_AGENTS)
            )
            state.genome[slot, k] = float(reflect_01(val))

        e_max = float(
            energy_max_from_gene(
                state.genome[slot, GENE_STORAGE], g_cfg.e_max_min, g_cfg.e_max_span
            )
        )
        e0 = cfg.population.init_energy_frac * e_max
        age0 = int(rng_randint(state.rng_states, RNG_AGENTS, 0, cfg.population.init_max_age + 1))
        heading0 = int(rng_randint(state.rng_states, RNG_AGENTS, 0, 8))

        state.agent_id[slot] = aid
        state.alive[slot] = True
        state.x[slot] = chosen_x
        state.y[slot] = chosen_y
        state.energy[slot] = e0
        state.age[slot] = age0
        state.last_action[slot] = ACTION_NONE
        state.heading[slot] = heading0
        state.mem_x[slot] = -1
        state.mem_y[slot] = -1
        state.mem_food[slot] = 0.0
        state.mem_tick[slot] = -1
        state.lineage_id[slot] = aid
        state.parent_id[slot] = -1
        state.generation[slot] = 0
        state.birth_tick[slot] = 0
        state.birth_x[slot] = chosen_x
        state.birth_y[slot] = chosen_y
        state.birth_biome[slot] = state.biome_id[chosen_y, chosen_x]

        state.agent_count[chosen_y, chosen_x] += 1
        state.n_alive += 1
        total_e0 += e0

    return total_e0


def create_initial_state(config: SimConfig) -> WorldState:
    """Create tick-0 WorldState from validated SimConfig."""
    config.validate()
    map_data = generate_preset_map(config.map, r_multiplier=config.r_multiplier)
    cap = config.population.pool_capacity
    h, w = map_data.height, map_data.width

    free_slots = np.arange(cap, dtype=np.int32)
    rng_states = init_rng_streams(config.sim_seed)
    food = map_data.k_base.copy()

    state = WorldState(
        config=config,
        tick=0,
        width=w,
        height=h,
        biome_id=map_data.biome_id,
        k_base=map_data.k_base,
        r_base=map_data.r_base,
        max_density=map_data.max_density,
        move_cost_mult=map_data.move_cost_mult,
        passable=map_data.passable,
        food=food,
        k_eff=map_data.k_base.copy(),
        r_eff=map_data.r_base.copy(),
        agent_count=np.zeros((h, w), dtype=np.int32),
        agent_id=np.full(cap, -1, dtype=np.int64),
        alive=np.zeros(cap, dtype=np.bool_),
        x=np.zeros(cap, dtype=np.int16),
        y=np.zeros(cap, dtype=np.int16),
        energy=np.zeros(cap, dtype=np.float64),
        age=np.zeros(cap, dtype=np.int32),
        last_action=np.full(cap, ACTION_NONE, dtype=np.uint8),
        heading=np.full(cap, -1, dtype=np.int8),
        mem_x=np.full(cap, -1, dtype=np.int16),
        mem_y=np.full(cap, -1, dtype=np.int16),
        mem_food=np.zeros(cap, dtype=np.float64),
        mem_tick=np.full(cap, -1, dtype=np.int32),
        genome=np.zeros((cap, NUM_GENES), dtype=np.float64),
        lineage_id=np.full(cap, -1, dtype=np.int64),
        parent_id=np.full(cap, -1, dtype=np.int64),
        generation=np.zeros(cap, dtype=np.int32),
        birth_tick=np.zeros(cap, dtype=np.int32),
        birth_x=np.zeros(cap, dtype=np.int16),
        birth_y=np.zeros(cap, dtype=np.int16),
        birth_biome=np.zeros(cap, dtype=np.uint8),
        free_slots=free_slots,
        n_free=cap,
        n_alive=0,
        next_agent_id=0,
        rng_states=rng_states,
        initial_food_total=float(np.sum(food)),
    )

    total_e0 = _spawn_initial_population(state, map_data)
    # Record tick-0 initial energy as external_inflow_0 for closed cumulative EnergyLedger
    state.energy_ledger.record_tick(
        harvested_energy=0.0,
        assimilation_loss=0.0,
        external_inflow=total_e0,
        metabolism_burn=0.0,
        move_burn=0.0,
        repro_overhead=0.0,
        death_loss=0.0,
    )
    return state


def _canonical_bytes(arr: np.ndarray) -> bytes:
    """Return canonical little-endian bytes, normalizing -0.0 -> +0.0 and forbidding NaN."""
    a = np.ascontiguousarray(arr)
    if np.issubdtype(a.dtype, np.floating):
        if np.isnan(a).any():
            raise ValueError("NaN detected while computing canonical state hash.")
        a = a.copy()
        a[a == 0.0] = 0.0
    return a.tobytes()


def compute_state_hash(state: WorldState) -> str:
    """Compute canonical SHA-256 hash of full simulation state (excluding chronicle & metrics)."""
    h = hashlib.sha256()
    h.update(np.int64(state.tick).tobytes())
    h.update(np.int32(state.n_free).tobytes())
    h.update(np.int32(state.n_alive).tobytes())
    h.update(np.int64(state.next_agent_id).tobytes())

    for arr in (
        state.biome_id,
        state.food,
        state.k_eff,
        state.r_eff,
        state.agent_count,
        state.agent_id,
        state.alive,
        state.x,
        state.y,
        state.energy,
        state.age,
        state.last_action,
        state.heading,
        state.mem_x,
        state.mem_y,
        state.mem_food,
        state.mem_tick,
        state.genome,
        state.lineage_id,
        state.parent_id,
        state.generation,
        state.birth_tick,
        state.birth_x,
        state.birth_y,
        state.birth_biome,
        state.free_slots[: state.n_free],
        state.rng_states,
        state.food_ledger.to_array(),
        state.energy_ledger.to_array(),
    ):
        h.update(_canonical_bytes(arr))

    for ev_id in sorted(state.applied_one_shot_events):
        h.update(ev_id.encode("utf-8"))
        h.update(b"\x00")

    return h.hexdigest()
