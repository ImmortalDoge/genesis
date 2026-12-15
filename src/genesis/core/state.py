"""WorldState v2.0 (SoA pool, ascending free-slot heap, O(N) alive_by_id, O(1) lineage_counts, ledgers, canonical hash)."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numba as nb
import numpy as np

from genesis.config import SimConfig
from genesis.core.genetics import (
    GENE_STORAGE,
    NUM_GENES,
    energy_max_from_gene,
    reflect_01,
    sample_temperament,
)
from genesis.core.pedigree import IBD_BUF_CAP, PEDIGREE_MAX_ID
from genesis.core.recessive_load import init_founder_chromosomes
from genesis.core.rng import (
    PURPOSE_GENE_BASE,
    PURPOSE_HEADING,
    PURPOSE_INIT_AGE,
    PURPOSE_SEX,
    RNG_SPAWN,
    agent_normal,
    agent_u64,
    init_rng_streams,
    rng_randint,
)
from genesis.worldgen.generator import generate_map
from genesis.worldgen.presets import MapData

ACTION_FORAGE = 0
ACTION_MOVE = 1
ACTION_REPRODUCE = 2
ACTION_REST = 3
ACTION_SHARE = 4
ACTION_NONE = 255

# 8 Moore directions ordered clockwise (N, NE, E, SE, S, SW, W, NW) so +/-1 mod 8 is +/-45 deg
DX_8 = np.array([0, 1, 1, 1, 0, -1, -1, -1], dtype=np.int16)
DY_8 = np.array([-1, -1, 0, 1, 1, 1, 0, -1], dtype=np.int16)
SQRT2 = math.sqrt(2.0)
DIR8_STEP_MULT = np.array(
    [1.0, SQRT2, 1.0, SQRT2, 1.0, SQRT2, 1.0, SQRT2],
    dtype=np.float64,
)


class KernelParams(NamedTuple):
    """Packed scalar parameters passed into @njit simulation kernels (v2.0)."""

    sim_seed_u64: np.uint64
    geometry_octile: bool
    no_corner_cutting: bool
    m0: float
    c_v: float
    c_s_load: float
    c_s_cap: float
    c_soc_eff: float
    r_min: float
    r_span: float
    e_max_min: float
    e_max_span: float
    move_base_max: float
    move_base_span: float
    harvest_max: float
    harvest_span: float
    conv_eff: float
    rest_discount: float
    p_mut: float
    sigma_mut: float
    maturity_age: int
    senescence_age: int
    hard_max_age: int
    gompertz_b: float
    gompertz_gamma: float
    e_repro_min: float
    e_repro_span: float
    repro_e_max_cap_frac: float
    cooldown_max: int
    phi_min: float
    phi_span: float
    e_overhead: float
    temperament_std: float
    temperament_clip: float
    repro_sexual: bool
    mate_choice_avoid_kin: bool
    alpha_m: float
    post_repro_age_eff: int
    inbreeding_mode: int  # 0=off, 1=recessive_load, 2=pedigree_ibd
    mu_del: float
    h_dom: float
    s_met: float
    s_mort: float
    ibd_kappa_f: float
    ibd_b_lethal: float
    ibd_max_depth: int
    # v0.2c pheromones / proto-roads
    pheromones_enabled: bool
    trail_max: float
    log_1_plus_tmax: float
    q_forage: float
    q_move: float
    f_trail_min: float
    w_trail: float
    beta_trail: float
    road_discount: float
    k_road: float
    # v0.2c 3-phase aging & compensators
    aging_three_phase: bool
    aging_compensator: bool
    juvenile_harvest_floor: float
    elder_harvest_floor: float
    elder_harvest_slope: float
    elder_met_slope: float
    # v0.2c kin altruism (ACTION_SHARE)
    kin_altruism_enabled: bool
    w_share: float
    kin_r_min: float
    kin_ibd_depth: int
    theta_need: float
    theta_donor: float
    theta_donor_elder: float
    elder_cost_discount: float
    share_frac: float
    eta_share: float
    metabolism_enabled: bool
    h_plan: int
    k_patch: float
    e_ref: float
    w_f: float
    w_m: float
    w_r: float
    w_rest: float
    w_crowd: float
    w_dist: float
    margin: float
    u_explore_max: float
    p_straight: float
    lambda_mem: float
    f_mem_min: float


def build_kernel_params(cfg: SimConfig) -> KernelParams:
    g = cfg.genetics
    lc = cfg.lifecycle
    rep = cfg.reproduction
    ag = cfg.aging
    ph = cfg.pheromones
    ka = cfg.kin_altruism
    d = cfg.decision
    c_soc_eff = g.c_soc if (ph.enabled or ka.enabled) else 0.0
    inb_map = {"off": 0, "recessive_load": 1, "pedigree_ibd": 2}
    post_repro_eff = ag.post_repro_age if ag.mode == "three_phase" else lc.hard_max_age
    return KernelParams(
        sim_seed_u64=np.uint64(int(cfg.sim_seed) & 0xFFFFFFFFFFFFFFFF),
        geometry_octile=(cfg.geometry.mode == "octile_sqrt2"),
        no_corner_cutting=bool(cfg.geometry.no_corner_cutting),
        m0=g.m0,
        c_v=g.c_v,
        c_s_load=g.c_s_load,
        c_s_cap=g.c_s_cap,
        c_soc_eff=c_soc_eff,
        r_min=g.r_min,
        r_span=g.r_span,
        e_max_min=g.e_max_min,
        e_max_span=g.e_max_span,
        move_base_max=g.move_base_max,
        move_base_span=g.move_base_span,
        harvest_max=g.harvest_max,
        harvest_span=g.harvest_span,
        conv_eff=g.conv_eff,
        rest_discount=g.rest_discount,
        p_mut=g.p_mut,
        sigma_mut=g.sigma_mut,
        maturity_age=lc.maturity_age,
        senescence_age=lc.senescence_age,
        hard_max_age=lc.hard_max_age,
        gompertz_b=lc.gompertz_b,
        gompertz_gamma=lc.gompertz_gamma,
        e_repro_min=rep.e_repro_min,
        e_repro_span=rep.e_repro_span,
        repro_e_max_cap_frac=rep.repro_e_max_cap_frac,
        cooldown_max=rep.cooldown_max,
        phi_min=rep.phi_min,
        phi_span=rep.phi_span,
        e_overhead=rep.e_overhead,
        temperament_std=rep.temperament_std,
        temperament_clip=rep.temperament_clip,
        repro_sexual=(rep.mode == "sexual"),
        mate_choice_avoid_kin=(rep.mate_choice == "avoid_close_kin"),
        alpha_m=rep.alpha_m,
        post_repro_age_eff=post_repro_eff,
        inbreeding_mode=inb_map[g.inbreeding_effect_mode],
        mu_del=g.mu_del,
        h_dom=g.h_dom,
        s_met=g.s_met,
        s_mort=g.s_mort,
        ibd_kappa_f=g.ibd_kappa_f,
        ibd_b_lethal=g.ibd_b_lethal,
        ibd_max_depth=g.ibd_max_depth,
        pheromones_enabled=bool(ph.enabled),
        trail_max=ph.trail_max,
        log_1_plus_tmax=math.log(1.0 + ph.trail_max),
        q_forage=ph.q_forage,
        q_move=ph.q_move,
        f_trail_min=ph.f_trail_min,
        w_trail=ph.w_trail,
        beta_trail=ph.beta_trail,
        road_discount=ph.road_discount,
        k_road=ph.k_road,
        aging_three_phase=(ag.mode == "three_phase"),
        aging_compensator=bool(ag.compensator_enabled),
        juvenile_harvest_floor=ag.juvenile_harvest_floor,
        elder_harvest_floor=ag.elder_harvest_floor,
        elder_harvest_slope=ag.elder_harvest_slope,
        elder_met_slope=ag.elder_met_slope,
        kin_altruism_enabled=bool(ka.enabled),
        w_share=ka.w_share,
        kin_r_min=ka.r_min,
        kin_ibd_depth=ka.ibd_depth,
        theta_need=ka.theta_need,
        theta_donor=ka.theta_donor,
        theta_donor_elder=ka.theta_donor_elder,
        elder_cost_discount=ka.elder_cost_discount,
        share_frac=ka.share_frac,
        eta_share=ka.eta_share,
        metabolism_enabled=lc.metabolism_enabled,
        h_plan=d.h_plan,
        k_patch=d.k_patch,
        e_ref=d.e_ref,
        w_f=d.w_f,
        w_m=d.w_m,
        w_r=d.w_r,
        w_rest=d.w_rest,
        w_crowd=d.w_crowd,
        w_dist=d.w_dist,
        margin=d.margin,
        u_explore_max=d.u_explore_max,
        p_straight=d.p_straight,
        lambda_mem=d.lambda_mem,
        f_mem_min=d.f_mem_min,
    )


@nb.njit(fastmath=False, parallel=False, cache=True)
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


@nb.njit(fastmath=False, parallel=False, cache=True)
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
    tick_ext_inflow: float = 0.0
    tick_ext_outflow: float = 0.0
    # Cumulative totals
    cum_regen: float = 0.0
    cum_harvested: float = 0.0
    cum_cap_clip_loss: float = 0.0
    cum_shock_loss: float = 0.0
    cum_ext_inflow: float = 0.0
    cum_ext_outflow: float = 0.0

    def record_tick(
        self,
        regen: float,
        harvested: float,
        cap_clip_loss: float,
        shock_loss: float,
        ext_inflow: float = 0.0,
        ext_outflow: float = 0.0,
    ) -> None:
        self.tick_regen = float(regen)
        self.tick_harvested = float(harvested)
        self.tick_cap_clip_loss = float(cap_clip_loss)
        self.tick_shock_loss = float(shock_loss)
        self.tick_ext_inflow = float(ext_inflow)
        self.tick_ext_outflow = float(ext_outflow)
        self.cum_regen += self.tick_regen
        self.cum_harvested += self.tick_harvested
        self.cum_cap_clip_loss += self.tick_cap_clip_loss
        self.cum_shock_loss += self.tick_shock_loss
        self.cum_ext_inflow += self.tick_ext_inflow
        self.cum_ext_outflow += self.tick_ext_outflow

    def to_array(self, *, include_ext: bool = False) -> np.ndarray:
        vals = [
            self.tick_regen,
            self.tick_harvested,
            self.tick_cap_clip_loss,
            self.tick_shock_loss,
            self.cum_regen,
            self.cum_harvested,
            self.cum_cap_clip_loss,
            self.cum_shock_loss,
        ]
        if include_ext:
            vals.extend(
                [
                    self.tick_ext_inflow,
                    self.tick_ext_outflow,
                    self.cum_ext_inflow,
                    self.cum_ext_outflow,
                ]
            )
        return np.array(vals, dtype=np.float64)

    def to_dict(self, *, include_ext: bool = False) -> dict[str, float]:
        d = {
            "tick_regen": float(self.tick_regen),
            "tick_harvested": float(self.tick_harvested),
            "tick_cap_clip_loss": float(self.tick_cap_clip_loss),
            "tick_shock_loss": float(self.tick_shock_loss),
            "cum_regen": float(self.cum_regen),
            "cum_harvested": float(self.cum_harvested),
            "cum_cap_clip_loss": float(self.cum_cap_clip_loss),
            "cum_shock_loss": float(self.cum_shock_loss),
        }
        if include_ext:
            d["tick_ext_inflow"] = float(self.tick_ext_inflow)
            d["tick_ext_outflow"] = float(self.tick_ext_outflow)
            d["cum_ext_inflow"] = float(self.cum_ext_inflow)
            d["cum_ext_outflow"] = float(self.cum_ext_outflow)
        return d


@dataclass
class EnergyLedger:
    # Last tick deltas
    tick_harvested_energy: float = 0.0
    tick_assimilation_loss: float = 0.0
    tick_external_inflow: float = 0.0
    tick_metabolism_burn: float = 0.0
    tick_move_burn: float = 0.0
    tick_repro_overhead: float = 0.0
    tick_share_loss: float = 0.0
    tick_death_loss: float = 0.0
    tick_ext_energy_drain: float = 0.0
    # Cumulative totals
    cum_harvested_energy: float = 0.0
    cum_assimilation_loss: float = 0.0
    cum_external_inflow: float = 0.0
    cum_metabolism_burn: float = 0.0
    cum_move_burn: float = 0.0
    cum_repro_overhead: float = 0.0
    cum_share_loss: float = 0.0
    cum_death_loss: float = 0.0
    cum_ext_energy_drain: float = 0.0

    def record_tick(
        self,
        harvested_energy: float,
        assimilation_loss: float,
        external_inflow: float,
        metabolism_burn: float,
        move_burn: float,
        repro_overhead: float,
        death_loss: float,
        share_loss: float = 0.0,
        ext_energy_drain: float = 0.0,
    ) -> None:
        self.tick_harvested_energy = float(harvested_energy)
        self.tick_assimilation_loss = float(assimilation_loss)
        self.tick_external_inflow = float(external_inflow)
        self.tick_metabolism_burn = float(metabolism_burn)
        self.tick_move_burn = float(move_burn)
        self.tick_repro_overhead = float(repro_overhead)
        self.tick_share_loss = float(share_loss)
        self.tick_death_loss = float(death_loss)
        self.tick_ext_energy_drain = float(ext_energy_drain)
        self.cum_harvested_energy += self.tick_harvested_energy
        self.cum_assimilation_loss += self.tick_assimilation_loss
        self.cum_external_inflow += self.tick_external_inflow
        self.cum_metabolism_burn += self.tick_metabolism_burn
        self.cum_move_burn += self.tick_move_burn
        self.cum_repro_overhead += self.tick_repro_overhead
        self.cum_share_loss += self.tick_share_loss
        self.cum_death_loss += self.tick_death_loss
        self.cum_ext_energy_drain += self.tick_ext_energy_drain

    def to_array(self, *, include_ext: bool = False) -> np.ndarray:
        vals = [
            self.tick_harvested_energy,
            self.tick_assimilation_loss,
            self.tick_external_inflow,
            self.tick_metabolism_burn,
            self.tick_move_burn,
            self.tick_repro_overhead,
            self.tick_share_loss,
            self.tick_death_loss,
            self.cum_harvested_energy,
            self.cum_assimilation_loss,
            self.cum_external_inflow,
            self.cum_metabolism_burn,
            self.cum_move_burn,
            self.cum_repro_overhead,
            self.cum_share_loss,
            self.cum_death_loss,
        ]
        if include_ext:
            vals.extend([self.tick_ext_energy_drain, self.cum_ext_energy_drain])
        return np.array(vals, dtype=np.float64)

    def to_dict(self, *, include_ext: bool = False) -> dict[str, float]:
        d = {
            "tick_harvested_energy": float(self.tick_harvested_energy),
            "tick_assimilation_loss": float(self.tick_assimilation_loss),
            "tick_external_inflow": float(self.tick_external_inflow),
            "tick_metabolism_burn": float(self.tick_metabolism_burn),
            "tick_move_burn": float(self.tick_move_burn),
            "tick_repro_overhead": float(self.tick_repro_overhead),
            "tick_share_loss": float(self.tick_share_loss),
            "tick_death_loss": float(self.tick_death_loss),
            "cum_harvested_energy": float(self.cum_harvested_energy),
            "cum_assimilation_loss": float(self.cum_assimilation_loss),
            "cum_external_inflow": float(self.cum_external_inflow),
            "cum_metabolism_burn": float(self.cum_metabolism_burn),
            "cum_move_burn": float(self.cum_move_burn),
            "cum_repro_overhead": float(self.cum_repro_overhead),
            "cum_share_loss": float(self.cum_share_loss),
            "cum_death_loss": float(self.cum_death_loss),
        }
        if include_ext:
            d["tick_ext_energy_drain"] = float(self.tick_ext_energy_drain)
            d["cum_ext_energy_drain"] = float(self.cum_ext_energy_drain)
        return d


@dataclass
class TickStats:
    tick: int = 0
    n_alive: int = 0
    births: int = 0
    deaths_starvation: int = 0
    deaths_age: int = 0
    deaths_load: int = 0
    deaths_ext: int = 0
    ext_energy_drain: float = 0.0
    act_forage: int = 0
    act_move: int = 0
    act_reproduce: int = 0
    act_share: int = 0
    act_rest: int = 0
    share_events: int = 0
    share_energy_total: float = 0.0
    share_loss: float = 0.0
    total_food: float = 0.0
    total_energy: float = 0.0
    mean_energy: float = 0.0
    mean_age: float = 0.0
    mean_generation: float = 0.0
    death_age_sum: int = 0
    active_lineages: int = 0
    pool_full_hit: bool = False
    mean_delta_t: float = 0.0
    sex_ratio_f: float = 0.0
    mate_pairs: int = 0
    mean_inbreeding_f: float = 0.0
    mean_n_hom: float = 0.0
    mean_n_het: float = 0.0
    mean_trail: float = 0.0
    max_trail: float = 0.0
    # Optional single-pass gene summary populated in @njit (P1a)
    mean_genes: tuple[float, ...] | None = None
    std_genes: tuple[float, ...] | None = None
    # ADR-0003 extension scalar metrics (`ext_{name}_{col}`)
    ext_metrics: dict[str, float | int] = field(default_factory=dict)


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
    # v0.1b physical layers & connectivity
    elevation: np.ndarray         # float64[H, W]
    temperature_base: np.ndarray  # float64[H, W]
    moisture: np.ndarray          # float64[H, W]
    river_mask: np.ndarray        # bool[H, W]
    component_id: np.ndarray      # int32[H, W]
    # Dynamic map fields
    food: np.ndarray            # float64[H, W]
    k_eff: np.ndarray           # float64[H, W]
    r_eff: np.ndarray           # float64[H, W]
    agent_count: np.ndarray     # int32[H, W]
    trail: np.ndarray           # float64[H, W] (v0.2c pheromones / proto-roads)
    # Agent SoA pool (length cap)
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
    genome: np.ndarray          # float64[cap, 7]
    sex: np.ndarray             # uint8[cap] (0=F, 1=M)
    repro_cooldown: np.ndarray  # int16[cap]
    temperament: np.ndarray     # float32[cap]
    lineage_id: np.ndarray      # int64[cap]
    parent_a_id: np.ndarray     # int64[cap]
    parent_b_id: np.ndarray     # int64[cap]
    inbreeding_f: np.ndarray    # float32[cap]
    chrom_a: np.ndarray         # uint64[cap]
    chrom_b: np.ndarray         # uint64[cap]
    generation: np.ndarray      # int32[cap]
    birth_tick: np.ndarray      # int32[cap]
    birth_x: np.ndarray         # int16[cap]
    birth_y: np.ndarray         # int16[cap]
    birth_biome: np.ndarray     # uint8[cap]
    # Compact flat PedigreeTable (indexed by agent_id < next_agent_id; 12 B/birth)
    ped_parent_a: np.ndarray    # int32[ped_cap]
    ped_parent_b: np.ndarray    # int32[ped_cap]
    ped_f: np.ndarray           # float32[ped_cap]
    # Pool bookkeeping
    free_slots: np.ndarray      # int32[cap] min-heap in [:n_free]
    n_free: int
    n_alive: int
    next_agent_id: int
    # 5 independent xoshiro256** PRNG streams
    rng_states: np.ndarray      # uint64[5, 4]
    # P1a O(N) alive_by_id & O(1) lineage_counts bookkeeping
    alive_by_id: np.ndarray     # int32[cap] strictly sorted by agent_id in [:n_alive]
    order_buf: np.ndarray       # int32[cap] reusable activation-order buffer
    lineage_counts: np.ndarray  # int32[max_lin] active agent count per founder lineage_id
    # Non-serialized zero-allocation @njit working buffers (v0.2b/c)
    trail_tmp: np.ndarray       # float64[H, W]
    cell_head: np.ndarray       # int32[H * W]
    agent_next: np.ndarray      # int32[cap]
    mate_slot: np.ndarray       # int32[cap]
    mate_ready: np.ndarray      # bool[cap]
    repro_paired_done: np.ndarray  # bool[cap]
    ibd_nodes: np.ndarray       # int32[128]
    ibd_phi: np.ndarray         # float64[128, 128]
    active_lineages: int = 0
    # Closed accounting ledgers
    food_ledger: FoodLedger = field(default_factory=FoodLedger)
    energy_ledger: EnergyLedger = field(default_factory=EnergyLedger)
    # Bookkeeping for one-shot events (e.g. blight)
    applied_one_shot_events: list[str] = field(default_factory=list)
    # Initial food total for cumulative verification
    initial_food_total: float = 0.0
    # Sync guard to detect external manual state mutations in unit tests
    _bookkeeping_n_alive: int = -1
    _bookkeeping_next_agent_id: int = -1
    # ADR-0003 pluggable extension states (empty dict when no extensions are active)
    extensions: dict[str, Any] = field(default_factory=dict)
    _ext_runtime: Any = None

    @property
    def cap(self) -> int:
        return int(self.alive.shape[0])

    def total_food(self) -> float:
        return float(np.sum(self.food))

    def total_energy(self) -> float:
        return float(np.sum(self.energy[self.alive]))


def rebuild_bookkeeping(state: WorldState) -> None:
    """Rebuild `alive_by_id`, `lineage_counts`, and `active_lineages` from primary SoA arrays."""
    alive_slots = np.flatnonzero(state.alive).astype(np.int32)
    if alive_slots.size > 1:
        order = np.argsort(state.agent_id[alive_slots], kind="mergesort")
        alive_slots = alive_slots[order].astype(np.int32)
    n = int(alive_slots.size)
    if state.alive_by_id.shape[0] < state.cap:
        state.alive_by_id = np.empty(state.cap, dtype=np.int32)
    if state.order_buf.shape[0] < state.cap:
        state.order_buf = np.empty(state.cap, dtype=np.int32)
    if n > 0:
        state.alive_by_id[:n] = alive_slots
        max_lin = int(np.max(state.lineage_id[alive_slots]))
        needed = max(state.lineage_counts.shape[0], max_lin + 1, 16)
        if needed > state.lineage_counts.shape[0]:
            state.lineage_counts = np.zeros(needed, dtype=np.int32)
        else:
            state.lineage_counts.fill(0)
        lids = state.lineage_id[alive_slots]
        valid = lids >= 0
        if np.any(valid):
            np.add.at(state.lineage_counts, lids[valid], 1)
        state.active_lineages = int(np.count_nonzero(state.lineage_counts))
    else:
        state.lineage_counts.fill(0)
        state.active_lineages = 0
    state._bookkeeping_n_alive = state.n_alive
    state._bookkeeping_next_agent_id = state.next_agent_id


def grow_pool_if_needed(state: WorldState, *, ext_runtime: Any = None) -> bool:
    """Expand SoA pool capacity by 2x (up to max_pool_capacity) when pool_auto_grow is enabled.

    Returns True if pool was grown. Preserves min-heap invariant of `free_slots`.
    """
    pop_cfg = state.config.population
    if not pop_cfg.pool_auto_grow:
        return False
    old_cap = state.cap
    if old_cap >= pop_cfg.max_pool_capacity:
        return False
    # Trigger growth before pool fills so reproduction isn't artificially starved below max_pool_capacity
    if state.n_free >= state.n_alive + 64:
        return False

    new_cap = min(pop_cfg.max_pool_capacity, max(old_cap * 2, state.n_alive * 2 + 256))
    if new_cap <= old_cap:
        return False

    def _grow_1d(arr: np.ndarray, fill_val: int | float | bool) -> np.ndarray:
        out = np.full(new_cap, fill_val, dtype=arr.dtype)
        out[:old_cap] = arr
        return out

    state.agent_id = _grow_1d(state.agent_id, -1)
    state.alive = _grow_1d(state.alive, False)
    state.x = _grow_1d(state.x, 0)
    state.y = _grow_1d(state.y, 0)
    state.energy = _grow_1d(state.energy, 0.0)
    state.age = _grow_1d(state.age, 0)
    state.last_action = _grow_1d(state.last_action, ACTION_NONE)
    state.heading = _grow_1d(state.heading, -1)
    state.mem_x = _grow_1d(state.mem_x, -1)
    state.mem_y = _grow_1d(state.mem_y, -1)
    state.mem_food = _grow_1d(state.mem_food, 0.0)
    state.mem_tick = _grow_1d(state.mem_tick, -1)
    state.repro_cooldown = _grow_1d(state.repro_cooldown, 0)
    state.temperament = _grow_1d(state.temperament, np.float32(1.0))
    state.sex = _grow_1d(state.sex, np.uint8(0))
    state.inbreeding_f = _grow_1d(state.inbreeding_f, np.float32(0.0))
    state.chrom_a = _grow_1d(state.chrom_a, np.uint64(0))
    state.chrom_b = _grow_1d(state.chrom_b, np.uint64(0))
    state.lineage_id = _grow_1d(state.lineage_id, -1)
    state.parent_a_id = _grow_1d(state.parent_a_id, -1)
    state.parent_b_id = _grow_1d(state.parent_b_id, -1)
    state.generation = _grow_1d(state.generation, 0)
    state.birth_tick = _grow_1d(state.birth_tick, 0)
    state.birth_x = _grow_1d(state.birth_x, 0)
    state.birth_y = _grow_1d(state.birth_y, 0)
    state.birth_biome = _grow_1d(state.birth_biome, 0)

    new_genome = np.zeros((new_cap, NUM_GENES), dtype=np.float64)
    new_genome[:old_cap] = state.genome
    state.genome = new_genome

    new_alive_by_id = np.empty(new_cap, dtype=np.int32)
    new_alive_by_id[: state.n_alive] = state.alive_by_id[: state.n_alive]
    state.alive_by_id = new_alive_by_id
    state.order_buf = np.empty(new_cap, dtype=np.int32)
    state.agent_next = np.full(new_cap, -1, dtype=np.int32)
    state.mate_slot = np.full(new_cap, -1, dtype=np.int32)
    state.mate_ready = np.zeros(new_cap, dtype=np.bool_)
    state.repro_paired_done = np.zeros(new_cap, dtype=np.bool_)

    # Append new slots [old_cap, new_cap) to min-heap (all strictly larger than existing slots)
    new_free = np.empty(new_cap, dtype=np.int32)
    new_free[: state.n_free] = state.free_slots[: state.n_free]
    n_added = new_cap - old_cap
    new_free[state.n_free : state.n_free + n_added] = np.arange(old_cap, new_cap, dtype=np.int32)
    state.free_slots = new_free
    state.n_free += n_added

    # ADR-0003: synchronously resize extension buffers and agent arrays
    rt = ext_runtime if ext_runtime is not None else state._ext_runtime
    if rt is not None:
        rt.on_pool_grow(state, old_cap, new_cap)
    elif state.extensions:
        for ext_state in state.extensions.values():
            ext_state.grow_agent_arrays(old_cap, new_cap)

    return True


def grow_pedigree_if_needed(state: WorldState) -> bool:
    """Grow flat PedigreeTable on Python tick boundary before births can overflow ped_cap."""
    if state.next_agent_id >= PEDIGREE_MAX_ID - max(state.n_alive, 1):
        raise OverflowError(
            f"PedigreeTable next_agent_id ({state.next_agent_id}) approaching int32 limit ({PEDIGREE_MAX_ID})."
        )
    old_cap = int(state.ped_parent_a.shape[0])
    if state.next_agent_id + state.n_alive < old_cap:
        return False
    new_cap = max(old_cap * 2, state.next_agent_id + state.n_alive + 256)
    new_pa = np.full(new_cap, -1, dtype=np.int32)
    new_pb = np.full(new_cap, -1, dtype=np.int32)
    new_f = np.zeros(new_cap, dtype=np.float32)
    new_pa[:old_cap] = state.ped_parent_a
    new_pb[:old_cap] = state.ped_parent_b
    new_f[:old_cap] = state.ped_f
    state.ped_parent_a = new_pa
    state.ped_parent_b = new_pb
    state.ped_f = new_f
    return True


def _pick_free_cell_o1(
    coords: np.ndarray,
    active_len: int,
    state: WorldState,
) -> tuple[int, int, int]:
    """Pick a cell with remaining capacity from `coords[:active_len]` in amortized O(1) via RNG_SPAWN."""
    while active_len > 0:
        pick = int(rng_randint(state.rng_states, RNG_SPAWN, 0, active_len))
        cy = int(coords[pick, 0])
        cx = int(coords[pick, 1])
        if state.passable[cy, cx] and state.agent_count[cy, cx] < state.max_density[cy, cx]:
            if state.agent_count[cy, cx] + 1 >= state.max_density[cy, cx]:
                # Will become full after placement; swap with last and shrink
                active_len -= 1
                if pick < active_len:
                    coords[pick, 0] = coords[active_len, 0]
                    coords[pick, 1] = coords[active_len, 1]
            return cy, cx, active_len
        # Already full (e.g. filled by another overlapping group): remove in O(1)
        active_len -= 1
        if pick < active_len:
            coords[pick, 0] = coords[active_len, 0]
            coords[pick, 1] = coords[active_len, 1]
    return -1, -1, 0


def _spawn_initial_population(state: WorldState, map_data: MapData) -> float:
    """Spawn N0 founders in O(N + H*W) using RNG_SPAWN for placement and SplitMix64(tick=0) for traits."""
    cfg = state.config
    n0 = cfg.population.initial_count
    if n0 == 0:
        return 0.0

    # Pre-collect mutable per-group available cell arrays (O(H*W) total)
    grp_arrays: list[np.ndarray] = []
    grp_lens: list[int] = []
    for raw_grp in map_data.spawn_groups:
        if raw_grp.shape[0] > 0:
            ys = raw_grp[:, 0]
            xs = raw_grp[:, 1]
            ok = state.passable[ys, xs] & (state.agent_count[ys, xs] < state.max_density[ys, xs])
            arr = raw_grp[ok].astype(np.int32, copy=True)
        else:
            arr = np.empty((0, 2), dtype=np.int32)
        grp_arrays.append(arr)
        grp_lens.append(int(arr.shape[0]))
    n_groups = len(grp_arrays)

    # Lazy global fallback pool of all passable cells with free density capacity
    fallback_arr: np.ndarray | None = None
    fallback_len = 0

    total_e0 = 0.0
    g_cfg = cfg.genetics
    rep_cfg = cfg.reproduction
    sim_seed_u64 = np.uint64(int(cfg.sim_seed) & 0xFFFFFFFFFFFFFFFF)
    u_tick0 = np.uint64(0)
    age_mod = np.uint64(cfg.population.init_max_age + 1)

    for idx in range(n0):
        g_idx = idx % n_groups
        chosen_y, chosen_x, grp_lens[g_idx] = _pick_free_cell_o1(
            grp_arrays[g_idx], grp_lens[g_idx], state
        )
        if chosen_y < 0:
            if fallback_arr is None:
                mask = state.passable & (state.agent_count < state.max_density)
                fallback_arr = np.argwhere(mask).astype(np.int32)
                fallback_len = int(fallback_arr.shape[0])
            chosen_y, chosen_x, fallback_len = _pick_free_cell_o1(
                fallback_arr, fallback_len, state
            )
        if chosen_y < 0:
            raise RuntimeError(
                f"Cannot spawn initial agent {idx}/{n0}: map density capacity exhausted."
            )

        slot, state.n_free = heap_pop_min(state.free_slots, state.n_free)
        aid = state.next_agent_id
        state.next_agent_id += 1
        aid_u64 = np.uint64(aid)

        # Counter-based founder traits via SplitMix64(sim_seed, tick=0, aid, purpose)
        for k in range(NUM_GENES):
            base_p = PURPOSE_GENE_BASE + np.uint64(4 * k)
            z = float(
                agent_normal(
                    sim_seed_u64,
                    u_tick0,
                    aid_u64,
                    base_p + np.uint64(2),
                    base_p + np.uint64(3),
                )
            )
            state.genome[slot, k] = float(reflect_01(g_cfg.init_mean + g_cfg.init_std * z))

        e_max = float(
            energy_max_from_gene(
                state.genome[slot, GENE_STORAGE], g_cfg.e_max_min, g_cfg.e_max_span
            )
        )
        e0 = cfg.population.init_energy_frac * e_max
        age0 = int(agent_u64(sim_seed_u64, u_tick0, aid_u64, PURPOSE_INIT_AGE) % age_mod)
        sex0 = int(agent_u64(sim_seed_u64, u_tick0, aid_u64, PURPOSE_SEX) & np.uint64(1))
        heading0 = int(agent_u64(sim_seed_u64, u_tick0, aid_u64, PURPOSE_HEADING) & np.uint64(7))
        temp0 = float(
            sample_temperament(
                sim_seed_u64,
                u_tick0,
                aid_u64,
                rep_cfg.temperament_std,
                rep_cfg.temperament_clip,
            )
        )
        ca0, cb0 = init_founder_chromosomes(sim_seed_u64, aid_u64, g_cfg.init_load_freq)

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
        state.sex[slot] = np.uint8(sex0)
        state.repro_cooldown[slot] = 0
        state.temperament[slot] = np.float32(temp0)
        state.lineage_id[slot] = aid
        state.parent_a_id[slot] = -1
        state.parent_b_id[slot] = -1
        state.inbreeding_f[slot] = np.float32(0.0)
        state.chrom_a[slot] = ca0
        state.chrom_b[slot] = cb0
        state.generation[slot] = 0
        state.birth_tick[slot] = 0
        state.birth_x[slot] = chosen_x
        state.birth_y[slot] = chosen_y
        state.birth_biome[slot] = state.biome_id[chosen_y, chosen_x]

        state.ped_parent_a[aid] = np.int32(-1)
        state.ped_parent_b[aid] = np.int32(-1)
        state.ped_f[aid] = np.float32(0.0)

        state.alive_by_id[state.n_alive] = np.int32(slot)
        state.lineage_counts[aid] += 1
        if state.lineage_counts[aid] == 1:
            state.active_lineages += 1

        state.agent_count[chosen_y, chosen_x] += 1
        state.n_alive += 1
        total_e0 += e0

    state._bookkeeping_n_alive = state.n_alive
    state._bookkeeping_next_agent_id = state.next_agent_id
    return total_e0


def create_initial_state(config: SimConfig) -> WorldState:
    """Create tick-0 WorldState from validated SimConfig."""
    config.validate()
    map_data = generate_map(
        config.map,
        r_multiplier=config.r_multiplier,
        initial_count=config.population.initial_count,
        no_corner_cutting=config.geometry.no_corner_cutting,
    )
    cap = config.population.pool_capacity
    n0 = config.population.initial_count
    h, w = map_data.height, map_data.width

    free_slots = np.arange(cap, dtype=np.int32)
    rng_states = init_rng_streams(config.sim_seed)
    food = map_data.k_base.copy()
    ped_cap = max(65_536, 4 * cap, n0 + 256)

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
        elevation=map_data.elevation,
        temperature_base=map_data.temperature_base,
        moisture=map_data.moisture,
        river_mask=map_data.river_mask,
        component_id=map_data.component_id,
        food=food,
        k_eff=map_data.k_base.copy(),
        r_eff=map_data.r_base.copy(),
        agent_count=np.zeros((h, w), dtype=np.int32),
        trail=np.zeros((h, w), dtype=np.float64),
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
        sex=np.zeros(cap, dtype=np.uint8),
        repro_cooldown=np.zeros(cap, dtype=np.int16),
        temperament=np.ones(cap, dtype=np.float32),
        lineage_id=np.full(cap, -1, dtype=np.int64),
        parent_a_id=np.full(cap, -1, dtype=np.int64),
        parent_b_id=np.full(cap, -1, dtype=np.int64),
        inbreeding_f=np.zeros(cap, dtype=np.float32),
        chrom_a=np.zeros(cap, dtype=np.uint64),
        chrom_b=np.zeros(cap, dtype=np.uint64),
        generation=np.zeros(cap, dtype=np.int32),
        birth_tick=np.zeros(cap, dtype=np.int32),
        birth_x=np.zeros(cap, dtype=np.int16),
        birth_y=np.zeros(cap, dtype=np.int16),
        birth_biome=np.zeros(cap, dtype=np.uint8),
        ped_parent_a=np.full(ped_cap, -1, dtype=np.int32),
        ped_parent_b=np.full(ped_cap, -1, dtype=np.int32),
        ped_f=np.zeros(ped_cap, dtype=np.float32),
        free_slots=free_slots,
        n_free=cap,
        n_alive=0,
        next_agent_id=0,
        rng_states=rng_states,
        alive_by_id=np.empty(cap, dtype=np.int32),
        order_buf=np.empty(cap, dtype=np.int32),
        lineage_counts=np.zeros(max(n0 + 1, 16), dtype=np.int32),
        trail_tmp=np.zeros((h, w), dtype=np.float64),
        cell_head=np.full(h * w, -1, dtype=np.int32),
        agent_next=np.full(cap, -1, dtype=np.int32),
        mate_slot=np.full(cap, -1, dtype=np.int32),
        mate_ready=np.zeros(cap, dtype=np.bool_),
        repro_paired_done=np.zeros(cap, dtype=np.bool_),
        ibd_nodes=np.empty(IBD_BUF_CAP, dtype=np.int32),
        ibd_phi=np.empty((IBD_BUF_CAP, IBD_BUF_CAP), dtype=np.float64),
        active_lineages=0,
        initial_food_total=float(np.sum(food)),
    )

    total_e0 = _spawn_initial_population(state, map_data)
    state.energy_ledger.record_tick(
        harvested_energy=0.0,
        assimilation_loss=0.0,
        external_inflow=total_e0,
        metabolism_burn=0.0,
        move_burn=0.0,
        repro_overhead=0.0,
        death_loss=0.0,
    )
    if config.has_active_extensions():
        from genesis.extensions.registry import initialize_extensions_for_new_state

        initialize_extensions_for_new_state(state)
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
    """Compute canonical v2.0 SHA-256 hash of full simulation state."""
    h = hashlib.sha256()
    h.update(np.int64(state.tick).tobytes())
    h.update(np.int32(state.n_free).tobytes())
    h.update(np.int32(state.n_alive).tobytes())
    h.update(np.int64(state.next_agent_id).tobytes())
    h.update(np.int32(state.active_lineages).tobytes())

    for arr in (
        # Static map layers
        state.biome_id,
        state.k_base,
        state.r_base,
        state.max_density,
        state.move_cost_mult,
        state.passable,
        state.elevation,
        state.temperature_base,
        state.moisture,
        state.river_mask,
        state.component_id,
        # Dynamic map layers
        state.food,
        state.k_eff,
        state.r_eff,
        state.agent_count,
        state.trail,
        # Agent SoA pool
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
        state.sex,
        state.repro_cooldown,
        state.temperament,
        state.lineage_id,
        state.parent_a_id,
        state.parent_b_id,
        state.inbreeding_f,
        state.chrom_a,
        state.chrom_b,
        state.generation,
        state.birth_tick,
        state.birth_x,
        state.birth_y,
        state.birth_biome,
        # PedigreeTable active slice strictly [:next_agent_id] (§3.2)
        state.ped_parent_a[: state.next_agent_id],
        state.ped_parent_b[: state.next_agent_id],
        state.ped_f[: state.next_agent_id],
        # Pool & lineage bookkeeping
        state.free_slots[: state.n_free],
        state.lineage_counts,
        # PRNG & ledgers (include_ext=False preserves exact v0.2 byte stream when no extensions active)
        state.rng_states,
        state.food_ledger.to_array(include_ext=False),
        state.energy_ledger.to_array(include_ext=False),
    ):
        h.update(_canonical_bytes(arr))

    for ev_id in sorted(state.applied_one_shot_events):
        h.update(ev_id.encode("utf-8"))
        h.update(b"\x00")

    # ADR-0003 §3.6: deterministic canonical extension block appended strictly when extensions are active
    if state.extensions:
        h.update(b"EXT\x00")
        ext_ledger_arr = np.array(
            [
                state.food_ledger.tick_ext_inflow,
                state.food_ledger.tick_ext_outflow,
                state.food_ledger.cum_ext_inflow,
                state.food_ledger.cum_ext_outflow,
                state.energy_ledger.tick_ext_energy_drain,
                state.energy_ledger.cum_ext_energy_drain,
            ],
            dtype=np.float64,
        )
        h.update(_canonical_bytes(ext_ledger_arr))
        for name in sorted(state.extensions.keys()):
            ext_state = state.extensions[name]
            h.update(name.encode("utf-8"))
            h.update(b"\x00")
            h.update(_canonical_bytes(np.array([int(ext_state.ext_id)], dtype=np.uint64)))
            h.update(str(ext_state.state_schema_version).encode("utf-8"))
            h.update(b"\x00")
            for k in sorted(ext_state.arrays.keys()):
                arr = ext_state.arrays[k]
                h.update(k.encode("utf-8"))
                h.update(b"\x00")
                h.update(arr.dtype.str.encode("utf-8"))
                h.update(b"\x00")
                h.update(repr(arr.shape).encode("utf-8"))
                h.update(b"\x00")
                h.update(_canonical_bytes(arr))
            meta_bytes = json.dumps(
                ext_state.meta,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
            h.update(meta_bytes)
            h.update(b"\x00")

    return h.hexdigest()
