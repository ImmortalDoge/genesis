"""7-locus genome mapping (5 adaptive + 2 neutral), two-component metabolism, temperament, and SplitMix64 mutation."""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from genesis.core.rng import (
    PURPOSE_GENE_BASE,
    PURPOSE_TEMP_A,
    PURPOSE_TEMP_B,
    agent_normal,
    agent_u64,
    agent_uniform,
)

GENE_VISION = 0
GENE_STORAGE = 1
GENE_MOBILITY = 2
GENE_REPRO_STRATEGY = 3
GENE_SOCIALITY = 4
GENE_NEUTRAL_0 = 5
GENE_NEUTRAL_1 = 6
NUM_GENES = 7

GENE_NAMES: tuple[str, ...] = (
    "vision",
    "storage",
    "mobility",
    "repro_strategy",
    "sociality",
    "neutral_0",
    "neutral_1",
)


@nb.njit(fastmath=False, parallel=False, cache=True)
def reflect_01(x: float) -> float:
    """Reflect a real value into [0.0, 1.0] without boundary pile-up."""
    while x < 0.0 or x > 1.0:
        if x < 0.0:
            x = -x
        if x > 1.0:
            x = 2.0 - x
    return x


@nb.njit(fastmath=False, parallel=False, cache=True)
def vision_radius_cont(g_vision: float, r_min: float, r_span: float) -> float:
    return r_min + r_span * g_vision


@nb.njit(fastmath=False, parallel=False, cache=True)
def energy_max_from_gene(g_storage: float, e_max_min: float, e_max_span: float) -> float:
    return e_max_min + e_max_span * g_storage


@nb.njit(fastmath=False, parallel=False, cache=True)
def move_base_from_gene(g_mobility: float, move_base_max: float, move_base_span: float) -> float:
    return move_base_max - move_base_span * g_mobility


@nb.njit(fastmath=False, parallel=False, cache=True)
def harvest_rate_from_gene(g_mobility: float, harvest_max: float, harvest_span: float) -> float:
    return harvest_max - harvest_span * g_mobility


@nb.njit(fastmath=False, parallel=False, cache=True)
def metabolism_from_genes(
    g_vision: float,
    g_storage: float,
    g_sociality: float,
    energy_val: float,
    m0: float,
    c_v: float,
    c_s_load: float,
    c_s_cap: float,
    c_soc_eff: float,
    r_min: float,
    r_span: float,
    e_max_min: float,
    e_max_span: float,
) -> float:
    """Two-component storage tax + sociality cost metabolism (§2.1)."""
    r_cont = vision_radius_cont(g_vision, r_min, r_span)
    e_max = energy_max_from_gene(g_storage, e_max_min, e_max_span)
    e_pos = energy_val if energy_val > 0.0 else 0.0
    return (
        m0
        + c_v * (r_cont**1.5)
        + c_s_load * e_pos
        + c_s_cap * e_max
        + c_soc_eff * g_sociality
    )


@nb.njit(fastmath=False, parallel=False, cache=True)
def repro_threshold_from_gene(
    g_repro: float,
    e_max: float,
    temperament: float,
    e_repro_min: float,
    e_repro_span: float,
    repro_e_max_cap_frac: float,
) -> float:
    """Absolute-scale r/K reproduction energy threshold with configurable E_max cap (§2.2)."""
    raw = temperament * (e_repro_min + e_repro_span * g_repro)
    cap = repro_e_max_cap_frac * e_max
    return cap if raw > cap else raw


@nb.njit(fastmath=False, parallel=False, cache=True)
def repro_cooldown_from_gene(
    g_repro: float,
    temperament: float,
    cooldown_max: int,
) -> int:
    """Cooldown ticks after reproduction from repro_strategy and temperament (§2.2)."""
    if cooldown_max <= 0:
        return 0
    val = int(math.floor(temperament * float(cooldown_max) * g_repro + 0.5))
    return val if val >= 0 else 0


@nb.njit(fastmath=False, parallel=False, cache=True)
def repro_phi_from_gene(
    g_repro: float,
    phi_min: float,
    phi_span: float,
) -> float:
    """Parental energy investment fraction phi_child(g_repro) (§2.2)."""
    return phi_min + phi_span * g_repro


@nb.njit(fastmath=False, parallel=False, cache=True)
def sample_temperament(
    sim_seed_u64: np.uint64,
    tick_u64: np.uint64,
    agent_id_u64: np.uint64,
    temp_std: float,
    temp_clip: float,
) -> float:
    """Sample non-heritable individual temperament tau_s = clip(N(1, sigma), 1-clip, 1+clip)."""
    if temp_std <= 0.0:
        return 1.0
    z = agent_normal(sim_seed_u64, tick_u64, agent_id_u64, PURPOSE_TEMP_A, PURPOSE_TEMP_B)
    val = 1.0 + temp_std * z
    lo = 1.0 - temp_clip
    hi = 1.0 + temp_clip
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


@nb.njit(fastmath=False, parallel=False, cache=True)
def mutate_genome_asexual_into(
    parent_genome: np.ndarray,
    child_genome: np.ndarray,
    sim_seed_u64: np.uint64,
    tick_u64: np.uint64,
    child_id_u64: np.uint64,
    p_mut: float,
    sigma_mut: float,
) -> None:
    """Copy 7 genes from parent to child with independent SplitMix64 Gaussian mutation and reflect_01."""
    for k in range(NUM_GENES):
        base_p = PURPOSE_GENE_BASE + np.uint64(4 * k)
        val = parent_genome[k]
        if p_mut > 0.0 and agent_uniform(sim_seed_u64, tick_u64, child_id_u64, base_p + np.uint64(1)) < p_mut:
            if sigma_mut > 0.0:
                z = agent_normal(
                    sim_seed_u64,
                    tick_u64,
                    child_id_u64,
                    base_p + np.uint64(2),
                    base_p + np.uint64(3),
                )
                val = reflect_01(val + sigma_mut * z)
        child_genome[k] = val


@nb.njit(fastmath=False, parallel=False, cache=True)
def crossover_and_mutate_genome_into(
    genome_a: np.ndarray,
    genome_b: np.ndarray,
    child_genome: np.ndarray,
    sim_seed_u64: np.uint64,
    tick_u64: np.uint64,
    child_id_u64: np.uint64,
    p_mut: float,
    sigma_mut: float,
) -> None:
    """Independent 50/50 per-locus crossover + Gaussian mutation with reflect_01 via SplitMix64."""
    for k in range(NUM_GENES):
        base_p = PURPOSE_GENE_BASE + np.uint64(4 * k)
        pick_b = (agent_u64(sim_seed_u64, tick_u64, child_id_u64, base_p) & np.uint64(1)) == np.uint64(1)
        val = genome_b[k] if pick_b else genome_a[k]
        if p_mut > 0.0 and agent_uniform(sim_seed_u64, tick_u64, child_id_u64, base_p + np.uint64(1)) < p_mut:
            if sigma_mut > 0.0:
                z = agent_normal(
                    sim_seed_u64,
                    tick_u64,
                    child_id_u64,
                    base_p + np.uint64(2),
                    base_p + np.uint64(3),
                )
                val = reflect_01(val + sigma_mut * z)
        child_genome[k] = val
