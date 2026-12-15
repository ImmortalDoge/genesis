"""Numba @njit kernels for genetics_ext (ext_id = 4): 128-bit 2-class DFE, recombination, Poisson mutation, metrics."""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from genesis.core.recessive_load import popcount64
from genesis.core.rng import agent_u64, agent_uniform
from genesis.extensions.base import compose_hazard_prob
from genesis.extensions.genetics_ext.config import GeneticsExtKernelParams

# Disjoint SplitMix64 purpose block for genetics_ext (ext_id = 4 -> [4_000_000 .. 4_999_999])
PURPOSE_INIT_LETHAL_A = np.uint64(4_000_000)   # .. 4_000_063
PURPOSE_INIT_LETHAL_B = np.uint64(4_000_064)   # .. 4_000_127
PURPOSE_INIT_MILD_A = np.uint64(4_000_128)     # .. 4_000_191
PURPOSE_INIT_MILD_B = np.uint64(4_000_192)     # .. 4_000_255

PURPOSE_RECOMB_LETHAL_A = np.uint64(4_001_000)
PURPOSE_RECOMB_LETHAL_B = np.uint64(4_001_001)
PURPOSE_RECOMB_MILD_A = np.uint64(4_001_002)
PURPOSE_RECOMB_MILD_B = np.uint64(4_001_003)

PURPOSE_POISSON_LETHAL_A = np.uint64(4_100_000)
PURPOSE_POISSON_LETHAL_B = np.uint64(4_150_000)
PURPOSE_POISSON_MILD_A = np.uint64(4_200_000)
PURPOSE_POISSON_MILD_B = np.uint64(4_250_000)

PURPOSE_MUTBIT_LETHAL_A = np.uint64(4_300_000)
PURPOSE_MUTBIT_LETHAL_B = np.uint64(4_350_000)
PURPOSE_MUTBIT_MILD_A = np.uint64(4_400_000)
PURPOSE_MUTBIT_MILD_B = np.uint64(4_450_000)


@nb.njit(fastmath=False, parallel=False, cache=True)
def _apply_de_novo_poisson_ext(
    gamete: np.uint64,
    sim_seed_u64: np.uint64,
    u_tick: np.uint64,
    cid_u64: np.uint64,
    mu: float,
    poisson_base: np.uint64,
    mutbit_base: np.uint64,
) -> np.uint64:
    """Apply k ~ Poisson(64 * mu) one-way deleterious 0->1 mutations via Knuth algorithm."""
    lam = 64.0 * mu
    if lam <= 0.0:
        return gamete
    threshold = math.exp(-lam)
    prod = 1.0
    k = 0
    step = 0
    while True:
        u = agent_uniform(sim_seed_u64, u_tick, cid_u64, poisson_base + np.uint64(step))
        step += 1
        prod *= u
        if prod <= threshold:
            break
        k += 1
        if k >= 64:
            break
    for j in range(k):
        bit = agent_u64(sim_seed_u64, u_tick, cid_u64, mutbit_base + np.uint64(j)) & np.uint64(63)
        gamete |= np.uint64(1) << bit
    return gamete


@nb.njit(fastmath=False, parallel=False, cache=True)
def init_dfe_chromosomes_kernel(
    alive_by_id: np.ndarray,
    n_alive: int,
    agent_id: np.ndarray,
    lethal_a: np.ndarray,
    lethal_b: np.ndarray,
    mild_a: np.ndarray,
    mild_b: np.ndarray,
    sim_seed_u64: np.uint64,
    u_tick: np.uint64,
    init_q_lethal: float,
    init_q_mild: float,
) -> None:
    """Initialize 128 diploid DFE bits independently for all alive agents (keyed strictly by agent_id)."""
    for i in range(n_alive):
        s = int(alive_by_id[i])
        aid_u64 = np.uint64(agent_id[s])
        la = np.uint64(0)
        lb = np.uint64(0)
        ma = np.uint64(0)
        mb = np.uint64(0)
        if init_q_lethal > 0.0:
            for bit in range(64):
                ub = np.uint64(bit)
                if agent_uniform(sim_seed_u64, u_tick, aid_u64, PURPOSE_INIT_LETHAL_A + ub) < init_q_lethal:
                    la |= np.uint64(1) << ub
                if agent_uniform(sim_seed_u64, u_tick, aid_u64, PURPOSE_INIT_LETHAL_B + ub) < init_q_lethal:
                    lb |= np.uint64(1) << ub
        if init_q_mild > 0.0:
            for bit in range(64):
                ub = np.uint64(bit)
                if agent_uniform(sim_seed_u64, u_tick, aid_u64, PURPOSE_INIT_MILD_A + ub) < init_q_mild:
                    ma |= np.uint64(1) << ub
                if agent_uniform(sim_seed_u64, u_tick, aid_u64, PURPOSE_INIT_MILD_B + ub) < init_q_mild:
                    mb |= np.uint64(1) << ub
        lethal_a[s] = la
        lethal_b[s] = lb
        mild_a[s] = ma
        mild_b[s] = mb


@nb.njit(fastmath=False, parallel=False, cache=True)
def pre_metabolism_dfe_kernel(
    alive_by_id: np.ndarray,
    n_alive: int,
    age: np.ndarray,
    maturity_age: int,
    lethal_a: np.ndarray,
    lethal_b: np.ndarray,
    mild_a: np.ndarray,
    mild_b: np.ndarray,
    ext_met_mult: np.ndarray,
    ext_mort_hazard: np.ndarray,
    gp: GeneticsExtKernelParams,
) -> None:
    """Apply lifelong metabolic load and juvenile/optional adult mortality hazard into CouplingPorts."""
    for i in range(n_alive):
        s = int(alive_by_id[i])
        la = lethal_a[s]
        lb = lethal_b[s]
        ma = mild_a[s]
        mb = mild_b[s]

        n_hom_l = popcount64(la & lb)
        n_het_l = popcount64(la ^ lb)
        n_hom_m = popcount64(ma & mb)
        n_het_m = popcount64(ma ^ mb)

        load_l = float(n_hom_l) + gp.h_lethal * float(n_het_l)
        load_m = float(n_hom_m) + gp.h_mild * float(n_het_m)

        met_factor = 1.0 + gp.s_met_lethal * load_l + gp.s_met_mild * load_m
        if met_factor != 1.0:
            ext_met_mult[s] *= met_factor

        # Phase 3 increments age by +1 before juvenile check (a_next in 1 .. maturity_age - 1)
        a_next = int(age[s]) + 1
        if a_next < maturity_age:
            rate = gp.s_mort_lethal * load_l + gp.s_mort_mild * load_m
        else:
            rate = gp.s_mort_adult_mild * load_m

        if rate > 0.0:
            h_gen = 1.0 - math.exp(-rate)
            ext_mort_hazard[s] = compose_hazard_prob(ext_mort_hazard[s], h_gen)


@nb.njit(fastmath=False, parallel=False, cache=True)
def clear_dead_dfe_kernel(
    died_slot: np.ndarray,
    died_count: int,
    lethal_a: np.ndarray,
    lethal_b: np.ndarray,
    mild_a: np.ndarray,
    mild_b: np.ndarray,
) -> None:
    """Zero out DFE chromosomes on all slots freed in Phase 3 before Phase 5 reuse."""
    zero = np.uint64(0)
    for i in range(died_count):
        s = int(died_slot[i])
        lethal_a[s] = zero
        lethal_b[s] = zero
        mild_a[s] = zero
        mild_b[s] = zero


@nb.njit(fastmath=False, parallel=False, cache=True)
def inherit_dfe_births_kernel(
    born_slot: np.ndarray,
    born_agent_id: np.ndarray,
    born_parent_a_slot: np.ndarray,
    born_parent_b_slot: np.ndarray,
    born_count: int,
    lethal_a: np.ndarray,
    lethal_b: np.ndarray,
    mild_a: np.ndarray,
    mild_b: np.ndarray,
    sim_seed_u64: np.uint64,
    u_tick: np.uint64,
    mu_lethal: float,
    mu_mild: float,
) -> None:
    """Mendelian sexual recombination (or clonal copy) + Poisson 0->1 de novo mutations for newborns."""
    for i in range(born_count):
        c = int(born_slot[i])
        pa = int(born_parent_a_slot[i])
        pb = int(born_parent_b_slot[i])
        cid_u64 = np.uint64(born_agent_id[i])

        if pb >= 0:
            # Sexual free Mendelian recombination
            m_la = agent_u64(sim_seed_u64, u_tick, cid_u64, PURPOSE_RECOMB_LETHAL_A)
            m_lb = agent_u64(sim_seed_u64, u_tick, cid_u64, PURPOSE_RECOMB_LETHAL_B)
            g_la = (lethal_a[pa] & m_la) | (lethal_b[pa] & (~m_la))
            g_lb = (lethal_a[pb] & m_lb) | (lethal_b[pb] & (~m_lb))

            m_ma = agent_u64(sim_seed_u64, u_tick, cid_u64, PURPOSE_RECOMB_MILD_A)
            m_mb = agent_u64(sim_seed_u64, u_tick, cid_u64, PURPOSE_RECOMB_MILD_B)
            g_ma = (mild_a[pa] & m_ma) | (mild_b[pa] & (~m_ma))
            g_mb = (mild_a[pb] & m_mb) | (mild_b[pb] & (~m_mb))
        else:
            # Asexual clonal copy (subject to Muller's Ratchet)
            g_la = lethal_a[pa]
            g_lb = lethal_b[pa]
            g_ma = mild_a[pa]
            g_mb = mild_b[pa]

        lethal_a[c] = _apply_de_novo_poisson_ext(
            g_la, sim_seed_u64, u_tick, cid_u64, mu_lethal, PURPOSE_POISSON_LETHAL_A, PURPOSE_MUTBIT_LETHAL_A
        )
        lethal_b[c] = _apply_de_novo_poisson_ext(
            g_lb, sim_seed_u64, u_tick, cid_u64, mu_lethal, PURPOSE_POISSON_LETHAL_B, PURPOSE_MUTBIT_LETHAL_B
        )
        mild_a[c] = _apply_de_novo_poisson_ext(
            g_ma, sim_seed_u64, u_tick, cid_u64, mu_mild, PURPOSE_POISSON_MILD_A, PURPOSE_MUTBIT_MILD_A
        )
        mild_b[c] = _apply_de_novo_poisson_ext(
            g_mb, sim_seed_u64, u_tick, cid_u64, mu_mild, PURPOSE_POISSON_MILD_B, PURPOSE_MUTBIT_MILD_B
        )


@nb.njit(fastmath=False, parallel=False, cache=True)
def collect_dfe_metrics_kernel(
    alive_by_id: np.ndarray,
    n_alive: int,
    lethal_a: np.ndarray,
    lethal_b: np.ndarray,
    mild_a: np.ndarray,
    mild_b: np.ndarray,
    gp: GeneticsExtKernelParams,
) -> tuple[float, float, int, float, float, int, int, int, int, float, float, float]:
    """Single-pass @njit computation of all 12 static genetics_ext metrics with n_alive == 0 guard."""
    if n_alive == 0:
        return 0.0, 0.0, 0, 0.0, 0.0, 0, 0, 0, 0, 1.0, 0.0, 0.0

    tot_hom_l = 0
    tot_het_l = 0
    tot_hom_m = 0
    tot_het_m = 0
    all_fixed_l = np.uint64(0xFFFFFFFFFFFFFFFF)
    all_fixed_m = np.uint64(0xFFFFFFFFFFFFFFFF)
    min_l = 128
    min_m = 128
    min_tot = 256
    sum_met = 0.0

    for i in range(n_alive):
        s = int(alive_by_id[i])
        la = lethal_a[s]
        lb = lethal_b[s]
        ma = mild_a[s]
        mb = mild_b[s]

        hom_l_mask = la & lb
        hom_m_mask = ma & mb
        all_fixed_l &= hom_l_mask
        all_fixed_m &= hom_m_mask

        nhl = popcount64(hom_l_mask)
        nhtl = popcount64(la ^ lb)
        nhm = popcount64(hom_m_mask)
        nhtm = popcount64(ma ^ mb)

        tot_hom_l += nhl
        tot_het_l += nhtl
        tot_hom_m += nhm
        tot_het_m += nhtm

        bits_l = 2 * nhl + nhtl
        bits_m = 2 * nhm + nhtm
        bits_tot = bits_l + bits_m
        if bits_l < min_l:
            min_l = bits_l
        if bits_m < min_m:
            min_m = bits_m
        if bits_tot < min_tot:
            min_tot = bits_tot

        load_l = float(nhl) + gp.h_lethal * float(nhtl)
        load_m = float(nhm) + gp.h_mild * float(nhtm)
        sum_met += 1.0 + gp.s_met_lethal * load_l + gp.s_met_mild * load_m

    inv_n = 1.0 / float(n_alive)
    fixed_l = popcount64(all_fixed_l)
    fixed_m = popcount64(all_fixed_m)
    freq_l = float(2 * tot_hom_l + tot_het_l) / (128.0 * float(n_alive))
    freq_m = float(2 * tot_hom_m + tot_het_m) / (128.0 * float(n_alive))

    return (
        float(tot_hom_l) * inv_n,
        float(tot_het_l) * inv_n,
        fixed_l,
        float(tot_hom_m) * inv_n,
        float(tot_het_m) * inv_n,
        fixed_m,
        min_l,
        min_m,
        min_tot,
        sum_met * inv_n,
        freq_l,
        freq_m,
    )
