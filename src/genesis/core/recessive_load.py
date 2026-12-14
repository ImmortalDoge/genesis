"""64-bit diploid recessive genetic load: deterministic SWAR popcount64, Mendelian recombination, Poisson de novo mutations."""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from genesis.core.rng import (
    PURPOSE_INIT_LOAD_BASE,
    PURPOSE_MUTBIT_A_BASE,
    PURPOSE_MUTBIT_B_BASE,
    PURPOSE_POISSON_A_BASE,
    PURPOSE_POISSON_B_BASE,
    PURPOSE_RECOMB_A,
    PURPOSE_RECOMB_B,
    agent_u64,
    agent_uniform,
)


@nb.njit(fastmath=False, parallel=False, cache=True)
def popcount64(x: np.uint64) -> int:
    """Deterministic cross-platform 64-bit SWAR popcount."""
    v = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    v = (v & np.uint64(0x3333333333333333)) + ((v >> np.uint64(2)) & np.uint64(0x3333333333333333))
    v = (v + (v >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((v * np.uint64(0x0101010101010101)) >> np.uint64(56))


@nb.njit(fastmath=False, parallel=False, cache=True)
def count_hom_het(chrom_a: np.uint64, chrom_b: np.uint64) -> tuple[int, int]:
    """Return (n_hom, n_het) across 64 diploid biallelic loci."""
    n_hom = popcount64(chrom_a & chrom_b)
    n_het = popcount64(chrom_a ^ chrom_b)
    return n_hom, n_het


@nb.njit(fastmath=False, parallel=False, cache=True)
def effective_genetic_load(chrom_a: np.uint64, chrom_b: np.uint64, h_dom: float) -> float:
    """Effective recessive load L(s) = n_hom + h_dom * n_het."""
    n_hom = popcount64(chrom_a & chrom_b)
    n_het = popcount64(chrom_a ^ chrom_b)
    return float(n_hom) + h_dom * float(n_het)


@nb.njit(fastmath=False, parallel=False, cache=True)
def init_founder_chromosomes(
    sim_seed_u64: np.uint64,
    aid_u64: np.uint64,
    init_load_freq: float,
) -> tuple[np.uint64, np.uint64]:
    """Initialize 128 diploid bits on tick 0 independently with probability q0 = init_load_freq."""
    ca = np.uint64(0)
    cb = np.uint64(0)
    if init_load_freq <= 0.0:
        return ca, cb
    u_tick0 = np.uint64(0)
    for bit in range(64):
        if agent_uniform(sim_seed_u64, u_tick0, aid_u64, PURPOSE_INIT_LOAD_BASE + np.uint64(bit)) < init_load_freq:
            ca |= np.uint64(1) << np.uint64(bit)
        if (
            agent_uniform(sim_seed_u64, u_tick0, aid_u64, PURPOSE_INIT_LOAD_BASE + np.uint64(64 + bit))
            < init_load_freq
        ):
            cb |= np.uint64(1) << np.uint64(bit)
    return ca, cb


@nb.njit(fastmath=False, parallel=False, cache=True)
def _apply_de_novo_poisson(
    gamete: np.uint64,
    sim_seed_u64: np.uint64,
    u_tick: np.uint64,
    cid_u64: np.uint64,
    mu_del: float,
    poisson_base: np.uint64,
    mutbit_base: np.uint64,
) -> np.uint64:
    """Apply k ~ Poisson(64 * mu_del) deleterious 0->1 mutations via Knuth algorithm."""
    lam = 64.0 * mu_del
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
def recombine_and_mutate_sexual(
    ca_a: np.uint64,
    cb_a: np.uint64,
    ca_b: np.uint64,
    cb_b: np.uint64,
    sim_seed_u64: np.uint64,
    u_tick: np.uint64,
    cid_u64: np.uint64,
    mu_del: float,
) -> tuple[np.uint64, np.uint64]:
    """Free Mendelian recombination of diploid parents + independent Poisson de novo mutations."""
    mask_a = agent_u64(sim_seed_u64, u_tick, cid_u64, PURPOSE_RECOMB_A)
    mask_b = agent_u64(sim_seed_u64, u_tick, cid_u64, PURPOSE_RECOMB_B)
    gamete_a = (ca_a & mask_a) | (cb_a & (~mask_a))
    gamete_b = (ca_b & mask_b) | (cb_b & (~mask_b))
    gamete_a = _apply_de_novo_poisson(
        gamete_a, sim_seed_u64, u_tick, cid_u64, mu_del, PURPOSE_POISSON_A_BASE, PURPOSE_MUTBIT_A_BASE
    )
    gamete_b = _apply_de_novo_poisson(
        gamete_b, sim_seed_u64, u_tick, cid_u64, mu_del, PURPOSE_POISSON_B_BASE, PURPOSE_MUTBIT_B_BASE
    )
    return gamete_a, gamete_b


@nb.njit(fastmath=False, parallel=False, cache=True)
def mutate_chromosomes_asexual(
    ca: np.uint64,
    cb: np.uint64,
    sim_seed_u64: np.uint64,
    u_tick: np.uint64,
    cid_u64: np.uint64,
    mu_del: float,
) -> tuple[np.uint64, np.uint64]:
    """Direct clonal copy of diploid chromosomes + same Poisson de novo mutation stream."""
    out_a = _apply_de_novo_poisson(
        ca, sim_seed_u64, u_tick, cid_u64, mu_del, PURPOSE_POISSON_A_BASE, PURPOSE_MUTBIT_A_BASE
    )
    out_b = _apply_de_novo_poisson(
        cb, sim_seed_u64, u_tick, cid_u64, mu_del, PURPOSE_POISSON_B_BASE, PURPOSE_MUTBIT_B_BASE
    )
    return out_a, out_b
