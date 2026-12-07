"""Genome mapping, metabolic cost, and reflective mutation (@njit)."""

from __future__ import annotations

import numba as nb
import numpy as np

from genesis.core.rng import rng_normal, rng_uniform

GENE_VISION = 0
GENE_STORAGE = 1
GENE_MOBILITY = 2
GENE_NEUTRAL_0 = 3
GENE_NEUTRAL_1 = 4
NUM_GENES = 5

GENE_NAMES: tuple[str, ...] = (
    "vision",
    "storage",
    "mobility",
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
    m0: float,
    c_v: float,
    c_s: float,
    r_min: float,
    r_span: float,
    e_max_min: float,
    e_max_span: float,
) -> float:
    r_cont = vision_radius_cont(g_vision, r_min, r_span)
    e_max = energy_max_from_gene(g_storage, e_max_min, e_max_span)
    return m0 + c_v * (r_cont**1.5) + c_s * e_max


@nb.njit(fastmath=False, parallel=False, cache=True)
def mutate_genome_into(
    parent_genome: np.ndarray,
    child_genome: np.ndarray,
    rng_states: np.ndarray,
    stream: int,
    p_mut: float,
    sigma_mut: float,
) -> None:
    """Copy 5 genes from parent to child with independent Gaussian mutation and reflect_01."""
    for k in range(NUM_GENES):
        val = parent_genome[k]
        if p_mut > 0.0 and rng_uniform(rng_states, stream) < p_mut:
            if sigma_mut > 0.0:
                val = reflect_01(val + sigma_mut * rng_normal(rng_states, stream))
        child_genome[k] = val
