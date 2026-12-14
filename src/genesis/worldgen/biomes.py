"""Biome constants, lookup tables, and ecological viability calculations (Epoch 1 v0.1b)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from genesis.config import GeneticsConfig, SeasonConfig

BIOME_BARRIER = 0
BIOME_ARID = 1
BIOME_HIGHLANDS = 2
BIOME_PLAINS = 3
BIOME_FOREST_FERTILE = 4
BIOME_RIVER_OASIS = 5
BIOME_WATER = 6

NUM_BIOMES = 7

BIOME_NAMES: tuple[str, ...] = (
    "barrier",
    "arid",
    "highlands",
    "plains",
    "forest_fertile",
    "river_oasis",
    "water",
)

BIOME_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(BIOME_NAMES)}

BIOME_K_BASE = np.array([0.0, 1.5, 3.0, 4.0, 7.0, 12.0, 0.0], dtype=np.float64)
BIOME_R_BASE = np.array([0.0, 0.08, 0.12, 0.15, 0.20, 0.30, 0.0], dtype=np.float64)
BIOME_MAX_DENSITY = np.array([0, 3, 3, 6, 8, 12, 0], dtype=np.int32)
BIOME_MOVE_COST_MULT = np.array([np.inf, 1.2, 1.5, 1.0, 1.1, 1.0, np.inf], dtype=np.float64)
BIOME_PASSABLE = np.array([False, True, True, True, True, True, False], dtype=np.bool_)


@dataclass(frozen=True)
class BiomeViability:
    biome_id: int
    name: str
    k_base: float
    r_base: float
    msy: float
    msy_trough: float
    agents_per_cell_avg: float
    agents_per_cell_trough_avg: float
    agents_per_cell_trough_min: float


def compute_metabolism(
    g_vision: float,
    g_storage: float,
    g_cfg: GeneticsConfig,
    *,
    energy_frac: float = 0.6,
    g_sociality: float = 0.5,
    c_soc_eff: float = 0.0,
) -> float:
    r_cont = g_cfg.r_min + g_cfg.r_span * g_vision
    e_max = g_cfg.e_max_min + g_cfg.e_max_span * g_storage
    energy = energy_frac * e_max
    return (
        g_cfg.m0
        + g_cfg.c_v * (r_cont**1.5)
        + g_cfg.c_s_load * energy
        + g_cfg.c_s_cap * e_max
        + c_soc_eff * g_sociality
    )


def compute_s_trough(s_cfg: SeasonConfig) -> float:
    return max(s_cfg.s_min, 1.0 - s_cfg.amplitude)


def compute_biome_viability(
    g_cfg: GeneticsConfig,
    s_cfg: SeasonConfig,
    r_multiplier: float = 1.0,
) -> dict[str, BiomeViability]:
    """Compute MSY and carrying metrics per biome using true seasonal trough."""
    m_avg = compute_metabolism(0.5, 0.5, g_cfg)
    m_min = compute_metabolism(0.0, 0.0, g_cfg)
    s_trough = compute_s_trough(s_cfg)
    out: dict[str, BiomeViability] = {}
    for bid, name in enumerate(BIOME_NAMES):
        k = float(BIOME_K_BASE[bid])
        r = float(BIOME_R_BASE[bid]) * r_multiplier
        msy = 0.25 * r * k
        msy_trough = msy * s_trough
        out[name] = BiomeViability(
            biome_id=bid,
            name=name,
            k_base=k,
            r_base=r,
            msy=msy,
            msy_trough=msy_trough,
            agents_per_cell_avg=msy / m_avg if m_avg > 0 else math.inf,
            agents_per_cell_trough_avg=msy_trough / m_avg if m_avg > 0 else math.inf,
            agents_per_cell_trough_min=msy_trough / m_min if m_min > 0 else math.inf,
        )
    return out


def compute_corridor_energy_cost(
    steps: int,
    g_vision: float,
    g_storage: float,
    g_mobility: float,
    g_cfg: GeneticsConfig,
    biome_id: int = BIOME_ARID,
) -> float:
    """Energy needed to cross `steps` cells of `biome_id` without foraging."""
    m = compute_metabolism(g_vision, g_storage, g_cfg)
    move_base = g_cfg.move_base_max - g_cfg.move_base_span * g_mobility
    move_cost = move_base * float(BIOME_MOVE_COST_MULT[biome_id])
    return steps * (m + move_cost)
