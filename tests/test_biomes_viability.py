"""Tests for biome viability (including B4 S_trough) and preset map geometry."""

from __future__ import annotations

import numpy as np
import pytest

from genesis.config import GeneticsConfig, MapConfig, SeasonConfig
from genesis.worldgen.biomes import (
    BIOME_ARID,
    BIOME_BARRIER,
    BIOME_FOREST_FERTILE,
    BIOME_HIGHLANDS,
    BIOME_PLAINS,
    BIOME_RIVER_OASIS,
    compute_biome_viability,
    compute_corridor_energy_cost,
    compute_metabolism,
    compute_s_trough,
)
from genesis.worldgen.presets import generate_preset_map


def test_biome_viability_and_seasonal_trough():
    g_cfg = GeneticsConfig()
    s_cfg = SeasonConfig()

    m_avg = compute_metabolism(0.5, 0.5, g_cfg)
    m_min = compute_metabolism(0.0, 0.0, g_cfg)
    m_max = compute_metabolism(1.0, 1.0, g_cfg)
    # Two-component storage tax (c_s_load=0.0020 at energy_frac=0.6, c_s_cap=0.0002):
    # m_avg = 0.25 + 0.01 * 3^1.5 + 0.0020 * (0.6*30) + 0.0002 * 30 = 0.3439615242
    # m_min = 0.25 + 0.01 * 1^1.5 + 0.0020 * (0.6*10) + 0.0002 * 10 = 0.274
    # m_max = 0.25 + 0.01 * 5^1.5 + 0.0020 * (0.6*50) + 0.0002 * 50 = 0.4318033989
    assert np.isclose(m_avg, 0.3439615242, atol=1e-6)
    assert np.isclose(m_min, 0.274, atol=1e-6)
    assert np.isclose(m_max, 0.4318033989, atol=1e-6)

    # B4: true seasonal trough S_trough = max(S_min, 1 - A_season) = 0.25 (v0.1a.1)
    s_trough = compute_s_trough(s_cfg)
    assert np.isclose(s_trough, 0.25)

    viab = compute_biome_viability(g_cfg, s_cfg)
    assert np.isclose(viab["river_oasis"].msy, 0.90)
    assert np.isclose(viab["river_oasis"].agents_per_cell_avg, 0.90 / m_avg)
    assert np.isclose(viab["river_oasis"].msy_trough, 0.225)
    # In v0.1a.1 harsh winter dips even oasis slightly below m_min -> rewards storage buffer!
    assert viab["river_oasis"].msy_trough < m_min

    # Arid must be strictly a transit corridor: MSY < m_min
    assert viab["arid"].msy < m_min
    assert viab["arid"].msy_trough < m_min


def test_two_oases_geometry_and_corridor_reachability():
    m = generate_preset_map(MapConfig(width=64, height=64, preset="two_oases"))
    total = 64 * 64
    counts = {b: int(np.sum(m.biome_id == b)) for b in range(6)}

    # Ensure all 6 biomes exist with non-trivial areas matching spec
    assert counts[BIOME_RIVER_OASIS] > 180
    assert counts[BIOME_FOREST_FERTILE] > 300
    assert counts[BIOME_PLAINS] > total * 0.45
    assert counts[BIOME_HIGHLANDS] > 300
    assert counts[BIOME_ARID] >= 180
    assert counts[BIOME_BARRIER] > 200

    # Verify exact 8-cell arid corridor at y=32 between x=28 and x=35
    row = m.biome_id[32, :]
    assert np.all(row[28:36] == BIOME_ARID)
    assert row[27] == BIOME_FOREST_FERTILE
    assert row[36] == BIOME_FOREST_FERTILE

    # B1 reachability check across 8-cell arid corridor
    g_cfg = GeneticsConfig()
    cost_avg = compute_corridor_energy_cost(8, 0.5, 0.5, 0.5, g_cfg, BIOME_ARID)
    e_avg_80 = 0.8 * (g_cfg.e_max_min + 0.5 * g_cfg.e_max_span)
    assert cost_avg < e_avg_80  # ~13.7 < 40

    cost_sedentary = compute_corridor_energy_cost(8, 0.0, 0.0, 0.0, g_cfg, BIOME_ARID)
    e_sed_80 = 0.8 * g_cfg.e_max_min
    assert cost_sedentary > e_sed_80  # ~17.9 > 16


@pytest.mark.parametrize("preset", ["uniform_control", "two_oases", "north_south_gradient"])
def test_preset_maps_valid_properties(preset: str):
    m = generate_preset_map(MapConfig(width=64, height=64, preset=preset))
    assert m.biome_id.shape == (64, 64)
    assert np.all(m.k_base >= 0.0)
    assert np.all(m.r_base >= 0.0)
    assert np.all(m.max_density[m.passable] > 0)
    assert np.all(m.max_density[~m.passable] == 0)
    assert len(m.spawn_groups) >= 1
    for grp in m.spawn_groups:
        assert grp.shape[0] > 0
