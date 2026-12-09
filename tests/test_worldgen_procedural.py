"""Tests for v0.1b multi-layer procedural & hybrid worldgen, BIOME_WATER, isolated islands, and PNG preview."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from genesis.cli import main as cli_main
from genesis.config import MapConfig, ProceduralMapConfig, SimConfig
from genesis.core.state import create_initial_state
from genesis.worldgen.biomes import (
    BIOME_BARRIER,
    BIOME_MAX_DENSITY,
    BIOME_PASSABLE,
    BIOME_WATER,
    NUM_BIOMES,
)
from genesis.worldgen.generator import MapGenerationError, generate_map
from genesis.worldgen.preview import render_config_map_preview
from genesis.worldgen.procedural import (
    compute_orographic_moisture,
    trace_rivers_priority_flood_d8,
)


def test_biome_water_constants() -> None:
    assert NUM_BIOMES == 7
    assert BIOME_WATER == 6
    assert not BIOME_PASSABLE[BIOME_WATER]
    assert BIOME_MAX_DENSITY[BIOME_WATER] == 0


def test_procedural_determinism_and_sim_seed_independence() -> None:
    cfg1 = SimConfig(
        sim_seed=1,
        map=MapConfig(width=64, height=64, mode="procedural", map_seed=77),
    )
    cfg2 = SimConfig(
        sim_seed=999,
        map=MapConfig(width=64, height=64, mode="procedural", map_seed=77),
    )
    cfg3 = SimConfig(
        sim_seed=1,
        map=MapConfig(width=64, height=64, mode="procedural", map_seed=78),
    )
    s1 = create_initial_state(cfg1)
    s2 = create_initial_state(cfg2)
    s3 = create_initial_state(cfg3)

    # Identical map layers regardless of sim_seed
    assert np.array_equal(s1.biome_id, s2.biome_id)
    assert np.array_equal(s1.elevation, s2.elevation)
    assert np.array_equal(s1.temperature_base, s2.temperature_base)
    assert np.array_equal(s1.moisture, s2.moisture)
    assert np.array_equal(s1.river_mask, s2.river_mask)

    # Different map_seed produces different geography
    assert not np.array_equal(s1.biome_id, s3.biome_id)
    # Quantile normalization yields exact ~12% water and ~12% mountain barriers
    water_frac = float(np.mean(s1.biome_id == BIOME_WATER))
    bar_frac = float(np.mean(s1.biome_id == BIOME_BARRIER))
    assert 0.10 <= water_frac <= 0.14
    assert 0.10 <= bar_frac <= 0.14


def test_orographic_rain_shadow_on_synthetic_ridge() -> None:
    """West wind hitting a vertical mountain ridge creates wet windward slope and dry leeward shadow."""
    h, w = 16, 48
    elev = np.full((h, w), 0.20, dtype=np.float64)
    # Smooth ridge peaking at x=20
    for x in range(14, 27):
        elev[:, x] = 0.20 + 0.75 * np.exp(-((x - 20) ** 2) / 8.0)

    m_oro = compute_orographic_moisture(
        elevation=elev,
        wind_dir="west",
        base_moisture=0.65,
        orographic_gain=2.2,
        moisture_recovery=0.04,
        e_sea=0.0,
    )
    windward_mean = float(np.mean(m_oro[:, 16:20]))
    leeward_mean = float(np.mean(m_oro[:, 22:28]))
    assert windward_mean > 0.70
    assert leeward_mean < 0.35
    assert windward_mean > leeward_mean + 0.35


def test_rivers_drain_and_terminate_at_water() -> None:
    """Priority-Flood + D8 produces connected rivers on land and zero river cells inside deep water."""
    h, w = 48, 48
    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    # Sloping valley draining into eastern sea (x > 40)
    elev = np.clip(0.85 - 0.75 * xx + 0.12 * np.abs(yy - 0.5), 0.0, 1.0)
    elev[:, 40:] = 0.04
    runoff = np.full((h, w), 0.6, dtype=np.float64)

    rmask, flow = trace_rivers_priority_flood_d8(
        elevation=elev,
        runoff=runoff,
        e_sea=0.12,
        e_barrier=0.88,
        river_quantile=0.95,
    )
    assert int(np.sum(rmask)) > 10
    # Rivers must never be placed inside deep water or mountain barriers
    assert not np.any(rmask & (elev < 0.12))
    assert not np.any(rmask & (elev >= 0.88))


@pytest.mark.parametrize("seed", [1, 7, 13, 42, 101, 202, 303, 404, 505, 606])
def test_isolated_island_archetype_100_percent_guaranteed(seed: int) -> None:
    """world_archetype='isolated_island' guarantees mainland + isolated island with independent spawn."""
    mcfg = MapConfig(
        width=64,
        height=64,
        mode="procedural",
        map_seed=seed,
        procedural=ProceduralMapConfig(
            world_archetype="isolated_island",
            spawn_mode="multi_focus",
            spawn_foci=3,
            spawn_on_islands=True,
        ),
    )
    m = generate_map(mcfg, initial_count=200)
    assert m.metadata["n_components"] >= 2
    assert m.metadata["has_island_spawn"] is True
    assert 1 in m.spawn_component_ids
    assert any(cid >= 2 for cid in m.spawn_component_ids)

    # Verify zero 8-connected adjacency between mainland (1) and island (2)
    main = m.component_id == 1
    isl = m.component_id == 2
    assert int(np.sum(main)) > 1000
    assert int(np.sum(isl)) >= 40
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            shifted = np.roll(np.roll(isl, dy, axis=0), dx, axis=1)
            if dy == 1:
                shifted[0, :] = False
            elif dy == -1:
                shifted[-1, :] = False
            if dx == 1:
                shifted[:, 0] = False
            elif dx == -1:
                shifted[:, -1] = False
            assert not np.any(main & shifted), "Mainland and island must not touch 8-connectedly!"


def test_hybrid_mode_blends_preset_and_procedural() -> None:
    m0 = generate_map(
        MapConfig(width=64, height=64, mode="hybrid", preset="two_oases", preset_blend=0.0, map_seed=42)
    )
    m5 = generate_map(
        MapConfig(width=64, height=64, mode="hybrid", preset="two_oases", preset_blend=0.5, map_seed=42)
    )
    m1 = generate_map(
        MapConfig(width=64, height=64, mode="hybrid", preset="two_oases", preset_blend=1.0, map_seed=42)
    )
    assert not np.array_equal(m0.elevation, m5.elevation)
    assert not np.array_equal(m5.elevation, m1.elevation)


@pytest.mark.parametrize("spawn_mode", ["multi_focus", "clustered", "dispersed"])
def test_spawn_modes_valid(spawn_mode: str) -> None:
    mcfg = MapConfig(
        width=64,
        height=64,
        mode="procedural",
        map_seed=42,
        procedural=ProceduralMapConfig(spawn_mode=spawn_mode, spawn_foci=3),
    )
    m = generate_map(mcfg, initial_count=150)
    assert len(m.spawn_groups) >= 1
    if spawn_mode == "clustered":
        assert len(m.spawn_groups) == 1
    elif spawn_mode == "multi_focus":
        assert len(m.spawn_groups) == 3
    for grp in m.spawn_groups:
        assert grp.shape[0] > 0
        assert np.all(m.passable[grp[:, 0], grp[:, 1]])


def test_degenerate_thresholds_raise_map_generation_error() -> None:
    mcfg = MapConfig(
        width=48,
        height=48,
        mode="procedural",
        map_seed=42,
        procedural=ProceduralMapConfig(e_sea=0.40, e_highlands=0.45, e_barrier=0.50, min_passable_frac=0.80),
    )
    with pytest.raises(MapGenerationError):
        generate_map(mcfg, initial_count=100)


def test_map_preview_4panel_5panel_and_cli(tmp_path: Path) -> None:
    cfg = SimConfig(
        map=MapConfig(
            width=48,
            height=48,
            mode="procedural",
            map_seed=42,
            procedural=ProceduralMapConfig(world_archetype="isolated_island"),
        )
    )
    p4, _ = render_config_map_preview(cfg, tmp_path / "preview_4.png")
    p5, _ = render_config_map_preview(cfg, tmp_path / "preview_5.png", delta_t=6.0)
    assert p4.is_file() and p4.stat().st_size > 10_000
    assert p5.is_file() and p5.stat().st_size > 10_000

    cli_out = tmp_path / "cli_preview.png"
    cli_main(
        [
            "map-preview",
            "--mode",
            "procedural",
            "--archetype",
            "natural",
            "--seed",
            "7",
            "--size",
            "48",
            "--delta-t",
            "6.0",
            "--out",
            str(cli_out),
        ]
    )
    assert cli_out.is_file() and cli_out.stat().st_size > 10_000


def test_preset_biome_overrides_updates_spawn_component_ids_and_readonly_m_ones() -> None:
    from genesis.events import EventEngine

    m = generate_map(
        MapConfig(
            width=64,
            height=64,
            mode="preset",
            preset="two_oases",
            biome_overrides={"arid": {"passable": False}},
        )
    )
    # Blocking the central arid belt splits two_oases into two disconnected components
    assert m.metadata["n_components"] == 2
    assert len(set(m.spawn_component_ids)) == 2

    ev = EventEngine([], 16, 16)
    assert not ev._m_ones.flags.writeable
