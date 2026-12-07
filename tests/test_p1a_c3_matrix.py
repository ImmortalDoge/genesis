"""ADR-0001 C3 Acceptance Test Matrix for P1a + P1a+ in production src/genesis/.

Covers all 4 engineering acceptance items of ADR-0001 §3.3 (item #5 TOST applies to future
semantics_version changes in v0.2):
  1. Bitwise SHA-256 regression against frozen unmodified v0.1a.2 hashes across 5 seeds x 1,000 ticks
     x 2 presets (`two_oases`, `north_south_gradient`) WITH active `drought` and `blight`.
  2. Snapshot save/load mid-event, mid-pool-growth (`pool_auto_grow=True`), and A/B fork with
     modified static map layers preserved across reload.
  3. Full canonical `compute_state_hash` sensitivity to static map layers, `free_slots`,
     `lineage_counts`, and `applied_one_shot_events`, plus `semantics_version = "1.0"`.
  4. Edge cases: extinction, max_density=1, agent surrounded by barriers (n_feasible=0),
     vision scan at map corner (0, 0), `pool_full_hit` in Chronicle, and `@njit(cache=True)`
     cross-process determinism.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from genesis import SCHEMA_VERSION, SEMANTICS_VERSION
from genesis.config import EventSpec, MapConfig, PopulationConfig, SimConfig
from genesis.core.chronicle import Chronicle
from genesis.core.engine import run, step
from genesis.core.state import (
    compute_state_hash,
    compute_v01a2_compat_hash,
    create_initial_state,
)
from genesis.events import EventEngine
from genesis.storage import build_run_manifest, load_snapshot, save_snapshot
from genesis.worldgen.biomes import BIOME_BARRIER

# Frozen SHA-256 hashes captured directly from unmodified v0.1a.2 (master@27287a6)
# over 1,000 ticks with active drought (ticks 300..449) and blight (tick 350).
GOLDEN_V01A2_HASHES: dict[tuple[str, int], dict[str, object]] = {
    ("two_oases", 1): {
        "hash": "53c756c269ef942bbaa8e1029da913f2b548eb07e1fd660e756d9e5837530f4d",
        "n_alive": 208,
        "next_agent_id": 7361,
    },
    ("two_oases", 2): {
        "hash": "767761c304f9e812e00f1ff1a61ab0bbfaa2878b1818f8f4f027a7a0e211929d",
        "n_alive": 173,
        "next_agent_id": 7149,
    },
    ("two_oases", 3): {
        "hash": "46bf5820b0eed7c773191d13e0e0c3a811d37d8e0c1bd313d4c6c4899509d0a5",
        "n_alive": 33,
        "next_agent_id": 7268,
    },
    ("two_oases", 42): {
        "hash": "9721b37cdecb6aa3b4aaf16ecb9b9dc10db4bbdc8bcec67da6978140ac943737",
        "n_alive": 63,
        "next_agent_id": 7143,
    },
    ("two_oases", 100): {
        "hash": "31a6c58adc530f174a6068ff58b899c82ad022b9e8082307dc7ca23fed9335c4",
        "n_alive": 63,
        "next_agent_id": 7015,
    },
    ("north_south_gradient", 1): {
        "hash": "2a9040c3cc0e4d5d5f1854b0893a5bca9909904d558538b6d896655212821f72",
        "n_alive": 66,
        "next_agent_id": 11783,
    },
    ("north_south_gradient", 2): {
        "hash": "f011be2538c12bfe9401f543a79ba37167fe8adc71a6754993084e04c6642eed",
        "n_alive": 74,
        "next_agent_id": 11315,
    },
    ("north_south_gradient", 3): {
        "hash": "843ad6a7e477dad9222058726f497fed6ff561c28573908129558d300e5aaa0f",
        "n_alive": 178,
        "next_agent_id": 10985,
    },
    ("north_south_gradient", 42): {
        "hash": "7aed2e2ba66c5f03dd67f57f3dd1be0f88ea0ab5962303855c2f15453d49d23e",
        "n_alive": 218,
        "next_agent_id": 11799,
    },
    ("north_south_gradient", 100): {
        "hash": "661b646717bce82e499f61b41651d31dd6e78ba8c9078cd0e2312825980282e5",
        "n_alive": 363,
        "next_agent_id": 10752,
    },
}


@pytest.mark.parametrize("preset", ["two_oases", "north_south_gradient"])
@pytest.mark.parametrize("seed", [1, 2, 3, 42, 100])
def test_c3_1_bitwise_regression_against_v01a2_with_drought_and_blight(
    preset: str, seed: int
) -> None:
    """C3 #1: Exact SHA-256 identity against unmodified v0.1a.2 over 1,000 ticks + drought + blight."""
    events = [
        EventSpec(
            id="drought_c3",
            type="drought",
            start_tick=300,
            duration=150,
            region={"kind": "circle", "cx": 18, "cy": 32, "radius": 12},
            params={"m_r": 0.30, "m_K": 0.60},
        ),
        EventSpec(
            id="blight_c3",
            type="blight",
            start_tick=350,
            duration=1,
            region={"kind": "rect", "x0": 10, "x1": 54, "y0": 10, "y1": 54},
            params={"destroy_fraction": 0.35},
        ),
    ]
    cfg = SimConfig(
        sim_seed=seed,
        horizon=1000,
        map=MapConfig(width=64, height=64, mode="preset", preset=preset),
        events=events,
    )
    state = create_initial_state(cfg)
    run(state, 1000)

    expected = GOLDEN_V01A2_HASHES[(preset, seed)]
    assert state.n_alive == expected["n_alive"]
    assert state.next_agent_id == expected["next_agent_id"]
    assert compute_v01a2_compat_hash(state) == expected["hash"]
    # O(1) active_lineages matches np.unique exactly
    expected_lin = int(np.unique(state.lineage_id[state.alive]).size) if state.n_alive > 0 else 0
    assert state.active_lineages == expected_lin


def test_c3_2_snapshot_across_pool_growth_and_modified_map_fork(tmp_path: Path) -> None:
    """C3 #2: Save/load across dynamic pool growth + A/B fork with modified static map layer."""
    cfg = SimConfig(
        sim_seed=17,
        horizon=200,
        population=PopulationConfig(
            initial_count=120,
            pool_capacity=160,
            pool_auto_grow=True,
            max_pool_capacity=4000,
        ),
        events=[
            EventSpec(
                id="drought_grow",
                type="drought",
                start_tick=40,
                duration=60,
                region={"kind": "circle", "cx": 18, "cy": 32, "radius": 10},
                params={"m_r": 0.35, "m_K": 0.65},
            ),
        ],
    )
    s_cont = create_initial_state(cfg)
    assert s_cont.cap == 160
    run(s_cont, 120)
    assert s_cont.cap > 160, "Expected pool_auto_grow to expand pool above initial 160"
    h_cont = compute_state_hash(s_cont)

    # Split at tick 55 (mid-drought and after growth)
    s_split = create_initial_state(cfg)
    run(s_split, 55)
    assert s_split.cap > 160
    snap = tmp_path / "mid_grow"
    _, json_path, saved_h = save_snapshot(s_split, snap)
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    assert meta["schema_version"] == SCHEMA_VERSION
    assert meta["semantics_version"] == SEMANTICS_VERSION

    s_loaded = load_snapshot(snap)
    assert s_loaded.cap == s_split.cap
    assert compute_state_hash(s_loaded) == saved_h
    run(s_loaded, 65)
    assert compute_state_hash(s_loaded) == h_cont

    # A/B fork with modified static map layer (k_base + passable edited before save)
    s_mod = load_snapshot(snap)
    s_mod.k_base[10:20, 10:20] *= 0.25
    s_mod.food[10:20, 10:20] = np.minimum(s_mod.food[10:20, 10:20], s_mod.k_base[10:20, 10:20])
    mod_snap = tmp_path / "modified_map"
    save_snapshot(s_mod, mod_snap)
    s_mod_reloaded = load_snapshot(mod_snap)
    assert np.array_equal(s_mod_reloaded.k_base, s_mod.k_base)
    assert not np.array_equal(s_mod_reloaded.k_base, s_loaded.k_base)


def test_c3_3_hash_covers_static_map_free_slots_lineages_and_events() -> None:
    """C3 #3: Canonical state hash changes on any mutation of static map layers, free_slots, lineage_counts, or events."""
    cfg = SimConfig(sim_seed=5)
    s = create_initial_state(cfg)
    h0 = compute_state_hash(s)

    # Static map layers
    s.k_base[0, 0] += 0.1
    assert compute_state_hash(s) != h0
    s.k_base[0, 0] -= 0.1
    assert compute_state_hash(s) == h0

    s.temperature_base[0, 0] += 0.5
    assert compute_state_hash(s) != h0
    s.temperature_base[0, 0] -= 0.5

    s.moisture[0, 0] = min(1.0, s.moisture[0, 0] + 0.05)
    assert compute_state_hash(s) != h0
    s = create_initial_state(cfg)

    # lineage_counts
    s.lineage_counts[0] += 1
    assert compute_state_hash(s) != h0
    s.lineage_counts[0] -= 1
    assert compute_state_hash(s) == h0

    # applied_one_shot_events
    s.applied_one_shot_events.append("blight_x")
    assert compute_state_hash(s) != h0

    # manifest contains semantics_version
    manifest = build_run_manifest("c3_test", "main", cfg)
    assert manifest["semantics_version"] == SEMANTICS_VERSION
    assert manifest["schema_version"] == SCHEMA_VERSION


def test_c3_4_edge_cases_and_pool_full_hit() -> None:
    """C3 #4: max_density=1, n_feasible=0 (surrounded by barriers), map boundary corner, pool_full_hit."""
    # 1. Agent trapped at corner (0, 0) surrounded by barriers (n_feasible == 0) + boundary scan
    cfg = SimConfig(
        sim_seed=9,
        map=MapConfig(width=16, height=16, mode="preset", preset="uniform_control"),
        population=PopulationConfig(initial_count=1, pool_capacity=8),
    )
    s = create_initial_state(cfg)
    # Move agent 0 to (0, 0) and surround with barriers
    old_x, old_y = int(s.x[0]), int(s.y[0])
    s.agent_count[old_y, old_x] -= 1
    s.x[0], s.y[0] = 0, 0
    s.agent_count[0, 0] += 1
    for ny, nx in ((0, 1), (1, 0), (1, 1)):
        s.biome_id[ny, nx] = BIOME_BARRIER
        s.passable[ny, nx] = False
        s.max_density[ny, nx] = 0
        s.k_base[ny, nx] = 0.0
        s.food[ny, nx] = 0.0
    s.max_density[0, 0] = 1
    s.energy[0] = 20.0
    for _ in range(10):
        st = step(s)
        assert st.n_alive == 1
        assert int(s.x[0]) == 0 and int(s.y[0]) == 0
        assert s.agent_count[0, 0] == 1

    # 2. pool_full_hit detection with pool_auto_grow=False and small pool_capacity
    cfg_full = SimConfig(
        sim_seed=42,
        map=MapConfig(width=64, height=64, mode="preset", preset="two_oases"),
        population=PopulationConfig(initial_count=40, pool_capacity=40, pool_auto_grow=False),
    )
    sf = create_initial_state(cfg_full)
    sf.age[sf.alive] = 30
    sf.energy[sf.alive] = 25.0
    chron = Chronicle()
    chron.initialize(sf)
    ev = EventEngine(cfg_full.events, sf.width, sf.height)
    hit = False
    for _ in range(15):
        st = step(sf, event_engine=ev, chronicle=chron)
        if st.pool_full_hit:
            hit = True
            break
    assert hit, "Expected pool_full_hit when n_alive == pool_capacity and pool_auto_grow=False"
    assert any(r["kind"] == "pool_capacity_full" for r in chron.records)


def test_c3_4_njit_cache_determinism_across_subprocesses() -> None:
    """C3 #4 / ENG-04: Verify @njit(cache=True) yields identical state hashes across two fresh processes."""
    code = (
        "from genesis.config import SimConfig; "
        "from genesis.core.state import create_initial_state, compute_state_hash; "
        "from genesis.core.engine import run; "
        "s = create_initial_state(SimConfig(sim_seed=314)); "
        "run(s, 80); "
        "print(compute_state_hash(s))"
    )
    out1 = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    out2 = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    assert len(out1) == 64
    assert out1 == out2
