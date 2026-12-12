"""Hard bitwise independence invariants for ENG-07 decision tracking and compact replay recording."""

from __future__ import annotations

from pathlib import Path

import pytest

from genesis import REPLAY_FORMAT_VERSION, SCHEMA_VERSION, SEMANTICS_VERSION
from genesis.config import EventSpec, MapConfig, ProceduralMapConfig, SimConfig
from genesis.core.decision_log import DecisionTracker
from genesis.core.engine import run
from genesis.core.state import (
    compute_state_hash,
    compute_v01a2_compat_hash,
    create_initial_state,
)
from genesis.experiments.runner import execute_single_run
from tests.test_p1a_c3_matrix import GOLDEN_V01A2_HASHES


def test_version_constants_contract() -> None:
    assert SCHEMA_VERSION == "1.3"
    assert SEMANTICS_VERSION == "1.0"
    assert REPLAY_FORMAT_VERSION == "1.0"


def _make_scenarios() -> list[tuple[str, SimConfig]]:
    return [
        (
            "two_oases_drought_blight",
            SimConfig(
                sim_seed=7,
                horizon=120,
                map=MapConfig(mode="preset", preset="two_oases", width=64, height=64),
                events=[
                    EventSpec(
                        id="dr",
                        type="drought",
                        start_tick=30,
                        duration=40,
                        region={"kind": "circle", "cx": 18, "cy": 32, "radius": 12},
                        params={"m_r": 0.30, "m_K": 0.60},
                    ),
                    EventSpec(
                        id="bl",
                        type="blight",
                        start_tick=45,
                        duration=1,
                        region={"kind": "rect", "x0": 10, "x1": 54, "y0": 10, "y1": 54},
                        params={"destroy_fraction": 0.35},
                    ),
                ],
            ),
        ),
        (
            "north_south_climate_shift",
            SimConfig(
                sim_seed=11,
                horizon=120,
                map=MapConfig(mode="preset", preset="north_south_gradient", width=64, height=64),
                events=[
                    EventSpec(
                        id="warm",
                        type="climate_shift",
                        start_tick=25,
                        duration=50,
                        region={"kind": "all"},
                        params={"delta_t": 6.0, "ramp_ticks": 10, "recovery_ticks": 10},
                    ),
                ],
            ),
        ),
        (
            "procedural_isolated_island_climate",
            SimConfig(
                sim_seed=5,
                horizon=100,
                map=MapConfig(
                    mode="procedural",
                    map_seed=42,
                    width=64,
                    height=64,
                    procedural=ProceduralMapConfig(world_archetype="isolated_island"),
                ),
                events=[
                    EventSpec(
                        id="cool",
                        type="climate_shift",
                        start_tick=20,
                        duration=40,
                        region={"kind": "all"},
                        params={"delta_t": -5.0, "ramp_ticks": 5},
                    ),
                ],
            ),
        ),
    ]


@pytest.mark.parametrize("name,cfg", _make_scenarios(), ids=[x[0] for x in _make_scenarios()])
def test_replay_stride1_and_track_all_zero_impact_on_state_hash(
    tmp_path: Path, name: str, cfg: SimConfig
) -> None:
    """Hard invariant: hash(run without replay & tracking) == hash(run with replay stride=1 & track_all)."""
    hash_before_cfg = cfg.config_hash_sha256()

    state_plain, rows_plain, manifest_plain = execute_single_run(
        cfg,
        run_dir=tmp_path / f"{name}_plain",
        experiment_id=name,
        record_replay=False,
    )
    state_rec, rows_rec, manifest_rec = execute_single_run(
        cfg,
        run_dir=tmp_path / f"{name}_rec",
        experiment_id=name,
        record_replay=True,
        replay_stride=1,
        track_all=True,
    )

    assert compute_state_hash(state_plain) == compute_state_hash(state_rec)
    assert rows_plain == rows_rec
    # CLI replay/tracking flags must never mutate SimConfig or alter config_hash_sha256
    assert cfg.config_hash_sha256() == hash_before_cfg
    assert manifest_plain["config_hash_sha256"] == manifest_rec["config_hash_sha256"]
    assert "replay" in manifest_rec["artifacts"]


@pytest.mark.parametrize("preset", ["two_oases", "north_south_gradient"])
@pytest.mark.parametrize("seed", [1, 2, 3, 42, 100])
def test_all_10_v01a2_golden_hashes_preserved_with_track_all(preset: str, seed: int) -> None:
    """All 10 frozen v0.1a.2 SHA-256 golden hashes remain identical with ENG-07 track_all=True."""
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
        map=MapConfig(mode="preset", preset=preset, width=64, height=64),
        events=events,
    )
    state = create_initial_state(cfg)
    tracker = DecisionTracker(track_all=True, mode_label="all")
    run(state, 1000, decision_tracker=tracker)

    golden = GOLDEN_V01A2_HASHES[(preset, seed)]
    assert compute_v01a2_compat_hash(state) == golden["hash"]
    assert state.n_alive == golden["n_alive"]
    assert state.next_agent_id == golden["next_agent_id"]
    assert tracker.total_records > 0
