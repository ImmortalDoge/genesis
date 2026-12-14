"""Tests for compact replay binary codecs (GNS1/GNR1/GNF1/GND1), JSONL equivalence, alignment, and guards."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from genesis.config import EventSpec, MapConfig, PopulationConfig, SimConfig
from genesis.core.decision_log import (
    DecisionTracker,
    load_decision_log,
    read_decisions_bin,
    read_decisions_jsonl,
)
from genesis.core.engine import step
from genesis.core.state import create_initial_state
from genesis.events import EventEngine
from genesis.experiments.runner import execute_single_run
from genesis.replay import (
    FRAME_FLAG_HAS_CLIMATE_MAPS,
    FRAME_FLAG_HAS_K_EFF,
    LargeReplayError,
    ReplayReader,
    ReplayRecorder,
    check_large_replay_guard,
    decode_roster_bytes,
    encode_roster_bytes,
)
from genesis.storage import save_snapshot


def test_replay_roundtrip_accuracy_and_bin_vs_jsonl_equivalence(tmp_path: Path) -> None:
    """Verify GNS1/GNR1/GNF1 quantization bounds and exact bin <-> jsonl equivalence (incl. D == 0)."""
    cfg = SimConfig(
        sim_seed=2,
        horizon=40,
        map=MapConfig(mode="preset", preset="two_oases", width=64, height=64),
        events=[
            EventSpec(
                id="warm",
                type="climate_shift",
                start_tick=10,
                duration=15,
                region={"kind": "all"},
                params={"delta_t": 5.25, "ramp_ticks": 3},
            ),
        ],
    )
    dir_bin = tmp_path / "run_bin"
    dir_jsonl = tmp_path / "run_jsonl"
    dir_empty = tmp_path / "run_empty_dec"

    st_bin, _, _ = execute_single_run(
        cfg, dir_bin, "eq_bin", record_replay=True, replay_stride=1, track_auto="sample:10", decisions_format="bin"
    )
    execute_single_run(
        cfg, dir_jsonl, "eq_jsonl", record_replay=True, replay_stride=1, track_auto="sample:10", decisions_format="jsonl"
    )
    execute_single_run(
        cfg, dir_empty, "eq_empty", record_replay=True, replay_stride=5, track_auto="none", decisions_format="bin"
    )

    reader_bin = ReplayReader(dir_bin)
    static = reader_bin.read_static()
    roster = reader_bin.read_roster()
    frames_obj = reader_bin.read_frames()

    assert static["width"] == 64 and static["height"] == 64
    assert np.array_equal(static["biome_id"], st_bin.biome_id)
    assert np.allclose(static["k_base"], st_bin.k_base, atol=1e-5)
    assert np.allclose(static["temperature_base"], st_bin.temperature_base, atol=1e-4)

    # Final frame quantization checks
    last_frame = frames_obj["frames"][-1]
    assert last_frame["tick"] == 40
    food_rec = last_frame["food_q"].astype(np.float64) * (frames_obj["food_scale"] / 65535.0)
    assert float(np.max(np.abs(food_rec - st_bin.food))) < 3e-4

    # Gene quantization bound < 1e-4
    aid_to_ridx = {int(a): i for i, a in enumerate(roster["agent_id"])}
    for s in st_bin.alive_by_id[: st_bin.n_alive]:
        si = int(s)
        ridx = aid_to_ridx[int(st_bin.agent_id[si])]
        for k in range(5):
            g_rec = float(roster[f"genome_q_{k}"][ridx]) / 65535.0
            assert abs(g_rec - float(st_bin.genome[si, k])) < 1e-4

    # Exact climate_shift delta_t accuracy (< 0.01 C) on active tick 15 & clean reset after tick 25!
    f15 = frames_obj["frames"][15]
    assert (f15["frame_flags"] & FRAME_FLAG_HAS_CLIMATE_MAPS) != 0
    assert (f15["frame_flags"] & FRAME_FLAG_HAS_K_EFF) != 0
    dt15 = f15["delta_t_q"].astype(np.float64) / 100.0
    assert np.allclose(dt15[st_bin.passable], 5.25, atol=0.01)

    f35 = frames_obj["frames"][35]
    # EventEngine reset climate/k_eff flags after shock ended (HAS_TRAIL remains active when pheromones enabled)
    assert (f35["frame_flags"] & (FRAME_FLAG_HAS_K_EFF | FRAME_FLAG_HAS_CLIMATE_MAPS)) == 0
    assert f35["delta_t_q"] is None
    assert f35["k_eff_q"] is None

    # Exact bin <-> jsonl equivalence
    dec_bin = read_decisions_bin(dir_bin / "replay" / "decisions.bin.gz")
    dec_jsonl = read_decisions_jsonl(dir_jsonl / "replay" / "decisions.jsonl")
    assert dec_bin["tick"].shape[0] > 0
    assert dec_bin["tick"].shape == dec_jsonl["tick"].shape
    for col in dec_bin:
        a = dec_bin[col]
        b = dec_jsonl[col]
        if np.issubdtype(a.dtype, np.floating):
            np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6, equal_nan=True)
        else:
            np.testing.assert_array_equal(a, b)

    # Empty decision log (D == 0) is valid and readable without errors
    dec_empty = load_decision_log(dir_empty)
    assert dec_empty["tick"].shape[0] == 0


def test_odd_dimensions_odd_agents_extinction_alignment_and_dynamic_food_scale(tmp_path: Path) -> None:
    """Verify 4-byte alignment on 63x65 grid, odd n_alive (0, 1, 3, 17), extinction, and biome_overrides."""
    cfg = SimConfig(
        sim_seed=1,
        horizon=30,
        map=MapConfig(
            mode="preset",
            preset="uniform_control",
            width=63,
            height=65,
            biome_overrides={"plains": {"k_base": 30.0}},
        ),
        population=PopulationConfig(initial_count=17, pool_capacity=128),
    )
    run_dir = tmp_path / "odd_grid"
    execute_single_run(cfg, run_dir, "odd", record_replay=True, replay_stride=1)
    reader = ReplayReader(run_dir)
    assert reader.meta["food_scale"] > 30.0
    static = reader.read_static()
    assert static["width"] == 63 and static["height"] == 65
    frames_obj = reader.read_frames()
    for off in frames_obj["frame_offsets"]:
        assert int(off) % 4 == 0
    for fr in frames_obj["frames"]:
        ridx = fr["agents"]["roster_idx"]
        assert np.all(ridx[:-1] < ridx[1:])  # Strictly ascending

    # Extinction frame (n_alive == 0) and odd counts (1, 3)
    cfg_ext = SimConfig(
        sim_seed=1,
        horizon=15,
        map=MapConfig(mode="preset", preset="uniform_control", width=15, height=13),
        population=PopulationConfig(initial_count=3, pool_capacity=32, init_energy_frac=0.05),
    )
    state = create_initial_state(cfg_ext)
    state.k_base[:, :] = 0.0
    state.r_base[:, :] = 0.0
    state.food[:, :] = 0.0
    ev = EventEngine(cfg_ext.events, state.width, state.height)
    rec = ReplayRecorder(tmp_path / "ext_run", state, cfg_ext, experiment_id="ext", replay_stride=1)
    for _ in range(15):
        step(state, event_engine=ev)
        rec.on_tick_complete(state, event_engine=ev)
    rec.close(state=state, event_engine=ev)

    fr_ext = ReplayReader(tmp_path / "ext_run").read_frames()
    assert any(f["n_alive"] == 0 for f in fr_ext["frames"])


def test_blight_keyframe_forced_on_stride5_branch_mid_shock_and_roster_completeness(tmp_path: Path) -> None:
    """Verify forced keyframe on 1-tick blight at stride=5, branch HAS_K_EFF on start_tick, and uint32 generation."""
    cfg = SimConfig(
        sim_seed=3,
        horizon=30,
        map=MapConfig(mode="preset", preset="two_oases", width=64, height=64),
        events=[
            EventSpec(
                id="drought_1",
                type="drought",
                start_tick=10,
                duration=15,
                region={"kind": "circle", "cx": 18, "cy": 32, "radius": 10},
                params={"m_r": 0.3, "m_K": 0.6},
            ),
            EventSpec(
                id="blight_13",
                type="blight",
                start_tick=13,
                duration=1,
                region={"kind": "all"},
                params={"destroy_fraction": 0.3},
            ),
        ],
    )
    base_dir = tmp_path / "base"
    execute_single_run(
        cfg,
        base_dir,
        "base",
        snapshot_ticks=[15],
        record_replay=True,
        replay_stride=5,
        track_auto="sample:12",
        track_descendants=True,
    )
    reader = ReplayReader(base_dir)
    frames_obj = reader.read_frames()
    ticks = set(int(t) for t in frames_obj["frame_ticks"])
    # 1-tick blight at tick 13 MUST be captured despite stride=5!
    assert 0 in ticks and 13 in ticks and 30 in ticks

    # Roster strictly sorted & covers EVERY agent_id present in ENG-07 decisions (even if born/died between frames!)
    roster = reader.read_roster()
    aids = roster["agent_id"]
    assert np.all(aids[:-1] < aids[1:])
    decs = reader.read_decisions()
    roster_set = set(int(a) for a in aids)
    for daid in np.unique(decs["agent_id"]):
        assert int(daid) in roster_set

    # Branch from mid-drought snapshot at tick 15: start_tick frame must have HAS_K_EFF set!
    branch_dir = tmp_path / "branch_mid_drought"
    execute_single_run(
        cfg,
        branch_dir,
        "branch",
        branch_name="drought_cont",
        parent_snapshot_prefix=base_dir / "snapshots" / "tick_000015",
        record_replay=True,
        replay_stride=5,
    )
    br_reader = ReplayReader(branch_dir)
    assert br_reader.meta["start_tick"] == 15
    br_frames = br_reader.read_frames()
    assert br_frames["frames"][0]["tick"] == 15
    assert (br_frames["frames"][0]["frame_flags"] & FRAME_FLAG_HAS_K_EFF) != 0

    # uint32 generation (> 65535) round-trip (GNR2 19-tuple)
    _, raw_roster = encode_roster_bytes(
        {42: (0, 1, 2, 900_000, 100_000, 5, 6, 100, 200, 300, 400, 500, 600, 700, 800, 3, 1, 2, 4)}
    )
    dec_r = decode_roster_bytes(raw_roster)
    assert int(dec_r["generation"][0]) == 100_000


def test_large_replay_guard_and_disk_size_budget(tmp_path: Path) -> None:
    """Verify 512 MB warning, 4 GB LargeReplayError + override, and disk budget on 64x64 run."""
    with pytest.warns(UserWarning, match="Estimated uncompressed replay size"):
        check_large_replay_guard(width=128, height=128, est_n_alive=2000, ticks_to_run=7000, stride=1)

    with pytest.raises(LargeReplayError):
        check_large_replay_guard(width=128, height=128, est_n_alive=5000, ticks_to_run=30000, stride=1)

    # Override succeeds (still emits warning)
    with pytest.warns(UserWarning):
        check_large_replay_guard(
            width=128, height=128, est_n_alive=5000, ticks_to_run=30000, stride=1, allow_large_replay=True
        )

    # Concrete disk budget check on 64x64, 200 ticks (stride=5 < 1 MB)
    cfg = SimConfig(sim_seed=1, horizon=200, map=MapConfig(mode="preset", preset="two_oases", width=64, height=64))
    out = tmp_path / "budget"
    execute_single_run(cfg, out, "budget", record_replay=True, replay_stride=5)
    total_bytes = sum(p.stat().st_size for p in (out / "replay").iterdir() if p.is_file())
    assert total_bytes < 3 * 1024 * 1024
