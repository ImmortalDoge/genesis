"""Tests for statistical helpers, YAML presets, and end-to-end run/branch execution."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from genesis.config import SimConfig
from genesis.experiments import (
    compute_recovery_time,
    execute_single_run,
    holm_bonferroni,
    kaplan_meier_median,
    mcnemar_exact,
    tost_equivalence,
)


def test_statistical_helpers():
    adj = holm_bonferroni([0.04, 0.002, 0.02])
    assert np.allclose(adj, [0.04, 0.006, 0.04])

    mcn = mcnemar_exact([False, False, False, True], [True, True, False, True])
    assert mcn["b_ctrl_alive_shock_extinct"] == 2
    assert mcn["c_ctrl_extinct_shock_alive"] == 0
    assert mcn["n_discordant"] == 2

    ctrl = np.full(100, 100, dtype=np.int32)
    shock = np.full(100, 100, dtype=np.int32)
    shock[10:25] = 50  # drops during 10..24, recovers at 25 -> 20-tick streak finishes at 44 -> rec_t = 15
    rec = compute_recovery_time(ctrl, shock, shock_end_idx=10, threshold=0.9, window=20, horizon=80)
    assert rec["status"] == "recovered"
    assert rec["time"] == 15

    km = kaplan_meier_median([10, 20, 30, 40], [True, True, False, False])
    assert km == 20.0

    a = np.linspace(0.49, 0.51, 30)
    b = np.linspace(0.495, 0.515, 30)
    tost = tost_equivalence(a, b, delta_eq=0.05)
    assert tost["equivalent"] is True


def test_preset_yamls_load_and_validate():
    for fname in ("two_oases.yaml", "uniform_control.yaml", "north_south_gradient.yaml", "drought_ab.yaml"):
        cfg = SimConfig.from_yaml(Path("configs/presets") / fname)
        assert cfg.config_hash_sha256()


def test_execute_single_run_and_branch_artifacts(tmp_path: Path):
    cfg = SimConfig.from_yaml("configs/presets/two_oases.yaml")
    cfg.horizon = 60
    cfg.sim_seed = 12

    base_dir = tmp_path / "base"
    state, rows, manifest = execute_single_run(
        cfg,
        run_dir=base_dir,
        experiment_id="base_test",
        snapshot_ticks=[30],
    )
    assert state.tick == 60
    assert len(rows) == 60
    assert (base_dir / "manifest.json").is_file()
    assert (base_dir / "metrics.csv").is_file()
    assert (base_dir / "chronicle.jsonl").is_file()
    assert (base_dir / "snapshots" / "tick_000030.npz").is_file()

    # Branch from tick 30
    br_dir = tmp_path / "branch"
    br_cfg = SimConfig.from_yaml("configs/presets/drought_ab.yaml")
    br_cfg.horizon = 60
    br_cfg.events[0].start_tick = 31
    br_cfg.events[0].duration = 25
    br_state, br_rows, br_manifest = execute_single_run(
        br_cfg,
        run_dir=br_dir,
        experiment_id="branch_test",
        branch_name="drought",
        parent_snapshot_prefix=base_dir / "snapshots" / "tick_000030",
    )
    assert br_state.tick == 60
    assert len(br_rows) == 30
    assert br_manifest["parent_snapshot_sha256"] is not None
    with open(br_dir / "manifest.json", "r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["result"]["status"] == "completed"
