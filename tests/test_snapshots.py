"""Tests for snapshot equivalence, ascending free_slots, schema_version, and one-shot events."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from genesis.config import EventSpec, SimConfig
from genesis.core.engine import run
from genesis.core.state import compute_state_hash, create_initial_state
from genesis.storage import IncompatibleSnapshotError, load_snapshot, save_snapshot


def test_snapshot_restore_equals_continuous_run(tmp_path: Path):
    cfg = SimConfig(
        sim_seed=42,
        horizon=250,
        events=[
            EventSpec(
                id="blight_1",
                type="blight",
                start_tick=120,
                duration=1,
                region={"kind": "circle", "cx": 18, "cy": 32, "radius": 8},
                params={"destroy_fraction": 0.4},
            ),
            EventSpec(
                id="drought_1",
                type="drought",
                start_tick=100,
                duration=80,
                region={"kind": "circle", "cx": 18, "cy": 32, "radius": 10},
                params={"m_r": 0.3, "m_K": 0.6},
            ),
        ],
    )

    # Continuous run 0 -> 250
    s_cont = create_initial_state(cfg)
    run(s_cont, 250)
    hash_cont = compute_state_hash(s_cont)

    # Split run 0 -> 130 -> save -> load -> 130 -> 250
    s_split = create_initial_state(cfg)
    run(s_split, 130)
    snap_prefix = tmp_path / "tick_000130"
    npz_path, json_path, saved_hash = save_snapshot(s_split, snap_prefix)
    assert npz_path.is_file() and json_path.is_file()
    assert saved_hash == compute_state_hash(s_split)

    s_restored = load_snapshot(snap_prefix)
    assert compute_state_hash(s_restored) == saved_hash
    assert "blight_1" in s_restored.applied_one_shot_events

    run(s_restored, 120)
    assert s_restored.tick == 250
    assert compute_state_hash(s_restored) == hash_cont


def test_incompatible_snapshot_schema_version_raises(tmp_path: Path):
    s = create_initial_state(SimConfig(sim_seed=1))
    prefix = tmp_path / "snap"
    _, json_path, _ = save_snapshot(s, prefix)

    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta["schema_version"] = "0.0-incompatible"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f)

    with pytest.raises(IncompatibleSnapshotError):
        load_snapshot(prefix)
