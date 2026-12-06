"""Tests for paired snapshot branching and isolation of control vs shock branches."""

from __future__ import annotations

from pathlib import Path

from genesis.config import EventSpec, SimConfig
from genesis.core.engine import run
from genesis.core.state import compute_state_hash, create_initial_state
from genesis.events import build_region_mask
from genesis.storage import load_snapshot, save_snapshot


def test_paired_branching_control_isolated_from_drought(tmp_path: Path):
    base_cfg = SimConfig(sim_seed=1001, horizon=200)
    base_state = create_initial_state(base_cfg)
    run(base_state, 80)

    snap_prefix = tmp_path / "fork_tick80"
    save_snapshot(base_state, snap_prefix)

    # Control branch (no events)
    ctrl = load_snapshot(snap_prefix)
    run(ctrl, 80)

    # Drought branch (left oasis only)
    drought_region = {"kind": "circle", "cx": 18, "cy": 32, "radius": 10}
    drought_state = load_snapshot(snap_prefix)
    drought_state.config.events = [
        EventSpec(
            id="drought_left",
            type="drought",
            start_tick=81,
            duration=80,
            region=drought_region,
            params={"m_r": 0.3, "m_K": 0.6},
        )
    ]
    run(drought_state, 80)

    assert compute_state_hash(ctrl) != compute_state_hash(drought_state)
    mask_left = build_region_mask(drought_region, ctrl.width, ctrl.height)
    # Active drought must reduce k_eff and r_eff strictly inside mask_left and nowhere else
    assert (drought_state.k_eff[mask_left] <= ctrl.k_eff[mask_left] * 0.6 + 1e-12).all()
    assert (drought_state.r_eff[mask_left] <= ctrl.r_eff[mask_left] * 0.3 + 1e-12).all()
    assert (drought_state.k_eff[~mask_left] == ctrl.k_eff[~mask_left]).all()
    assert drought_state.food_ledger.cum_regen < ctrl.food_ledger.cum_regen
