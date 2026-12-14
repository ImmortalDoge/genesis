"""Tests for v0.1b climate_shift (D-lite `tpc_moisture`, `tpc`, `uniform_asymmetric`), ledgers, and snapshots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from genesis.config import ClimateConfig, EventSpec, MapConfig, SimConfig
from genesis.core.engine import run, step
from genesis.core.environment import (
    CLIMATE_MODE_TO_CODE,
    compute_climate_multipliers_kernel,
)
from genesis.core.state import compute_state_hash, create_initial_state
from genesis.events import EventEngine
from genesis.storage import load_snapshot, save_snapshot


def _eval_single_cell(
    t_base: float,
    moisture: float,
    delta_t: float,
    delta_m: float = 0.0,
    mode: str = "tpc_moisture",
) -> tuple[float, float]:
    ccfg = ClimateConfig(mode=mode)
    tb = np.array([[t_base]], dtype=np.float64)
    ms = np.array([[moisture]], dtype=np.float64)
    ps = np.array([[True]], dtype=np.bool_)
    dt = np.array([[delta_t]], dtype=np.float64)
    dm = np.array([[delta_m]], dtype=np.float64)
    out_r = np.empty((1, 1), dtype=np.float64)
    out_k = np.empty((1, 1), dtype=np.float64)
    compute_climate_multipliers_kernel(
        tb,
        ms,
        ps,
        dt,
        dm,
        CLIMATE_MODE_TO_CODE[mode],
        ccfg.t_opt,
        ccfg.sigma_cold,
        ccfg.sigma_warm,
        ccfg.phi_floor,
        ccfg.m_min,
        ccfg.m_max,
        ccfg.beta_w,
        ccfg.kappa_vpd,
        ccfg.kappa_m,
        ccfg.alpha_r,
        ccfg.alpha_k,
        ccfg.k_warm,
        ccfg.k_cold,
        out_r,
        out_k,
    )
    return float(out_r[0, 0]), float(out_k[0, 0])


@pytest.mark.parametrize("mode", ["tpc_moisture", "tpc", "uniform_asymmetric"])
def test_zero_shift_exact_identity(mode: str) -> None:
    mr, mk = _eval_single_cell(t_base=22.0, moisture=0.35, delta_t=0.0, delta_m=0.0, mode=mode)
    assert mr == 1.0 and mk == 1.0


def test_d_lite_physics_asymmetry_refugia_and_liebig_limit() -> None:
    # 1. Warm vs cold asymmetry at optimum (18C)
    mr_warm, mk_warm = _eval_single_cell(18.0, 0.7, +6.0, mode="tpc_moisture")
    mr_cold, mk_cold = _eval_single_cell(18.0, 0.7, -6.0, mode="tpc_moisture")
    assert mr_warm < mr_cold < 1.0
    assert mk_warm > mr_warm  # alpha_k=0.6 < alpha_r=1.0 -> K drops less sharply than r

    # 2. Latitudinal divergence under +6C warming: wet north blooms (>1), hot south degrades (<1)
    mr_north, _ = _eval_single_cell(6.0, 0.75, +6.0, mode="tpc_moisture")
    mr_south, _ = _eval_single_cell(26.0, 0.35, +6.0, mode="tpc_moisture")
    assert mr_north > 1.10
    assert mr_south < 0.45

    # 3. River oasis refuge under +6C warming: wet oasis buffers heat better than dry steppe
    mr_oasis, _ = _eval_single_cell(26.0, 0.95, +6.0, mode="tpc_moisture")
    mr_steppe, _ = _eval_single_cell(26.0, 0.20, +6.0, mode="tpc_moisture")
    assert mr_oasis > mr_steppe * 1.15

    # 4. Liebig moisture limit: dry desert does NOT falsely bloom under -6C cooling
    mr_desert_dlite, _ = _eval_single_cell(26.0, 0.15, -6.0, mode="tpc_moisture")
    mr_desert_tpc, _ = _eval_single_cell(26.0, 0.15, -6.0, mode="tpc")
    assert mr_desert_tpc > 1.40
    assert 1.0 < mr_desert_dlite < 1.10

    # 5. Independent delta_m aridification / greening
    mr_arid, _ = _eval_single_cell(18.0, 0.5, 0.0, delta_m=-0.30, mode="tpc_moisture")
    mr_green, _ = _eval_single_cell(18.0, 0.5, 0.0, delta_m=+0.30, mode="tpc_moisture")
    assert mr_arid < 0.80 and mr_green > 1.25


def test_climate_shift_temporal_profiles_and_closed_ledgers() -> None:
    """Verify ramp_ticks, plateau, recovery_ticks, permanent, and 100% FoodLedger/EnergyLedger closure."""
    cfg = SimConfig(
        sim_seed=33,
        horizon=140,
        map=MapConfig(width=48, height=48, mode="procedural", map_seed=42),
        events=[
            EventSpec(
                id="warm_wave",
                type="climate_shift",
                start_tick=20,
                duration=40,
                region={"kind": "all"},
                params={"delta_t": 8.0, "ramp_ticks": 10, "recovery_ticks": 10, "permanent": False},
            ),
            EventSpec(
                id="perm_arid",
                type="climate_shift",
                start_tick=90,
                duration=0,
                region={"kind": "all"},
                params={"delta_t": 4.0, "delta_m": -0.20, "ramp_ticks": 5, "permanent": True},
            ),
        ],
    )
    state = create_initial_state(cfg)
    ev = EventEngine(cfg.events, state.width, state.height)

    saw_cap_clip = False
    delta_ts: dict[int, float] = {}

    for _ in range(120):
        prev_f = state.total_food()
        prev_e = state.total_energy()
        st = step(state, event_engine=ev)
        curr_f = state.total_food()
        curr_e = state.total_energy()
        delta_ts[state.tick] = st.mean_delta_t

        fl = state.food_ledger
        el = state.energy_ledger
        exp_df = fl.tick_regen - fl.tick_harvested - fl.tick_cap_clip_loss - fl.tick_shock_loss
        exp_de = (
            el.tick_harvested_energy
            + el.tick_external_inflow
            - el.tick_metabolism_burn
            - el.tick_move_burn
            - el.tick_repro_overhead
            - el.tick_share_loss
            - el.tick_death_loss
        )
        assert np.isclose(curr_f - prev_f, exp_df, rtol=1e-10, atol=1e-8)
        assert np.isclose(curr_e - prev_e, exp_de, rtol=1e-10, atol=1e-8)
        assert np.all(state.food <= state.k_eff + 1e-12)
        if fl.tick_cap_clip_loss > 0.0:
            saw_cap_clip = True

    assert saw_cap_clip, "Expected non-zero cap_clip_loss when climate_shift reduced K_eff"
    # Check ramp, plateau, recovery, quiet gap, and permanent phase
    assert delta_ts[19] == 0.0
    assert 0.0 < delta_ts[20] < delta_ts[25] < delta_ts[29]
    assert np.isclose(delta_ts[30], 8.0)
    assert np.isclose(delta_ts[59], 8.0)
    assert 0.0 < delta_ts[65] < 8.0
    assert delta_ts[75] == 0.0
    assert np.isclose(delta_ts[115], 4.0)


def test_snapshot_equivalence_mid_climate_shift(tmp_path: Path) -> None:
    cfg = SimConfig(
        sim_seed=55,
        horizon=120,
        map=MapConfig(width=48, height=48, mode="procedural", map_seed=19),
        events=[
            EventSpec(
                id="warming_mid",
                type="climate_shift",
                start_tick=30,
                duration=50,
                region={"kind": "all"},
                params={"delta_t": 6.0, "ramp_ticks": 15, "recovery_ticks": 15, "permanent": False},
            )
        ],
    )
    s_cont = create_initial_state(cfg)
    run(s_cont, 110)
    h_cont = compute_state_hash(s_cont)

    s_split = create_initial_state(cfg)
    run(s_split, 40)  # mid-ramp!
    snap = tmp_path / "mid_cs"
    save_snapshot(s_split, snap)

    s_res = load_snapshot(snap)
    run(s_res, 70)
    assert compute_state_hash(s_res) == h_cont


def test_pure_moisture_shift_at_extreme_temperatures() -> None:
    """dt == 0 with dm != 0 must keep m_tpc == 1.0 even when Phi(T_base) < phi_floor."""
    for t_extreme in (-25.0, 45.0):
        mr_dlite, mk_dlite = _eval_single_cell(
            t_base=t_extreme, moisture=0.5, delta_t=0.0, delta_m=+0.1, mode="tpc_moisture"
        )
        assert np.isclose(mr_dlite, np.exp(0.1), rtol=1e-12)
        assert np.isclose(mk_dlite, np.exp(0.1) ** 0.6, rtol=1e-12)

        mr_tpc, mk_tpc = _eval_single_cell(
            t_base=t_extreme, moisture=0.5, delta_t=0.0, delta_m=+0.1, mode="tpc"
        )
        assert mr_tpc == 1.0 and mk_tpc == 1.0


def test_recovery_monotonic_when_ramp_exceeds_duration() -> None:
    """Recovery weight must decay monotonically from the peak actually reached during ramp."""
    from genesis.events import _climate_shift_weight

    ev = EventSpec(
        id="short_ramp",
        type="climate_shift",
        start_tick=10,
        duration=5,
        region={"kind": "all"},
        params={"delta_t": 6.0, "ramp_ticks": 20, "recovery_ticks": 5, "permanent": False},
    )
    peak_w, _, _ = _climate_shift_weight(ev, 14)  # last tick before recovery: 5 / 20 = 0.25
    assert np.isclose(peak_w, 0.25)
    prev = peak_w
    for t in range(15, 20):
        w, _, ended = _climate_shift_weight(ev, t)
        assert not ended
        assert 0.0 < w < prev
        prev = w
    w_end, _, ended = _climate_shift_weight(ev, 20)
    assert w_end == 0.0 and ended
