"""Tests for closed FoodLedger and EnergyLedger invariants on every single tick."""

from __future__ import annotations

import numpy as np

from genesis.config import EventSpec, GeneticsConfig, SimConfig
from genesis.core.engine import step
from genesis.core.state import create_initial_state
from genesis.events import EventEngine


def test_closed_food_and_energy_ledgers_every_tick():
    cfg = SimConfig(
        sim_seed=19,
        horizon=160,
        genetics=GeneticsConfig(conv_eff=0.8),
        events=[
            EventSpec(
                id="drought_test",
                type="drought",
                start_tick=40,
                duration=50,
                region={"kind": "circle", "cx": 18, "cy": 32, "radius": 10},
                params={"m_r": 0.3, "m_K": 0.5},
            ),
            EventSpec(
                id="blight_test",
                type="blight",
                start_tick=60,
                duration=1,
                region={"kind": "circle", "cx": 46, "cy": 32, "radius": 8},
                params={"destroy_fraction": 0.5},
            ),
        ],
    )
    state = create_initial_state(cfg)
    ev_engine = EventEngine(cfg.events, state.width, state.height)

    # Tick 0 EnergyLedger invariant: sum(E_0) == external_inflow_0
    assert np.isclose(
        state.total_energy(), state.energy_ledger.cum_external_inflow, rtol=1e-10, atol=1e-8
    )

    saw_cap_clip = False
    saw_shock_loss = False
    saw_births = False

    for _ in range(160):
        prev_food = state.total_food()
        prev_energy = state.total_energy()

        stats = step(state, event_engine=ev_engine)
        curr_food = state.total_food()
        curr_energy = state.total_energy()

        fl = state.food_ledger
        el = state.energy_ledger

        # 1. Per-tick FoodLedger closure
        expected_df = fl.tick_regen - fl.tick_harvested - fl.tick_cap_clip_loss - fl.tick_shock_loss
        assert np.isclose(curr_food - prev_food, expected_df, rtol=1e-10, atol=1e-8), (
            f"FoodLedger mismatch at tick {state.tick}: "
            f"actual={curr_food - prev_food}, expected={expected_df}"
        )

        # 2. Per-tick EnergyLedger closure (incl. share_loss from kin altruism)
        expected_de = (
            el.tick_harvested_energy
            + el.tick_external_inflow
            - el.tick_metabolism_burn
            - el.tick_move_burn
            - el.tick_repro_overhead
            - el.tick_share_loss
            - el.tick_death_loss
        )
        assert np.isclose(curr_energy - prev_energy, expected_de, rtol=1e-10, atol=1e-8), (
            f"EnergyLedger mismatch at tick {state.tick}: "
            f"actual={curr_energy - prev_energy}, expected={expected_de}"
        )
        assert np.isclose(
            el.tick_harvested_energy + el.tick_assimilation_loss,
            fl.tick_harvested,
            rtol=1e-10,
            atol=1e-8,
        )
        assert el.tick_external_inflow == 0.0

        # 3. Cumulative closure
        cum_df = fl.cum_regen - fl.cum_harvested - fl.cum_cap_clip_loss - fl.cum_shock_loss
        assert np.isclose(curr_food - state.initial_food_total, cum_df, rtol=1e-10, atol=1e-8)

        cum_de = (
            el.cum_harvested_energy
            + el.cum_external_inflow
            - el.cum_metabolism_burn
            - el.cum_move_burn
            - el.cum_repro_overhead
            - el.cum_share_loss
            - el.cum_death_loss
        )
        assert np.isclose(curr_energy, cum_de, rtol=1e-10, atol=1e-8)

        if fl.tick_cap_clip_loss > 0.0:
            saw_cap_clip = True
        if fl.tick_shock_loss > 0.0:
            saw_shock_loss = True
        if stats.births > 0:
            saw_births = True

    assert saw_cap_clip, "Expected cap_clip_loss when drought reduced K_eff"
    assert saw_shock_loss, "Expected shock_loss on blight tick"
    assert saw_births, "Expected births during 160-tick run to test E_child cap"
