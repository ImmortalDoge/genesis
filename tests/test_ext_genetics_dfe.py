"""G1 acceptance tests for genetics_ext (ext_id = 4): 2-class 128-bit DFE, Muller's Ratchet, ledgers, snapshots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from genesis.config import SimConfig
from genesis.core.engine import run, step
from genesis.core.state import compute_state_hash, create_initial_state
from genesis.storage import load_snapshot, save_snapshot


def _make_dfe_config(
    *,
    sim_seed: int = 101,
    horizon: int = 80,
    sexual: bool = True,
    **ext_overrides: float | bool,
) -> SimConfig:
    cfg = SimConfig(sim_seed=sim_seed, horizon=horizon)
    cfg.genetics.inbreeding_effect_mode = "off"
    cfg.reproduction.mode = "sexual" if sexual else "asexual"
    ext_cfg: dict[str, float | bool] = {"enabled": True}
    ext_cfg.update(ext_overrides)
    cfg.extensions = {"genetics_ext": ext_cfg}
    cfg.validate()
    return cfg


def test_g1_double_counting_guard_and_validation() -> None:
    """genetics_ext rejects active core inbreeding_effect_mode unless allow_core_load_stacking=True."""
    cfg_bad = SimConfig(sim_seed=1, horizon=10, extensions={"genetics_ext": {"enabled": True}})
    with pytest.raises(ValueError, match="inbreeding_effect_mode == 'off'"):
        cfg_bad.validate()

    cfg_override = SimConfig(
        sim_seed=1,
        horizon=10,
        extensions={"genetics_ext": {"enabled": True, "allow_core_load_stacking": True}},
    )
    cfg_override.validate()

    cfg_bad_param = SimConfig(sim_seed=1, horizon=10)
    cfg_bad_param.genetics.inbreeding_effect_mode = "off"
    cfg_bad_param.extensions = {"genetics_ext": {"enabled": True, "mu_mild": 1.5}}
    with pytest.raises(ValueError, match="mu_mild"):
        cfg_bad_param.validate()

    # Non-finite (NaN / inf) and bool values must be rejected strictly
    for bad_ext in (
        {"enabled": True, "s_mort_lethal": float("nan")},
        {"enabled": True, "s_met_mild": float("inf")},
        {"enabled": True, "h_lethal": True},
    ):
        cfg_nan = SimConfig(sim_seed=1, horizon=10)
        cfg_nan.genetics.inbreeding_effect_mode = "off"
        cfg_nan.extensions = {"genetics_ext": bad_ext}
        with pytest.raises(ValueError):
            cfg_nan.validate()


def test_g1_closed_ledgers_juvenile_age_boundary_and_empty_guard() -> None:
    """Verify exact closed ledgers, a_next = age + 1 < maturity_age boundary, and n_alive == 0 zero guard."""
    cfg = _make_dfe_config(sim_seed=12, horizon=60)
    st = create_initial_state(cfg)
    assert st._ext_runtime is not None
    st._ext_runtime.debug_validate = True

    total_deaths_ext = 0
    for _ in range(50):
        pf = st.total_food()
        pe = st.total_energy()
        stats = step(st)
        fl = st.food_ledger
        el = st.energy_ledger
        assert np.isclose(
            st.total_food() - pf,
            fl.tick_regen - fl.tick_harvested - fl.tick_cap_clip_loss - fl.tick_shock_loss + fl.tick_ext_inflow - fl.tick_ext_outflow,
            rtol=1e-10,
            atol=1e-8,
        )
        assert np.isclose(
            st.total_energy() - pe,
            el.tick_harvested_energy
            + el.tick_external_inflow
            - el.tick_metabolism_burn
            - el.tick_move_burn
            - el.tick_repro_overhead
            - el.tick_share_loss
            - el.tick_death_loss
            - el.tick_ext_energy_drain,
            rtol=1e-10,
            atol=1e-8,
        )
        assert stats.deaths_load == 0  # core inbreeding_effect_mode == 'off'
        total_deaths_ext += stats.deaths_ext
    assert total_deaths_ext > 0

    # Explicit boundary check: age == maturity_age - 1 -> a_next == maturity_age -> ZERO juvenile mortality
    cfg_b = _make_dfe_config(
        sim_seed=7,
        horizon=5,
        s_mort_lethal=50.0,
        s_mort_mild=50.0,
        s_mort_adult_mild=0.0,
    )
    st_b = create_initial_state(cfg_b)
    mat = cfg_b.lifecycle.maturity_age
    # Set all alive agents to age = maturity_age - 1 (so a_next == maturity_age), full lethal chromosomes
    ext_s = st_b.extensions["genetics_ext"]
    for i in range(st_b.n_alive):
        s = int(st_b.alive_by_id[i])
        st_b.age[s] = np.int32(mat - 1)
        st_b.energy[s] = 50.0
        ext_s.arrays["lethal_a"][s] = np.uint64(0xFFFFFFFFFFFFFFFF)
        ext_s.arrays["lethal_b"][s] = np.uint64(0xFFFFFFFFFFFFFFFF)
    stats_b = step(st_b)
    assert stats_b.deaths_ext == 0

    # Empty population (n_alive == 0): fixed_*_loci MUST be 0 (not 64!)
    cfg_zero = _make_dfe_config(sim_seed=5, horizon=3)
    cfg_zero.population.initial_count = 0
    st_z = create_initial_state(cfg_zero)
    stats_z = step(st_z)
    assert stats_z.ext_metrics["ext_genetics_ext_fixed_lethal_loci"] == 0
    assert stats_z.ext_metrics["ext_genetics_ext_fixed_mild_loci"] == 0
    assert stats_z.ext_metrics["ext_genetics_ext_min_load_mild"] == 0
    assert stats_z.ext_metrics["ext_genetics_ext_min_load_total"] == 0


def test_g1_mullers_ratchet_monotonicity_theorem_in_asexual() -> None:
    """Theorem: in asexual mode with n_alive > 0 and no migration, min_load_{lethal,mild,total} never decrease."""
    cfg = _make_dfe_config(
        sim_seed=33,
        horizon=120,
        sexual=False,
        init_q_mild=0.05,
        mu_mild=0.008,  # amplified to guarantee multiple irreversible ratchet clicks within 120 ticks
        mu_lethal=0.001,
    )
    st = create_initial_state(cfg)
    prev_l = -1
    prev_m = -1
    prev_tot = -1
    first_m: int | None = None
    last_m: int | None = None

    for _ in range(120):
        stats = step(st)
        assert st.n_alive > 0
        ml = int(stats.ext_metrics["ext_genetics_ext_min_load_lethal"])
        mm = int(stats.ext_metrics["ext_genetics_ext_min_load_mild"])
        mt = int(stats.ext_metrics["ext_genetics_ext_min_load_total"])
        if prev_m >= 0:
            assert ml >= prev_l, f"Muller's Ratchet violation in lethal: {ml} < {prev_l} at tick {st.tick}"
            assert mm >= prev_m, f"Muller's Ratchet violation in mild: {mm} < {prev_m} at tick {st.tick}"
            assert mt >= prev_tot, f"Muller's Ratchet violation in total: {mt} < {prev_tot} at tick {st.tick}"
        else:
            first_m = mm
        prev_l, prev_m, prev_tot = ml, mm, mt
        last_m = mm

    assert first_m is not None and last_m is not None
    assert last_m > first_m, f"Expected irreversible ratchet clicks in asexual clone: {first_m} -> {last_m}"


def test_g1_snapshot_roundtrip_and_pool_grow(tmp_path: Path) -> None:
    """Snapshot save/load + pool_auto_grow with genetics_ext gives exact bitwise compute_state_hash."""
    cfg = _make_dfe_config(sim_seed=91, horizon=60)
    cfg.population.pool_capacity = 260
    cfg.population.pool_auto_grow = True
    cfg.population.max_pool_capacity = 2000

    st_cont = create_initial_state(cfg)
    run(st_cont, 45)

    st_split = create_initial_state(cfg)
    run(st_split, 20)
    save_snapshot(st_split, tmp_path / "dfe_t20")
    st_load = load_snapshot(tmp_path / "dfe_t20")
    run(st_load, 25)
    assert compute_state_hash(st_load) == compute_state_hash(st_cont)
