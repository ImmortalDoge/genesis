"""Smoke and contract tests for V03-SCI-2 follow-up experiments (e13_large, e14_large, e15_sweep, e16_long)."""

from __future__ import annotations

from pathlib import Path

from genesis.experiments.v03_followup import (
    _periodic_reseed_events,
    run_e13_large_red_queen,
    run_e14_large_virulence,
    run_e15_seasonality_sweep,
    run_e16_long_dfe_rescue,
)


def test_periodic_reseed_events_schedule() -> None:
    assert _periodic_reseed_events(1000, None, 10) == []
    evs = _periodic_reseed_events(1000, 300, 8, virulence=0.45)
    assert [e.start_tick for e in evs] == [300, 600, 900]
    assert all(e.type == "ext:virology:seed_outbreak" for e in evs)
    assert len({e.params["strain_id"] for e in evs}) == 3


def test_v03_followup_smoke(tmp_path: Path) -> None:
    r13 = run_e13_large_red_queen(
        tmp_path / "e13_large",
        seeds=[901, 902],
        horizon=30,
        map_size=32,
        init_pop=40,
        init_infected=4,
        reseed_interval=15,
        reseed_count=2,
        cpu_frac=0.5,
        table_format="csv",
    )
    assert r13["experiment"] == "E13_prime_large_red_queen_mhc"
    assert set(r13["arms"].keys()) == {
        "sexual_virology_on",
        "sexual_virology_off",
        "asexual_virology_on",
        "asexual_virology_off",
    }
    assert "holm_bonferroni_alpha001" in r13["tests"]

    r14 = run_e14_large_virulence(
        tmp_path / "e14_large",
        seeds=[901, 902],
        horizon=30,
        map_size=32,
        init_infected=4,
        cpu_frac=0.5,
        table_format="csv",
    )
    assert r14["experiment"] == "E14_prime_large_virulence_tradeoff"
    assert set(r14["arms"].keys()) == {"dense_connected", "sparse_fragmented"}
    assert "holm_bonferroni_alpha001" in r14["tests"]

    r15 = run_e15_seasonality_sweep(
        tmp_path / "e15_sweep",
        seeds=[901, 902],
        horizon=30,
        cpu_frac=0.5,
        table_format="csv",
    )
    assert r15["experiment"] == "E15_prime_seasonality_sweep"
    assert set(r15["arms"].keys()) == {"amp_000", "amp_035", "amp_050", "amp_075"}
    assert "holm_bonferroni_alpha001" in r15["tests"]

    r16 = run_e16_long_dfe_rescue(
        tmp_path / "e16_long",
        seeds=[901, 902],
        horizon=40,
        branch_tick=20,
        cpu_frac=0.5,
        table_format="csv",
    )
    assert r16["branch_tick"] == 20
    assert r16["horizon"] == 40
    assert set(r16["arms"].keys()) == {"isolation_control", "genetic_rescue"}
