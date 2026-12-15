"""E13: Red Queen dynamics and MHC overdominance heterosis (2x2 sexual/asexual x virology ON/OFF)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from genesis.config import MapConfig, PopulationConfig, ReproductionConfig, SimConfig
from genesis.core.engine import run
from genesis.core.genetics import GENE_NEUTRAL_0, GENE_NEUTRAL_1
from genesis.core.state import create_initial_state
from genesis.experiments.runner import SeriesRunner
from genesis.experiments.stats import (
    bootstrap_ci_json,
    holm_summary,
    neutral_vs_half_test,
    paired_diffs,
    paired_wilcoxon_summary,
)


def _build_e13_config(arm: str, seed: int, horizon: int) -> SimConfig:
    if arm == "sexual_virology_on":
        repro_mode, vir_on = "sexual", True
    elif arm == "sexual_virology_off":
        repro_mode, vir_on = "sexual", False
    elif arm == "asexual_virology_on":
        repro_mode, vir_on = "asexual", True
    elif arm == "asexual_virology_off":
        repro_mode, vir_on = "asexual", False
    else:
        raise ValueError(f"Unknown E13 arm: {arm!r}")

    # Keep virology enabled with init_infected=0 in OFF arms for identical neutral MHC tracking
    vir_cfg: dict[str, Any] = {
        "enabled": True,
        "init_infected": 10 if vir_on else 0,
        "evolution_enabled": True,
        "beta_contact": 0.32 if vir_on else 0.0,
        "env_transmission_enabled": vir_on,
    }
    cfg = SimConfig(
        sim_seed=seed,
        horizon=horizon,
        map=MapConfig(width=64, height=64, mode="preset", preset="two_oases"),
        reproduction=ReproductionConfig(mode=repro_mode),
        population=PopulationConfig(initial_count=200, pool_capacity=20_000),
        extensions={"virology": vir_cfg},
    )
    cfg.validate()
    return cfg


def _worker_e13(args: tuple[str, int, int]) -> dict[str, Any]:
    arm, seed, horizon = args
    cfg = _build_e13_config(arm, seed, horizon)
    state = create_initial_state(cfg)
    hist = run(state, horizon, stop_on_extinction=True)

    # Tail window strictly anchored to horizon (never pre-extinction early ticks!)
    tail_tick = max(1, int(0.75 * horizon))
    tail = [h for h in hist if h.tick >= tail_tick and h.n_alive > 0]
    mean_het = float(np.mean([h.ext_metrics["ext_virology_mhc_het_frac"] for h in tail])) if tail else float("nan")
    mean_ne = float(np.mean([h.ext_metrics["ext_virology_mhc_eff_alleles"] for h in tail])) if tail else float("nan")
    mean_div = float(np.mean([h.ext_metrics["ext_virology_antigen_div"] for h in tail])) if tail else float("nan")

    tot_starv = sum(h.deaths_starvation for h in hist)
    tot_age = sum(h.deaths_age for h in hist)
    tot_load = sum(h.deaths_load for h in hist)
    tot_ext = sum(h.deaths_ext for h in hist)
    tot_deaths = tot_starv + tot_age + tot_load + tot_ext
    ext_share = float(tot_ext / tot_deaths) if tot_deaths > 0 else 0.0

    if state.n_alive > 0:
        slots = state.alive_by_id[: state.n_alive]
        n0 = float(np.mean(state.genome[slots, GENE_NEUTRAL_0]))
        n1 = float(np.mean(state.genome[slots, GENE_NEUTRAL_1]))
    else:
        n0 = float("nan")
        n1 = float("nan")

    return {
        "arm": arm,
        "seed": seed,
        "final_pop": int(state.n_alive),
        "extinct": state.n_alive == 0,
        "mhc_het_tail": mean_het,
        "mhc_ne_tail": mean_ne,
        "antigen_div_tail": mean_div,
        "deaths_ext": int(tot_ext),
        "ext_death_share": ext_share,
        "mean_neutral_0": n0,
        "mean_neutral_1": n1,
    }


def run_e13_red_queen_mhc(
    out_dir: str | Path,
    *,
    seeds: list[int] | None = None,
    horizon: int = 2000,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """E13 (virology V4): 2x2 Red Queen & MHC balancing selection (sexual vs asexual x virology ON vs OFF)."""
    seeds = seeds if seeds is not None else list(range(13_000, 13_030))
    arms = (
        "sexual_virology_on",
        "sexual_virology_off",
        "asexual_virology_on",
        "asexual_virology_off",
    )
    tasks = [(arm, s, horizon) for arm in arms for s in seeds]
    runner = SeriesRunner(out_dir, cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, table_format=table_format)
    rows, _ = runner.map(_worker_e13, tasks)

    by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[int(r["seed"])] = r

    summary: dict[str, Any] = {}
    for arm in arms:
        rlist = [by_arm[arm][s] for s in seeds]
        summary[arm] = {
            "n_seeds": len(rlist),
            "extinction_rate": round(float(np.mean([r["extinct"] for r in rlist])), 4),
            "final_pop": bootstrap_ci_json([r["final_pop"] for r in rlist], seed=13),
            "mhc_het_tail": bootstrap_ci_json([r["mhc_het_tail"] for r in rlist], seed=13),
            "mhc_ne_tail": bootstrap_ci_json([r["mhc_ne_tail"] for r in rlist], seed=13),
            "antigen_div_tail": bootstrap_ci_json([r["antigen_div_tail"] for r in rlist], seed=13),
            "ext_death_share": bootstrap_ci_json([r["ext_death_share"] for r in rlist], seed=13),
            "neutral_0_check": neutral_vs_half_test(np.asarray([r["mean_neutral_0"] for r in rlist], dtype=np.float64)),
            "neutral_1_check": neutral_vs_half_test(np.asarray([r["mean_neutral_1"] for r in rlist], dtype=np.float64)),
        }

    sex_on = [by_arm["sexual_virology_on"][s] for s in seeds]
    sex_off = [by_arm["sexual_virology_off"][s] for s in seeds]
    asex_on = [by_arm["asexual_virology_on"][s] for s in seeds]

    test_keys = (
        "sexual_on_vs_off_mhc_het",
        "sexual_on_vs_off_mhc_ne",
        "asexual_vs_sexual_ext_death_share",
        "asexual_vs_sexual_final_pop_on",
    )
    tests: dict[str, Any] = {
        "sexual_on_vs_off_mhc_het": paired_wilcoxon_summary(
            paired_diffs([r["mhc_het_tail"] for r in sex_on], [r["mhc_het_tail"] for r in sex_off])
        ),
        "sexual_on_vs_off_mhc_ne": paired_wilcoxon_summary(
            paired_diffs([r["mhc_ne_tail"] for r in sex_on], [r["mhc_ne_tail"] for r in sex_off])
        ),
        "asexual_vs_sexual_ext_death_share": paired_wilcoxon_summary(
            paired_diffs([r["ext_death_share"] for r in asex_on], [r["ext_death_share"] for r in sex_on])
        ),
        "asexual_vs_sexual_final_pop_on": paired_wilcoxon_summary(
            paired_diffs([r["final_pop"] for r in asex_on], [r["final_pop"] for r in sex_on])
        ),
    }
    tests["holm_bonferroni_alpha001"] = holm_summary(tests, test_keys, alpha=0.01)

    artifacts = runner.save_raw_table(rows)
    report = {
        "experiment": "E13_red_queen_mhc_overdominance",
        "horizon": horizon,
        "artifacts": artifacts,
        "arms": summary,
        "tests": tests,
    }
    runner.save_manifest(report)
    return report
