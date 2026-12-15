"""E14: Anderson-May virulence evolution trade-off (dense uniform vs sparse/fragmented two_oases)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from genesis.config import MapConfig, PopulationConfig, SimConfig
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


def _build_e14_config(arm: str, seed: int, horizon: int) -> SimConfig:
    if arm == "dense_connected":
        preset = "uniform_control"
        r_mult = 1.25
        init_pop = 300
    elif arm == "sparse_fragmented":
        preset = "two_oases"
        r_mult = 0.85
        init_pop = 160
    else:
        raise ValueError(f"Unknown E14 arm: {arm!r}")

    cfg = SimConfig(
        sim_seed=seed,
        horizon=horizon,
        r_multiplier=r_mult,
        map=MapConfig(width=64, height=64, mode="preset", preset=preset),
        population=PopulationConfig(initial_count=init_pop, pool_capacity=20_000),
        extensions={
            "virology": {
                "enabled": True,
                "init_infected": 12,
                "init_virulence": 0.45,
                "evolution_enabled": True,
            }
        },
    )
    cfg.validate()
    return cfg


def _worker_e14(args: tuple[str, int, int]) -> dict[str, Any]:
    arm, seed, horizon = args
    cfg = _build_e14_config(arm, seed, horizon)
    state = create_initial_state(cfg)
    hist = run(state, horizon, stop_on_extinction=True)

    # Tail window strictly anchored to horizon (extinct runs yield 0.0 mean_pop_tail and NaN eq_vir!)
    tail_tick = max(1, int(0.75 * horizon))
    tail_len = max(1, horizon - tail_tick + 1)
    tail_hist = [h for h in hist if h.tick >= tail_tick]
    active_tail = [
        float(h.ext_metrics["ext_virology_mean_virulence"])
        for h in tail_hist
        if int(h.ext_metrics["ext_virology_n_active"]) > 0
    ]
    eq_vir = float(np.mean(active_tail)) if active_tail else float("nan")
    ep_persisted = bool(hist and hist[-1].tick >= horizon and int(hist[-1].ext_metrics["ext_virology_n_active"]) > 0)
    mean_pop_tail = float(sum(h.n_alive for h in tail_hist) / float(tail_len))

    tot_deaths = sum(h.deaths_starvation + h.deaths_age + h.deaths_load + h.deaths_ext for h in hist)
    tot_ext = sum(h.deaths_ext for h in hist)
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
        "mean_pop_tail": mean_pop_tail,
        "eq_mean_virulence": eq_vir,
        "epidemic_persisted": ep_persisted,
        "ext_death_share": ext_share,
        "cum_infections": int(state.extensions["virology"].meta["cum_infections"]),
        "mean_neutral_0": n0,
        "mean_neutral_1": n1,
    }


def run_e14_virulence_tradeoff(
    out_dir: str | Path,
    *,
    seeds: list[int] | None = None,
    horizon: int = 2000,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """E14 (virology V4): Evolution of virulence in dense connected vs sparse fragmented habitats."""
    seeds = seeds if seeds is not None else list(range(14_000, 14_030))
    arms = ("dense_connected", "sparse_fragmented")
    tasks = [(arm, s, horizon) for arm in arms for s in seeds]
    runner = SeriesRunner(out_dir, cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, table_format=table_format)
    rows, _ = runner.map(_worker_e14, tasks)

    by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[int(r["seed"])] = r

    summary: dict[str, Any] = {}
    for arm in arms:
        rlist = [by_arm[arm][s] for s in seeds]
        summary[arm] = {
            "n_seeds": len(rlist),
            "epidemic_persistence_rate": round(float(np.mean([r["epidemic_persisted"] for r in rlist])), 4),
            "mean_pop_tail": bootstrap_ci_json([r["mean_pop_tail"] for r in rlist], seed=14),
            "eq_mean_virulence": bootstrap_ci_json([r["eq_mean_virulence"] for r in rlist], seed=14),
            "ext_death_share": bootstrap_ci_json([r["ext_death_share"] for r in rlist], seed=14),
            "neutral_0_check": neutral_vs_half_test(np.asarray([r["mean_neutral_0"] for r in rlist], dtype=np.float64)),
            "neutral_1_check": neutral_vs_half_test(np.asarray([r["mean_neutral_1"] for r in rlist], dtype=np.float64)),
        }

    dense = [by_arm["dense_connected"][s] for s in seeds]
    sparse = [by_arm["sparse_fragmented"][s] for s in seeds]
    test_keys = ("dense_vs_sparse_eq_virulence", "dense_vs_sparse_ext_death_share")
    tests: dict[str, Any] = {
        "dense_vs_sparse_eq_virulence": paired_wilcoxon_summary(
            paired_diffs([r["eq_mean_virulence"] for r in dense], [r["eq_mean_virulence"] for r in sparse])
        ),
        "dense_vs_sparse_ext_death_share": paired_wilcoxon_summary(
            paired_diffs([r["ext_death_share"] for r in dense], [r["ext_death_share"] for r in sparse])
        ),
    }
    tests["holm_bonferroni_alpha001"] = holm_summary(tests, test_keys, alpha=0.01)

    artifacts = runner.save_raw_table(rows)
    report = {
        "experiment": "E14_virulence_evolution_tradeoff",
        "horizon": horizon,
        "artifacts": artifacts,
        "arms": summary,
        "tests": tests,
    }
    runner.save_manifest(report)
    return report
