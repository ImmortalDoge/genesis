"""E15: Viral latency and ERV as adaptations to harsh seasonality (with delta_t_season ablation)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from genesis.config import MapConfig, PopulationConfig, SeasonConfig, SimConfig
from genesis.core.engine import run
from genesis.core.genetics import GENE_NEUTRAL_0, GENE_NEUTRAL_1
from genesis.core.state import create_initial_state
from genesis.experiments.runner import SeriesRunner
from genesis.experiments.stats import (
    bootstrap_ci_json,
    holm_summary,
    mcnemar_exact,
    neutral_vs_half_test,
    paired_diffs,
    paired_wilcoxon_summary,
)


def _build_e15_config(arm: str, seed: int, horizon: int) -> SimConfig:
    if arm == "seasonal_full":
        amp = 0.75
        delta_t_season = 6.0
    elif arm == "seasonal_food_only":
        amp = 0.75
        delta_t_season = 0.0
    elif arm == "perpetual_summer":
        amp = 0.0
        delta_t_season = 0.0
    else:
        raise ValueError(f"Unknown E15 arm: {arm!r}")

    cfg = SimConfig(
        sim_seed=seed,
        horizon=horizon,
        map=MapConfig(width=64, height=64, mode="preset", preset="two_oases"),
        season=SeasonConfig(amplitude=amp, period=100, s_min=0.15),
        population=PopulationConfig(initial_count=200, pool_capacity=20_000),
        extensions={
            "virology": {
                "enabled": True,
                "init_infected": 12,
                "init_latency": 0.25,
                "evolution_enabled": True,
                "latency_enabled": True,
                "erv_enabled": True,
                "delta_t_season": delta_t_season,
            }
        },
    )
    cfg.validate()
    return cfg


def _worker_e15(args: tuple[str, int, int]) -> dict[str, Any]:
    arm, seed, horizon = args
    cfg = _build_e15_config(arm, seed, horizon)
    state = create_initial_state(cfg)
    hist = run(state, horizon, stop_on_extinction=True)

    # Tail window strictly anchored to horizon (never pre-extinction early ticks!)
    tail_tick = max(1, int(0.75 * horizon))
    lat_vals = [
        float(h.ext_metrics["ext_virology_mean_latency"])
        for h in hist
        if h.tick >= tail_tick
        and (int(h.ext_metrics["ext_virology_n_active"]) + int(h.ext_metrics["ext_virology_n_latent"])) > 0
    ]
    eq_latency = float(np.mean(lat_vals)) if lat_vals else float("nan")
    reached_horizon = bool(hist and hist[-1].tick >= horizon)
    last_m = hist[-1].ext_metrics if reached_horizon else {}
    n_act_end = int(last_m.get("ext_virology_n_active", 0))
    n_lat_end = int(last_m.get("ext_virology_n_latent", 0))
    n_erv_end = int(last_m.get("ext_virology_n_erv", 0))
    ep_persisted = (n_act_end + n_lat_end) > 0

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
        "n_active_final": n_act_end,
        "n_latent_final": n_lat_end,
        "n_erv_final": n_erv_end,
        "cum_erv": int(state.extensions["virology"].meta["cum_erv_integrations"]),
        "epidemic_persisted": ep_persisted,
        "eq_mean_latency": eq_latency,
        "mean_neutral_0": n0,
        "mean_neutral_1": n1,
    }


def run_e15_latency_seasonality(
    out_dir: str | Path,
    *,
    seeds: list[int] | None = None,
    horizon: int = 2000,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """E15 (virology V4): Latency & ERV evolution in seasonal vs perpetual summer climate (+ delta_t_season ablation)."""
    seeds = seeds if seeds is not None else list(range(15_000, 15_030))
    arms = ("seasonal_full", "seasonal_food_only", "perpetual_summer")
    tasks = [(arm, s, horizon) for arm in arms for s in seeds]
    runner = SeriesRunner(out_dir, cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, table_format=table_format)
    rows, _ = runner.map(_worker_e15, tasks)

    by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[int(r["seed"])] = r

    summary: dict[str, Any] = {}
    for arm in arms:
        rlist = [by_arm[arm][s] for s in seeds]
        summary[arm] = {
            "n_seeds": len(rlist),
            "epidemic_persistence_rate": round(float(np.mean([r["epidemic_persisted"] for r in rlist])), 4),
            "eq_mean_latency": bootstrap_ci_json([r["eq_mean_latency"] for r in rlist], seed=15),
            "n_erv_final": bootstrap_ci_json([r["n_erv_final"] for r in rlist], seed=15),
            "cum_erv": bootstrap_ci_json([r["cum_erv"] for r in rlist], seed=15),
            "neutral_0_check": neutral_vs_half_test(np.asarray([r["mean_neutral_0"] for r in rlist], dtype=np.float64)),
            "neutral_1_check": neutral_vs_half_test(np.asarray([r["mean_neutral_1"] for r in rlist], dtype=np.float64)),
        }

    seas_full = [by_arm["seasonal_full"][s] for s in seeds]
    seas_food = [by_arm["seasonal_food_only"][s] for s in seeds]
    summer = [by_arm["perpetual_summer"][s] for s in seeds]
    test_keys = (
        "seasonal_full_vs_summer_latency",
        "seasonal_food_only_vs_summer_latency",
        "seasonal_full_vs_summer_persistence_mcnemar",
        "seasonal_full_vs_summer_n_erv",
    )
    tests: dict[str, Any] = {
        "seasonal_full_vs_summer_latency": paired_wilcoxon_summary(
            paired_diffs([r["eq_mean_latency"] for r in seas_full], [r["eq_mean_latency"] for r in summer])
        ),
        "seasonal_food_only_vs_summer_latency": paired_wilcoxon_summary(
            paired_diffs([r["eq_mean_latency"] for r in seas_food], [r["eq_mean_latency"] for r in summer])
        ),
        "seasonal_full_vs_summer_persistence_mcnemar": mcnemar_exact(
            [bool(r["epidemic_persisted"]) for r in summer],
            [bool(r["epidemic_persisted"]) for r in seas_full],
        ),
        "seasonal_full_vs_summer_n_erv": paired_wilcoxon_summary(
            paired_diffs([r["n_erv_final"] for r in seas_full], [r["n_erv_final"] for r in summer])
        ),
    }
    tests["holm_bonferroni_alpha001"] = holm_summary(tests, test_keys, alpha=0.01)

    artifacts = runner.save_raw_table(rows)
    report = {
        "experiment": "E15_latency_erv_seasonality",
        "horizon": horizon,
        "artifacts": artifacts,
        "arms": summary,
        "tests": tests,
    }
    runner.save_manifest(report)
    return report
