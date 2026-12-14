"""E1 calibration phase map (m0 x r_mult + epsilon sweep) and extinction boundary scan."""

from __future__ import annotations

import resource
from pathlib import Path
from typing import Any

import numpy as np

from genesis.config import SimConfig
from genesis.core.engine import run
from genesis.core.state import create_initial_state
from genesis.experiments.runner import SeriesRunner


def _worker_e1(args: tuple[float, float, float, int, int]) -> dict[str, Any]:
    m0, r_mult, eps, seed, horizon = args
    cfg = SimConfig(sim_seed=seed, horizon=horizon, r_multiplier=r_mult)
    cfg.genetics.m0 = m0
    cfg.season.epsilon = eps
    state = create_initial_state(cfg)
    hist = run(state, horizon, stop_on_extinction=True)
    tot_f = sum(h.act_forage for h in hist)
    tot_m = sum(h.act_move for h in hist)
    tot_r = sum(h.act_reproduce for h in hist)
    tot_sh = sum(getattr(h, "act_share", 0) for h in hist)
    tot_rest = sum(h.act_rest for h in hist)
    tot_a = max(1, tot_f + tot_m + tot_r + tot_sh + tot_rest)
    max_share = max(tot_f, tot_m, tot_r, tot_sh, tot_rest) / tot_a
    rest_share = tot_rest / tot_a
    return {
        "m0": m0,
        "r_mult": r_mult,
        "epsilon": eps,
        "seed": seed,
        "final_pop": state.n_alive,
        "extinct": state.n_alive == 0,
        "extinction_tick": hist[-1].tick if (state.n_alive == 0 and hist) else None,
        "max_action_share": max_share,
        "rest_share": rest_share,
        "worker_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
    }


def run_e1_calibration(
    out_dir: str | Path,
    seeds: list[int] | None = None,
    horizon: int = 1000,
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """Run E1 calibration phase map (m0 x r_mult) + separate epsilon sweep on sim_seed 0..29."""
    seeds = list(range(30)) if seeds is None else list(seeds)
    runner = SeriesRunner(
        out_dir=out_dir,
        cpu_frac=cpu_frac,
        max_ram_gb=max_ram_gb,
        n_workers=n_workers,
        table_format=table_format,
    )
    m0_vals = [0.15, 0.20, 0.25, 0.30, 0.35]
    r_vals = [0.5, 0.75, 1.0, 1.25, 1.5]
    eps_vals = [0.01, 0.025, 0.05, 0.10]

    grid_tasks = [(m0, rm, 0.05, s, horizon) for m0 in m0_vals for rm in r_vals for s in seeds]
    eps_tasks = [(0.25, 1.0, eps, s, horizon) for eps in eps_vals if eps != 0.05 for s in seeds]

    all_results, elapsed_sec = runner.map(_worker_e1, grid_tasks + eps_tasks)
    raw_artifacts = runner.save_raw_table(all_results, stem="runs")

    grid_results = all_results[: len(grid_tasks)]
    eps_extra_results = all_results[len(grid_tasks) :]

    grid_summary: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    for m0 in m0_vals:
        for rm in r_vals:
            sub = [r for r in grid_results if r["m0"] == m0 and r["r_mult"] == rm]
            ext_rate = float(np.mean([r["extinct"] for r in sub]))
            pops = np.array([r["final_pop"] for r in sub], dtype=np.float64)
            med_pop = float(np.median(pops))
            surv = [r for r in sub if not r["extinct"]]
            med_max_share = float(np.median([r["max_action_share"] for r in surv])) if surv else None
            med_rest_share = float(np.median([r["rest_share"] for r in surv])) if surv else None
            non_deg = (
                bool(surv)
                and all(r["max_action_share"] < 0.60 and r["rest_share"] < 0.30 for r in surv)
            )
            entry = {
                "m0": m0,
                "r_mult": rm,
                "extinction_rate": round(ext_rate, 4),
                "median_final_pop": round(med_pop, 1),
                "q25_pop": round(float(np.quantile(pops, 0.25)), 1),
                "q75_pop": round(float(np.quantile(pops, 0.75)), 1),
                "median_max_action_share": round(med_max_share, 4) if med_max_share is not None else None,
                "median_rest_share": round(med_rest_share, 4) if med_rest_share is not None else None,
                "non_degenerate": non_deg,
            }
            grid_summary.append(entry)
            if ext_rate <= 0.10 and 150 <= med_pop <= 1500 and non_deg:
                candidates.append(entry)

    eps_pool = [r for r in grid_results if r["m0"] == 0.25 and r["r_mult"] == 1.0] + eps_extra_results
    eps_summary: list[dict[str, Any]] = []
    for eps in eps_vals:
        sub = [r for r in eps_pool if r["epsilon"] == eps]
        pops = np.array([r["final_pop"] for r in sub], dtype=np.float64)
        eps_summary.append(
            {
                "epsilon": eps,
                "extinction_rate": round(float(np.mean([r["extinct"] for r in sub])), 4),
                "median_final_pop": round(float(np.median(pops)), 1),
                "q25_pop": round(float(np.quantile(pops, 0.25)), 1),
                "q75_pop": round(float(np.quantile(pops, 0.75)), 1),
            }
        )

    selected = None
    if candidates:
        candidates.sort(key=lambda e: (e["m0"] - 0.25) ** 2 + (e["r_mult"] - 1.0) ** 2)
        selected = candidates[0]

    report = {
        "experiment": "E1",
        "seed_split": "calibration",
        "seeds": seeds,
        "horizon": horizon,
        "repeats": len(seeds),
        "total_runs": len(all_results),
        "elapsed_sec": round(elapsed_sec, 2),
        "artifacts": raw_artifacts,
        "effective_base_config": SimConfig(horizon=horizon).to_dict(),
        "grid_summary": grid_summary,
        "epsilon_sweep": eps_summary,
        "selected_baseline": selected,
    }
    runner.save_manifest(report)
    return report


def run_e1_extinction_boundary(
    out_dir: str | Path,
    seeds: list[int] | None = None,
    horizon: int = 1000,
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """Extended E1 scan over harsher (m0 x r_mult) to locate the extinction phase boundary."""
    seeds = list(range(30)) if seeds is None else list(seeds)
    runner = SeriesRunner(
        out_dir=out_dir,
        cpu_frac=cpu_frac,
        max_ram_gb=max_ram_gb,
        n_workers=n_workers,
        table_format=table_format,
    )
    m0_vals = [0.25, 0.45, 0.65, 0.85, 1.10]
    r_vals = [0.02, 0.05, 0.10, 0.20, 0.35]
    tasks = [(m0, rm, 0.05, s, horizon) for m0 in m0_vals for rm in r_vals for s in seeds]

    results, elapsed_sec = runner.map(_worker_e1, tasks)
    raw_artifacts = runner.save_raw_table(results, stem="runs")

    grid_summary: list[dict[str, Any]] = []
    for m0 in m0_vals:
        for rm in r_vals:
            sub = [r for r in results if r["m0"] == m0 and r["r_mult"] == rm]
            ext_rate = float(np.mean([r["extinct"] for r in sub]))
            pops = np.array([r["final_pop"] for r in sub], dtype=np.float64)
            ext_ticks = [r["extinction_tick"] for r in sub if r["extinction_tick"] is not None]
            grid_summary.append(
                {
                    "m0": m0,
                    "r_mult": rm,
                    "extinction_rate": round(ext_rate, 4),
                    "median_final_pop": round(float(np.median(pops)), 1),
                    "median_extinction_tick": round(float(np.median(ext_ticks)), 1) if ext_ticks else None,
                }
            )

    max_worker_rss = max(r["worker_rss_mb"] for r in results) if results else 0.0
    report = {
        "experiment": "E1_boundary",
        "seed_split": "calibration",
        "seeds": seeds,
        "horizon": horizon,
        "repeats": len(seeds),
        "resource_limits": {"cpu_frac": cpu_frac, "max_ram_gb": max_ram_gb},
        "max_worker_rss_mb": max_worker_rss,
        "est_peak_pool_ram_gb": round((max_worker_rss * runner.effective_workers) / 1024.0, 2),
        "total_runs": len(results),
        "elapsed_sec": round(elapsed_sec, 2),
        "artifacts": raw_artifacts,
        "effective_base_config": SimConfig(horizon=horizon).to_dict(),
        "grid_summary": grid_summary,
    }
    runner.save_manifest(report)
    return report
