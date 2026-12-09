"""Experiment orchestrator (E1–E4), statistical tests, multiprocessing, and benchmarks."""

from __future__ import annotations

import copy
import multiprocessing as mp
import os
import resource
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sp_stats

from genesis import MODEL_ID, SCHEMA_VERSION
from genesis.config import EventSpec, MapConfig, PopulationConfig, SimConfig
from genesis.core.chronicle import Chronicle
from genesis.core.engine import run, step
from genesis.core.genetics import (
    GENE_MOBILITY,
    GENE_NAMES,
    GENE_NEUTRAL_0,
    GENE_NEUTRAL_1,
    GENE_STORAGE,
    GENE_VISION,
)
from genesis.core.state import WorldState, create_initial_state
from genesis.events import EventEngine
from genesis.storage import (
    build_run_manifest,
    extract_metrics_row,
    get_git_commit,
    load_snapshot,
    save_json,
    save_snapshot,
    write_metrics_csv,
)
from genesis.worldgen.biomes import (
    BIOME_ARID,
    BIOME_FOREST_FERTILE,
    BIOME_HIGHLANDS,
    BIOME_NAMES,
    BIOME_PLAINS,
    BIOME_RIVER_OASIS,
)
from genesis.worldgen.presets import (
    get_virtual_gradient_biomes,
    get_virtual_two_oases_biomes,
)


# ---------------------------------------------------------------------------
# Statistical utilities
# ---------------------------------------------------------------------------


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        if val > running_max:
            running_max = val
        adjusted[orig_idx] = running_max
    return adjusted


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the median."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    meds = np.median(arr[idx], axis=1)
    lo, hi = np.quantile(meds, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (float(lo), float(hi))


def mcnemar_exact(extinct_ctrl: list[bool], extinct_shock: list[bool]) -> dict[str, Any]:
    """Exact binomial McNemar test on paired binary extinction outcomes."""
    b = sum(1 for c, s in zip(extinct_ctrl, extinct_shock) if (not c) and s)
    c = sum(1 for c, s in zip(extinct_ctrl, extinct_shock) if c and (not s))
    n_disc = b + c
    if n_disc == 0:
        p = 1.0
    else:
        p = float(sp_stats.binomtest(min(b, c), n_disc, 0.5, alternative="two-sided").pvalue)
    return {
        "b_ctrl_alive_shock_extinct": b,
        "c_ctrl_extinct_shock_alive": c,
        "n_discordant": n_disc,
        "p_value": p,
        "note": "low power when discordant pairs are rare" if n_disc < 10 else "ok",
    }


def compute_recovery_time(
    ctrl_pop: np.ndarray,
    shock_pop: np.ndarray,
    shock_end_idx: int,
    threshold: float = 0.9,
    window: int = 20,
    horizon: int = 500,
) -> dict[str, Any]:
    """Compute censored recovery_time relative to control trajectory."""
    # Check if control itself went extinct after shock_end_idx
    end = min(len(ctrl_pop), len(shock_pop), shock_end_idx + horizon)
    if shock_end_idx >= end:
        return {"status": "invalid", "time": None, "recovered": False}
    if ctrl_pop[end - 1] == 0:
        return {"status": "control_extinct", "time": None, "recovered": False}

    streak = 0
    for i in range(shock_end_idx, end):
        if ctrl_pop[i] > 0 and shock_pop[i] >= threshold * ctrl_pop[i]:
            streak += 1
            if streak >= window:
                rec_t = (i - window + 1) - shock_end_idx
                return {"status": "recovered", "time": int(rec_t), "recovered": True}
        else:
            streak = 0

    return {
        "status": "extinct" if shock_pop[end - 1] == 0 else "censored",
        "time": int(end - shock_end_idx),
        "recovered": False,
    }


def kaplan_meier_median(times: list[int], recovered: list[bool]) -> float | None:
    """Kaplan-Meier median time to recovery with right censoring."""
    if not times:
        return None
    pairs = sorted(zip(times, recovered), key=lambda x: x[0])
    n_at_risk = len(pairs)
    surv = 1.0
    i = 0
    while i < len(pairs):
        t = pairs[i][0]
        d = 0
        c = 0
        while i < len(pairs) and pairs[i][0] == t:
            if pairs[i][1]:
                d += 1
            else:
                c += 1
            i += 1
        if d > 0 and n_at_risk > 0:
            surv *= 1.0 - d / n_at_risk
            if surv <= 0.5:
                return float(t)
        n_at_risk -= d + c
    return None  # Median not reached within horizon


def tost_equivalence(a: np.ndarray, b: np.ndarray, delta_eq: float) -> dict[str, Any]:
    """Two One-Sided Tests (Welch TOST) for equivalence within [-delta_eq, +delta_eq]."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    diff = float(np.mean(x) - np.mean(y))
    se = float(np.sqrt(np.var(x, ddof=1) / len(x) + np.var(y, ddof=1) / len(y)))
    if se == 0.0:
        p = 0.0 if abs(diff) < delta_eq else 1.0
        return {
            "diff": diff,
            "ci95_diff": [diff, diff],
            "delta_eq": float(delta_eq),
            "p_tost": p,
            "equivalent": abs(diff) < delta_eq,
        }

    # Welch-Satterthwaite df
    v1 = np.var(x, ddof=1) / len(x)
    v2 = np.var(y, ddof=1) / len(y)
    df = float(((v1 + v2) ** 2) / ((v1**2) / (len(x) - 1) + (v2**2) / (len(y) - 1)))

    t_crit = float(sp_stats.t.ppf(0.975, df))
    ci95 = [round(diff - t_crit * se, 6), round(diff + t_crit * se, 6)]

    # H01: diff <= -delta_eq (right-tailed), H02: diff >= +delta_eq (left-tailed)
    t1 = (diff + delta_eq) / se
    t2 = (diff - delta_eq) / se
    p1 = float(sp_stats.t.sf(t1, df))
    p2 = float(sp_stats.t.cdf(t2, df))
    p_tost = max(p1, p2)
    return {
        "diff": round(diff, 6),
        "ci95_diff": ci95,
        "delta_eq": float(delta_eq),
        "p_tost": p_tost,
        "equivalent": p_tost < 0.01,
    }


def neutral_vs_half_test(values: np.ndarray, delta_eq: float = 0.05) -> dict[str, Any]:
    """Test whether per-seed neutral gene means deviate from 0.5 (Wilcoxon + 1-sample TOST)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size < 3:
        return {"n": int(arr.size), "mean": None, "median": None, "p_wilcoxon_vs_05": None, "p_tost_05": None}
    centered = arr - 0.5
    p_wilc = (
        float(sp_stats.wilcoxon(centered, alternative="two-sided").pvalue)
        if np.any(centered != 0.0)
        else 1.0
    )
    mean_v = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(arr.size))
    df = arr.size - 1
    if se > 0:
        t1 = (mean_v - 0.5 + delta_eq) / se
        t2 = (mean_v - 0.5 - delta_eq) / se
        p_tost = max(float(sp_stats.t.sf(t1, df)), float(sp_stats.t.cdf(t2, df)))
    else:
        p_tost = 0.0 if abs(mean_v - 0.5) < delta_eq else 1.0
    return {
        "n": int(arr.size),
        "mean": round(mean_v, 4),
        "median": round(float(np.median(arr)), 4),
        "ci95_median": [round(x, 4) for x in bootstrap_ci(arr, n_boot=5000, seed=19)],
        "p_wilcoxon_vs_05": p_wilc,
        "delta_eq": delta_eq,
        "p_tost_05": p_tost,
        "equivalent_to_05": p_tost < 0.01,
    }


def _summarize_demographics(hist: list[Any], horizon: int) -> dict[str, Any]:
    tot_births = sum(h.births for h in hist)
    tot_starv = sum(h.deaths_starvation for h in hist)
    tot_age = sum(h.deaths_age for h in hist)
    tot_deaths = tot_starv + tot_age
    tot_death_age = sum(h.death_age_sum for h in hist)
    final_gen = hist[-1].mean_generation if hist else 0.0
    return {
        "total_births": tot_births,
        "total_deaths": tot_deaths,
        "starvation_death_share": round(tot_starv / tot_deaths, 4) if tot_deaths > 0 else None,
        "age_death_share": round(tot_age / tot_deaths, 4) if tot_deaths > 0 else None,
        "mean_age_at_death": round(tot_death_age / tot_deaths, 2) if tot_deaths > 0 else None,
        "final_mean_generation": round(final_gen, 2),
        "mean_generation_time_ticks": round(horizon / final_gen, 2) if final_gen > 0 else None,
    }


def within_run_permutation_p(
    values: np.ndarray,
    is_group_b: np.ndarray,
    n_perm: int = 2000,
    seed: int = 0,
) -> float:
    """Two-sided permutation test of standardized difference D = (mean_B - mean_A) / s_pooled."""
    rng = np.random.default_rng(seed)
    obs = _standardized_diff(values[~is_group_b], values[is_group_b])
    if np.isnan(obs):
        return float("nan")
    n = len(values)
    n_b = int(np.sum(is_group_b))
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        d = _standardized_diff(values[perm[n_b:]], values[perm[:n_b]])
        if abs(d) >= abs(obs):
            count += 1
    return (count + 1) / (n_perm + 1)


def _standardized_diff(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    pooled = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    if pooled <= 1e-12:
        return 0.0
    return float((np.mean(b) - np.mean(a)) / pooled)


# ---------------------------------------------------------------------------
# Single run & Branch execution
# ---------------------------------------------------------------------------


def execute_single_run(
    config: SimConfig,
    run_dir: str | Path,
    experiment_id: str,
    branch_name: str = "main",
    snapshot_ticks: list[int] | None = None,
    parent_snapshot_prefix: str | Path | None = None,
) -> tuple[WorldState, list[dict[str, Any]], dict[str, Any]]:
    """Run a single simulation, saving config, manifest, CSV metrics, chronicle, and snapshots."""
    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    snap_set = set(snapshot_ticks or [])

    parent_snap_id: str | None = None
    parent_snap_sha: str | None = None
    if parent_snapshot_prefix is not None:
        state = load_snapshot(parent_snapshot_prefix)
        state.config = copy.deepcopy(config)
        parent_snap_id = str(parent_snapshot_prefix)
        meta_path = Path(f"{parent_snapshot_prefix}.json")
        if meta_path.is_file():
            import json

            with open(meta_path, "r", encoding="utf-8") as f:
                parent_snap_sha = json.load(f).get("state_hash_sha256")
    else:
        state = create_initial_state(config)

    config.to_yaml(out / "config.yaml")
    manifest = build_run_manifest(
        experiment_id=experiment_id,
        branch_name=branch_name,
        config=config,
        parent_snapshot_id=parent_snap_id,
        parent_snapshot_sha256=parent_snap_sha,
    )
    save_json(manifest, out / "manifest.json")

    chronicle = Chronicle(window=config.chronicle_window, drop_frac=config.chronicle_drop_frac)
    chronicle.initialize(state)
    ev_engine = EventEngine(config.events, state.width, state.height)

    rows: list[dict[str, Any]] = []
    extinction_tick: int | None = None
    ticks_to_run = max(0, config.horizon - state.tick)

    from genesis.core.state import build_kernel_params

    params = build_kernel_params(state.config)
    for _ in range(ticks_to_run):
        stats = step(
            state,
            event_engine=ev_engine,
            chronicle=chronicle,
            collect_gene_stats=True,
            params=params,
        )
        rows.append(extract_metrics_row(state, stats))
        if state.tick in snap_set:
            save_snapshot(state, out / "snapshots" / f"tick_{state.tick:06d}")
        if stats.n_alive == 0 and extinction_tick is None:
            extinction_tick = stats.tick

    write_metrics_csv(rows, out / "metrics.csv")
    chronicle.save_jsonl(out / "chronicle.jsonl")

    manifest["result"] = {
        "status": "completed",
        "final_tick": state.tick,
        "extinct": state.n_alive == 0,
        "extinction_tick": extinction_tick,
    }
    save_json(manifest, out / "manifest.json")
    return state, rows, manifest


# ---------------------------------------------------------------------------
# Resource-bounded multiprocessing helper (default: <= 80% CPU, <= 8 GB RAM)
# ---------------------------------------------------------------------------

_EST_WORKER_RAM_MB = 650.0  # Measured ~505 MB RSS per Numba worker + safety margin


def compute_safe_workers(
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    n_workers: int | None = None,
) -> int:
    """Compute worker count bounded by both CPU fraction and total RAM budget."""
    cpus = os.cpu_count() or 2
    max_by_cpu = max(1, int(cpus * cpu_frac))
    max_by_ram = max(1, int((max_ram_gb * 1024.0) // _EST_WORKER_RAM_MB))
    cap = min(max_by_cpu, max_by_ram)
    if n_workers is not None:
        return max(1, min(n_workers, cap))
    return cap


def _worker_process_init() -> None:
    """Limit per-worker threads and lower scheduling priority to keep host responsive."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        os.nice(5)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Multiprocessing worker functions for E1–E4
# ---------------------------------------------------------------------------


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
    tot_rest = sum(h.act_rest for h in hist)
    tot_a = max(1, tot_f + tot_m + tot_r + tot_rest)
    max_share = max(tot_f, tot_m, tot_r, tot_rest) / tot_a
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
) -> dict[str, Any]:
    """Run E1 calibration phase map (m0 x r_mult) + separate epsilon sweep on sim_seed 0..29."""
    seeds = list(range(30)) if seeds is None else list(seeds)
    n_workers = compute_safe_workers(cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, n_workers=n_workers)
    m0_vals = [0.15, 0.20, 0.25, 0.30, 0.35]
    r_vals = [0.5, 0.75, 1.0, 1.25, 1.5]
    eps_vals = [0.01, 0.025, 0.05, 0.10]

    grid_tasks = [(m0, rm, 0.05, s, horizon) for m0 in m0_vals for rm in r_vals for s in seeds]
    eps_tasks = [(0.25, 1.0, eps, s, horizon) for eps in eps_vals if eps != 0.05 for s in seeds]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_process_init) as ex:
        all_results = list(ex.map(_worker_e1, grid_tasks + eps_tasks))
    elapsed_sec = time.perf_counter() - t0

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

    # Epsilon sweep summary at (m0=0.25, r_mult=1.0)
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
        "schema_version": SCHEMA_VERSION,
        "model_id": MODEL_ID,
        "git_commit": get_git_commit(),
        "experiment": "E1",
        "seed_split": "calibration",
        "seeds": seeds,
        "horizon": horizon,
        "repeats": len(seeds),
        "n_workers": n_workers,
        "total_runs": len(all_results),
        "elapsed_sec": round(elapsed_sec, 2),
        "effective_base_config": SimConfig(horizon=horizon).to_dict(),
        "grid_summary": grid_summary,
        "epsilon_sweep": eps_summary,
        "selected_baseline": selected,
    }
    save_json(report, Path(out_dir) / "series_manifest.json")
    return report


def run_e1_extinction_boundary(
    out_dir: str | Path,
    seeds: list[int] | None = None,
    horizon: int = 1000,
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
) -> dict[str, Any]:
    """Extended E1 scan over harsher (m0 x r_mult) to locate the extinction phase boundary."""
    seeds = list(range(30)) if seeds is None else list(seeds)
    n_workers = compute_safe_workers(cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, n_workers=n_workers)
    m0_vals = [0.25, 0.45, 0.65, 0.85, 1.10]
    r_vals = [0.02, 0.05, 0.10, 0.20, 0.35]
    tasks = [(m0, rm, 0.05, s, horizon) for m0 in m0_vals for rm in r_vals for s in seeds]

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_process_init) as ex:
        results = list(ex.map(_worker_e1, tasks))
    elapsed_sec = time.perf_counter() - t0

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
        "schema_version": SCHEMA_VERSION,
        "model_id": MODEL_ID,
        "git_commit": get_git_commit(),
        "experiment": "E1_boundary",
        "seed_split": "calibration",
        "seeds": seeds,
        "horizon": horizon,
        "repeats": len(seeds),
        "n_workers": n_workers,
        "resource_limits": {"cpu_frac": cpu_frac, "max_ram_gb": max_ram_gb},
        "max_worker_rss_mb": max_worker_rss,
        "est_peak_pool_ram_gb": round((max_worker_rss * n_workers) / 1024.0, 2),
        "total_runs": len(results),
        "elapsed_sec": round(elapsed_sec, 2),
        "effective_base_config": SimConfig(horizon=horizon).to_dict(),
        "grid_summary": grid_summary,
    }
    save_json(report, Path(out_dir) / "series_manifest.json")
    return report


def _worker_e2(args: tuple[str, int, int, float, float]) -> dict[str, Any]:
    preset, seed, horizon, m0, r_mult = args
    cfg = SimConfig(
        sim_seed=seed,
        horizon=horizon,
        r_multiplier=r_mult,
        map=MapConfig(width=64, height=64, preset=preset),
    )
    cfg.genetics.m0 = m0
    state = create_initial_state(cfg)
    run(state, horizon, stop_on_extinction=True)

    if state.n_alive == 0:
        return {"preset": preset, "seed": seed, "extinct": True, "valid": False}

    am = state.alive
    if preset == "uniform_control":
        virt_map = get_virtual_two_oases_biomes(state.width, state.height)
        b_biome = virt_map[state.birth_y[am], state.birth_x[am]]
    else:
        b_biome = state.birth_biome[am]

    mask_a = b_biome == BIOME_RIVER_OASIS
    mask_b = (b_biome == BIOME_PLAINS) | (b_biome == BIOME_HIGHLANDS)
    n_a = int(np.sum(mask_a))
    n_b = int(np.sum(mask_b))
    if n_a < 20 or n_b < 20:
        return {"preset": preset, "seed": seed, "extinct": False, "valid": False, "n_a": n_a, "n_b": n_b}

    g = state.genome[am]
    diffs: dict[str, float] = {}
    perm_ps: dict[str, float] = {}
    sub_mask = mask_a | mask_b
    is_b_sub = mask_b[sub_mask]
    for k, name in enumerate(GENE_NAMES[:3]):
        diffs[name] = _standardized_diff(g[mask_a, k], g[mask_b, k])
        perm_ps[name] = within_run_permutation_p(g[sub_mask, k], is_b_sub, n_perm=500, seed=seed + k)
    return {
        "preset": preset,
        "seed": seed,
        "extinct": False,
        "valid": True,
        "n_a": n_a,
        "n_b": n_b,
        "diffs": diffs,
        "perm_ps": perm_ps,
    }


def run_e2_selection(
    out_dir: str | Path,
    seeds: list[int] | None = None,
    horizon: int = 2000,
    m0: float = 0.25,
    r_mult: float = 1.0,
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
) -> dict[str, Any]:
    """Run E2 spatial selection vs uniform_control on held-out seeds 1000..1029."""
    seeds = list(range(1000, 1030)) if seeds is None else list(seeds)
    n_workers = compute_safe_workers(cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, n_workers=n_workers)
    tasks = [
        (preset, s, horizon, m0, r_mult)
        for preset in ("two_oases", "uniform_control")
        for s in seeds
    ]
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_process_init) as ex:
        res = list(ex.map(_worker_e2, tasks))

    two = [r for r in res if r["preset"] == "two_oases"]
    uni = [r for r in res if r["preset"] == "uniform_control"]
    valid_two = [r for r in two if r["valid"]]
    valid_uni = [r for r in uni if r["valid"]]

    gene_tests: dict[str, Any] = {}
    raw_ps: list[float] = []
    gene_order = ["vision", "storage", "mobility"]
    alternatives = {"vision": "two-sided", "storage": "greater", "mobility": "greater"}

    for name in gene_order:
        v_two = np.array([r["diffs"][name] for r in valid_two], dtype=np.float64)
        v_uni = np.array([r["diffs"][name] for r in valid_uni], dtype=np.float64)
        if len(v_two) >= 3 and len(v_uni) >= 3:
            u_res = sp_stats.mannwhitneyu(v_two, v_uni, alternative=alternatives[name])
            p = float(u_res.pvalue)
        else:
            p = float("nan")
        raw_ps.append(p)
        gene_tests[name] = {
            "alternative": alternatives[name],
            "median_two_oases": float(np.median(v_two)) if len(v_two) else None,
            "ci_two_oases": bootstrap_ci(v_two, n_boot=5000, seed=1) if len(v_two) else None,
            "median_uniform": float(np.median(v_uni)) if len(v_uni) else None,
            "p_raw": p,
        }

    valid_p = [p if not np.isnan(p) else 1.0 for p in raw_ps]
    adj_ps = holm_bonferroni(valid_p)
    for name, p_adj in zip(gene_order, adj_ps):
        gene_tests[name]["p_holm"] = p_adj

    report = {
        "schema_version": SCHEMA_VERSION,
        "model_id": MODEL_ID,
        "experiment": "E2",
        "seed_split": "verification",
        "seeds": seeds,
        "horizon": horizon,
        "effective_base_config": SimConfig(horizon=horizon, r_multiplier=r_mult).to_dict(),
        "valid_counts": {"two_oases": len(valid_two), "uniform_control": len(valid_uni)},
        "excluded_by_min_group": {
            "two_oases": [r["seed"] for r in two if not r["valid"]],
            "uniform_control": [r["seed"] for r in uni if not r["valid"]],
        },
        "gene_tests": gene_tests,
    }
    save_json(report, Path(out_dir) / "series_manifest.json")
    return report


def _worker_e3(args: tuple[int, float, float]) -> dict[str, Any]:
    seed, m0, r_mult = args
    base_cfg = SimConfig(sim_seed=seed, horizon=1050, r_multiplier=r_mult)
    base_cfg.genetics.m0 = m0

    # Run baseline to tick 400 -> save unique snapshot for this seed
    base_state = create_initial_state(base_cfg)
    run(base_state, 400)

    with tempfile.TemporaryDirectory() as td:
        snap = Path(td) / f"seed_{seed}_t400"
        save_snapshot(base_state, snap)

        # Control branch: 400 -> 1050
        ctrl = load_snapshot(snap)
        ctrl_h1 = run(ctrl, 150)  # tick 550
        ctrl_s550 = float(np.mean(ctrl.genome[ctrl.alive, GENE_STORAGE])) if ctrl.n_alive else float("nan")
        ctrl_m550 = float(np.mean(ctrl.genome[ctrl.alive, GENE_MOBILITY])) if ctrl.n_alive else float("nan")
        ctrl_h2 = run(ctrl, 500)  # tick 1050
        ctrl_born = ctrl.alive & (ctrl.birth_tick > 550)
        ctrl_s1050 = float(np.mean(ctrl.genome[ctrl_born, GENE_STORAGE])) if np.any(ctrl_born) else float("nan")
        ctrl_m1050 = float(np.mean(ctrl.genome[ctrl_born, GENE_MOBILITY])) if np.any(ctrl_born) else float("nan")

        # Shock branch: drought on left oasis ticks 400..550
        shock = load_snapshot(snap)
        shock.config.events = [
            EventSpec(
                id="drought_left",
                type="drought",
                start_tick=401,
                duration=150,
                region={"kind": "circle", "cx": 18, "cy": 32, "radius": 10},
                params={"m_r": 0.3, "m_K": 0.6},
            )
        ]
        shock_h1 = run(shock, 150)
        shock_s550 = float(np.mean(shock.genome[shock.alive, GENE_STORAGE])) if shock.n_alive else float("nan")
        shock_m550 = float(np.mean(shock.genome[shock.alive, GENE_MOBILITY])) if shock.n_alive else float("nan")
        shock_h2 = run(shock, 500)
        shock_born = shock.alive & (shock.birth_tick > 550)
        shock_s1050 = float(np.mean(shock.genome[shock_born, GENE_STORAGE])) if np.any(shock_born) else float("nan")
        shock_m1050 = float(np.mean(shock.genome[shock_born, GENE_MOBILITY])) if np.any(shock_born) else float("nan")

    ctrl_pop = np.array([h.n_alive for h in (ctrl_h1 + ctrl_h2)], dtype=np.int32)
    shock_pop = np.array([h.n_alive for h in (shock_h1 + shock_h2)], dtype=np.int32)
    rec = compute_recovery_time(ctrl_pop, shock_pop, shock_end_idx=150, threshold=0.9, window=20, horizon=500)

    return {
        "seed": seed,
        "extinct_ctrl": ctrl.n_alive == 0,
        "extinct_shock": shock.n_alive == 0,
        "d_storage_550": shock_s550 - ctrl_s550,
        "d_mobility_550": shock_m550 - ctrl_m550,
        "d_storage_1050_born": shock_s1050 - ctrl_s1050,
        "d_mobility_1050_born": shock_m1050 - ctrl_m1050,
        "recovery": rec,
    }


def run_e3_drought(
    out_dir: str | Path,
    seeds: list[int] | None = None,
    m0: float = 0.25,
    r_mult: float = 1.0,
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
) -> dict[str, Any]:
    """Run E3 paired drought branching on held-out seeds 1000..1029 (30 separate snapshots)."""
    seeds = list(range(1000, 1030)) if seeds is None else list(seeds)
    n_workers = compute_safe_workers(cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, n_workers=n_workers)
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_process_init) as ex:
        rows = list(ex.map(_worker_e3, [(s, m0, r_mult) for s in seeds]))

    metrics_keys = [
        "d_storage_550",
        "d_mobility_550",
        "d_storage_1050_born",
        "d_mobility_1050_born",
    ]
    wilcoxon_res: dict[str, Any] = {}
    raw_ps: list[float] = []
    for k in metrics_keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        valid = vals[~np.isnan(vals)]
        if len(valid) >= 3 and np.any(valid != 0.0):
            p = float(sp_stats.wilcoxon(valid, alternative="greater").pvalue)
        else:
            p = 1.0
        raw_ps.append(p)
        wilcoxon_res[k] = {
            "n_valid": int(len(valid)),
            "median": float(np.median(valid)) if len(valid) else None,
            "ci95": bootstrap_ci(valid, n_boot=5000, seed=2) if len(valid) else None,
            "p_raw": p,
        }
    for k, p_adj in zip(metrics_keys, holm_bonferroni(raw_ps)):
        wilcoxon_res[k]["p_holm"] = p_adj

    mcn = mcnemar_exact([r["extinct_ctrl"] for r in rows], [r["extinct_shock"] for r in rows])
    rec_valid = [r["recovery"] for r in rows if r["recovery"]["status"] != "control_extinct"]
    km_med = kaplan_meier_median(
        [r["time"] for r in rec_valid], [r["recovered"] for r in rec_valid]
    )

    report = {
        "schema_version": SCHEMA_VERSION,
        "model_id": MODEL_ID,
        "experiment": "E3",
        "seed_split": "verification",
        "seeds": seeds,
        "effective_base_config": SimConfig(horizon=1050, r_multiplier=r_mult).to_dict(),
        "wilcoxon_holm": wilcoxon_res,
        "mcnemar_extinction": mcn,
        "recovery_summary": {
            "n_control_extinct": sum(1 for r in rows if r["recovery"]["status"] == "control_extinct"),
            "fraction_recovered": float(np.mean([r["recovered"] for r in rec_valid])) if rec_valid else None,
            "kaplan_meier_median_ticks": km_med,
        },
    }
    save_json(report, Path(out_dir) / "series_manifest.json")
    return report


def _worker_e4(args: tuple[str, int, int, float, float]) -> dict[str, Any]:
    order_mode, seed, horizon, m0, r_mult = args
    cfg = SimConfig(sim_seed=seed, horizon=horizon, activation_order=order_mode, r_multiplier=r_mult)
    cfg.genetics.m0 = m0
    state = create_initial_state(cfg)
    hist = run(state, horizon, stop_on_extinction=True)
    am = state.alive
    g = state.genome[am] if state.n_alive else np.empty((0, 5))
    gc = cfg.genetics
    return {
        "mode": order_mode,
        "seed": seed,
        "final_pop": float(state.n_alive),
        **{name: (float(np.mean(g[:, k])) if state.n_alive else float("nan")) for k, name in enumerate(GENE_NAMES)},
        "e_max": (float(gc.e_max_min + gc.e_max_span * np.mean(g[:, GENE_STORAGE])) if state.n_alive else float("nan")),
        "r_cont": (float(gc.r_min + gc.r_span * np.mean(g[:, GENE_VISION])) if state.n_alive else float("nan")),
        "demographics": _summarize_demographics(hist, horizon),
    }


def run_e4_order_sensitivity(
    out_dir: str | Path,
    seeds: list[int] | None = None,
    horizon: int = 2000,
    m0: float = 0.25,
    r_mult: float = 1.0,
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
) -> dict[str, Any]:
    """Run E4 TOST equivalence test (random vs id activation order)."""
    seeds = list(range(1000, 1030)) if seeds is None else list(seeds)
    n_workers = compute_safe_workers(cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, n_workers=n_workers)
    tasks = [(mode, s, horizon, m0, r_mult) for mode in ("random", "id") for s in seeds]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_process_init) as ex:
        rows = list(ex.map(_worker_e4, tasks))
    elapsed = time.perf_counter() - t0

    rnd = [r for r in rows if r["mode"] == "random"]
    ord_id = [r for r in rows if r["mode"] == "id"]

    pop_r = np.array([r["final_pop"] for r in rnd])
    pop_i = np.array([r["final_pop"] for r in ord_id])
    delta_pop = max(1.0, 0.10 * float(np.median(pop_r)))

    tost_results: dict[str, Any] = {
        "final_pop": tost_equivalence(pop_r, pop_i, delta_eq=delta_pop),
    }
    for gene in GENE_NAMES:
        vr = np.array([r[gene] for r in rnd])
        vi = np.array([r[gene] for r in ord_id])
        vr = vr[~np.isnan(vr)]
        vi = vi[~np.isnan(vi)]
        tost_results[gene] = (
            tost_equivalence(vr, vi, delta_eq=0.05) if (len(vr) >= 3 and len(vi) >= 3) else None
        )
    for pheno, deq in (("e_max", 2.0), ("r_cont", 0.2)):
        vr = np.array([r[pheno] for r in rnd])
        vi = np.array([r[pheno] for r in ord_id])
        vr = vr[~np.isnan(vr)]
        vi = vi[~np.isnan(vi)]
        tost_results[pheno] = (
            tost_equivalence(vr, vi, delta_eq=deq) if (len(vr) >= 3 and len(vi) >= 3) else None
        )

    report = {
        "schema_version": SCHEMA_VERSION,
        "model_id": MODEL_ID,
        "git_commit": get_git_commit(),
        "experiment": "E4",
        "seed_split": "verification",
        "seeds": seeds,
        "horizon": horizon,
        "n_workers": n_workers,
        "elapsed_sec": round(elapsed, 2),
        "effective_base_config": SimConfig(horizon=horizon, r_multiplier=r_mult).to_dict(),
        "tost": tost_results,
        "seed_values": {
            "random": {k: [round(r[k], 5) for r in rnd] for k in ("final_pop", *GENE_NAMES, "e_max", "r_cont")},
            "id": {k: [round(r[k], 5) for r in ord_id] for k in ("final_pop", *GENE_NAMES, "e_max", "r_cont")},
        },
    }
    save_json(report, Path(out_dir) / "series_manifest.json")
    return report


# ---------------------------------------------------------------------------
# Follow-up deep diagnostic experiments E2' and E3' (fresh seeds 2000..2029)
# ---------------------------------------------------------------------------


def _worker_e2_prime(args: tuple[str, int, int, float, float]) -> dict[str, Any]:
    preset, seed, horizon, m0, r_mult = args
    cfg = SimConfig(
        sim_seed=seed,
        horizon=horizon,
        r_multiplier=r_mult,
        map=MapConfig(width=64, height=64, preset=preset),
    )
    cfg.genetics.m0 = m0
    state = create_initial_state(cfg)
    hist = run(state, horizon, stop_on_extinction=True)
    demo = _summarize_demographics(hist, horizon)

    if state.n_alive == 0:
        return {"preset": preset, "seed": seed, "extinct": True, "valid": False, "demographics": demo}

    am = state.alive
    if preset == "uniform_control":
        virt_map = get_virtual_gradient_biomes(state.width, state.height)
        b_biome = virt_map[state.birth_y[am], state.birth_x[am]]
    else:
        b_biome = state.birth_biome[am]

    mask_a = b_biome == BIOME_RIVER_OASIS
    mask_b = (b_biome == BIOME_PLAINS) | (b_biome == BIOME_HIGHLANDS)
    n_a = int(np.sum(mask_a))
    n_b = int(np.sum(mask_b))
    g = state.genome[am]
    gc = cfg.genetics
    overall_means = {name: float(np.mean(g[:, k])) for k, name in enumerate(GENE_NAMES)}

    biome_means: dict[str, dict[str, float]] = {}
    for bid in (BIOME_RIVER_OASIS, BIOME_FOREST_FERTILE, BIOME_PLAINS, BIOME_HIGHLANDS, BIOME_ARID):
        bm = b_biome == bid
        cnt = int(np.sum(bm))
        if cnt >= 5:
            gv = float(np.mean(g[bm, GENE_VISION]))
            gs = float(np.mean(g[bm, GENE_STORAGE]))
            gm = float(np.mean(g[bm, GENE_MOBILITY]))
            biome_means[BIOME_NAMES[bid]] = {
                "count": cnt,
                **{name: float(np.mean(g[bm, k])) for k, name in enumerate(GENE_NAMES)},
                "r_cont": float(gc.r_min + gc.r_span * gv),
                "e_max": float(gc.e_max_min + gc.e_max_span * gs),
                "harvest_rate": float(gc.harvest_max - gc.harvest_span * gm),
                "move_base": float(gc.move_base_max - gc.move_base_span * gm),
            }

    if n_a < 20 or n_b < 20:
        return {
            "preset": preset,
            "seed": seed,
            "extinct": False,
            "valid": False,
            "n_a": n_a,
            "n_b": n_b,
            "n_alive": state.n_alive,
            "overall_means": overall_means,
            "biome_means": biome_means,
            "demographics": demo,
        }

    diffs = {name: _standardized_diff(g[mask_a, k], g[mask_b, k]) for k, name in enumerate(GENE_NAMES)}
    phys_diffs = {
        "d_r_cont_cells": float(gc.r_span * (np.mean(g[mask_b, GENE_VISION]) - np.mean(g[mask_a, GENE_VISION]))),
        "d_e_max_energy": float(gc.e_max_span * (np.mean(g[mask_b, GENE_STORAGE]) - np.mean(g[mask_a, GENE_STORAGE]))),
        "d_harvest_rate": float(-gc.harvest_span * (np.mean(g[mask_b, GENE_MOBILITY]) - np.mean(g[mask_a, GENE_MOBILITY]))),
    }
    return {
        "preset": preset,
        "seed": seed,
        "extinct": False,
        "valid": True,
        "n_a": n_a,
        "n_b": n_b,
        "n_alive": state.n_alive,
        "overall_means": overall_means,
        "diffs": diffs,
        "phys_diffs": phys_diffs,
        "biome_means": biome_means,
        "demographics": demo,
    }


def run_e2_prime_gradient(
    out_dir: str | Path,
    seeds: list[int] | None = None,
    horizon: int = 2000,
    m0: float = 0.25,
    r_mult: float = 1.0,
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
) -> dict[str, Any]:
    """E2': Spatial selection on north_south_gradient vs uniform_control with demographics & physical units."""
    seeds = list(range(2000, 2030)) if seeds is None else list(seeds)
    n_workers = compute_safe_workers(cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, n_workers=n_workers)
    tasks = [
        (preset, s, horizon, m0, r_mult)
        for preset in ("north_south_gradient", "uniform_control")
        for s in seeds
    ]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_process_init) as ex:
        res = list(ex.map(_worker_e2_prime, tasks))
    elapsed = time.perf_counter() - t0

    grad = [r for r in res if r["preset"] == "north_south_gradient"]
    uni = [r for r in res if r["preset"] == "uniform_control"]
    valid_grad = [r for r in grad if r["valid"]]
    valid_uni = [r for r in uni if r["valid"]]

    per_biome_summary: dict[str, Any] = {}
    per_biome_seed_phenotypes: dict[str, dict[str, list[float]]] = {}
    for bname in ("river_oasis", "forest_fertile", "plains", "highlands", "arid"):
        sub = [r["biome_means"][bname] for r in grad if bname in r.get("biome_means", {})]
        if sub:
            per_biome_summary[bname] = {
                "n_seeds_present": len(sub),
                "median_count": round(float(np.median([x["count"] for x in sub])), 1),
                **{gname: round(float(np.median([x[gname] for x in sub])), 4) for gname in GENE_NAMES},
                "r_cont_cells": round(float(np.median([x["r_cont"] for x in sub])), 3),
                "e_max_energy": round(float(np.median([x["e_max"] for x in sub])), 2),
                "harvest_rate": round(float(np.median([x["harvest_rate"] for x in sub])), 3),
                "move_base": round(float(np.median([x["move_base"] for x in sub])), 3),
            }
            per_biome_seed_phenotypes[bname] = {
                "e_max": [round(x["e_max"], 3) for x in sub],
                "r_cont": [round(x["r_cont"], 3) for x in sub],
                "mobility": [round(x["mobility"], 4) for x in sub],
                "neutral_0": [round(x["neutral_0"], 4) for x in sub],
            }

    grad_demos = [r["demographics"] for r in grad if not r["extinct"]]
    demographics_summary = {
        "median_mean_generation": round(float(np.median([d["final_mean_generation"] for d in grad_demos])), 2) if grad_demos else None,
        "median_generation_time_ticks": round(float(np.median([d["mean_generation_time_ticks"] for d in grad_demos if d["mean_generation_time_ticks"]])), 2) if grad_demos else None,
        "median_age_at_death": round(float(np.median([d["mean_age_at_death"] for d in grad_demos if d["mean_age_at_death"]])), 2) if grad_demos else None,
        "median_starvation_death_share": round(float(np.median([d["starvation_death_share"] for d in grad_demos if d["starvation_death_share"] is not None])), 4) if grad_demos else None,
        "median_age_death_share": round(float(np.median([d["age_death_share"] for d in grad_demos if d["age_death_share"] is not None])), 4) if grad_demos else None,
    }

    neutral_checks = {
        "gradient_neutral_0": neutral_vs_half_test([r["overall_means"]["neutral_0"] for r in grad if not r["extinct"]]),
        "gradient_neutral_1": neutral_vs_half_test([r["overall_means"]["neutral_1"] for r in grad if not r["extinct"]]),
        "uniform_neutral_0": neutral_vs_half_test([r["overall_means"]["neutral_0"] for r in uni if not r["extinct"]]),
        "uniform_neutral_1": neutral_vs_half_test([r["overall_means"]["neutral_1"] for r in uni if not r["extinct"]]),
    }

    gene_tests: dict[str, Any] = {}
    raw_ps_adapt: list[float] = []
    adapt_names = ["vision", "storage", "mobility"]
    for name in GENE_NAMES:
        vg = np.array([r["diffs"][name] for r in valid_grad], dtype=np.float64)
        vu = np.array([r["diffs"][name] for r in valid_uni], dtype=np.float64)
        if len(vg) >= 3 and len(vu) >= 3:
            p = float(sp_stats.mannwhitneyu(vg, vu, alternative="two-sided").pvalue)
        else:
            p = float("nan")
        if name in adapt_names:
            raw_ps_adapt.append(p)
        gene_tests[name] = {
            "alternative": "two-sided",
            "median_gradient": round(float(np.median(vg)), 4) if len(vg) else None,
            "ci95_gradient": [round(x, 4) for x in bootstrap_ci(vg, n_boot=5000, seed=11)] if len(vg) else None,
            "median_uniform": round(float(np.median(vu)), 4) if len(vu) else None,
            "ci95_uniform": [round(x, 4) for x in bootstrap_ci(vu, n_boot=5000, seed=12)] if len(vu) else None,
            "p_raw": p,
        }

    for name, p_adj in zip(adapt_names, holm_bonferroni([p if not np.isnan(p) else 1.0 for p in raw_ps_adapt])):
        gene_tests[name]["p_holm_adaptive_3"] = p_adj

    phys_diffs_summary = {}
    for pk in ("d_r_cont_cells", "d_e_max_energy", "d_harvest_rate"):
        vg = np.array([r["phys_diffs"][pk] for r in valid_grad], dtype=np.float64)
        phys_diffs_summary[pk] = {
            "median_B_minus_A": round(float(np.median(vg)), 4) if len(vg) else None,
            "ci95": [round(x, 4) for x in bootstrap_ci(vg, n_boot=5000, seed=14)] if len(vg) else None,
        }

    report = {
        "schema_version": SCHEMA_VERSION,
        "model_id": MODEL_ID,
        "git_commit": get_git_commit(),
        "experiment": "E2_prime",
        "seed_split": "verification_2",
        "seeds": seeds,
        "horizon": horizon,
        "n_workers": n_workers,
        "elapsed_sec": round(elapsed, 2),
        "effective_base_config": SimConfig(horizon=horizon, r_multiplier=r_mult).to_dict(),
        "valid_counts": {"north_south_gradient": len(valid_grad), "uniform_control": len(valid_uni)},
        "excluded_by_min_group": {
            "north_south_gradient": [r["seed"] for r in grad if not r["valid"]],
            "uniform_control": [r["seed"] for r in uni if not r["valid"]],
        },
        "demographics_gradient": demographics_summary,
        "neutral_vs_05": neutral_checks,
        "per_biome_medians_gradient": per_biome_summary,
        "per_biome_seed_phenotypes": per_biome_seed_phenotypes,
        "physical_diffs_B_minus_A": phys_diffs_summary,
        "gene_tests": gene_tests,
    }
    save_json(report, Path(out_dir) / "series_manifest.json")
    return report


def _region_gene_means(state: WorldState, mask: np.ndarray) -> dict[str, float]:
    if not np.any(mask):
        return {n: float("nan") for n in GENE_NAMES}
    g = state.genome[mask]
    return {name: float(np.mean(g[:, k])) for k, name in enumerate(GENE_NAMES)}


def _worker_e3_prime(args: tuple[int, float, float]) -> dict[str, Any]:
    seed, m0, r_mult = args
    base_cfg = SimConfig(sim_seed=seed, horizon=1050, r_multiplier=r_mult)
    base_cfg.genetics.m0 = m0

    base_state = create_initial_state(base_cfg)
    base_hist = run(base_state, 400)

    def _run_branch(snap_path: Path, events: list[EventSpec]) -> dict[str, Any]:
        st = load_snapshot(snap_path)
        st.config.events = events
        pop_total: list[int] = []
        pop_left: list[int] = []
        branch_hist: list[Any] = []
        ev_eng = EventEngine(st.config.events, st.width, st.height)
        for _ in range(150):
            s = step(st, event_engine=ev_eng)
            branch_hist.append(s)
            pop_total.append(s.n_alive)
            pop_left.append(int(np.sum(st.alive & (st.x < 28))))

        am550 = st.alive
        left550 = am550 & (st.x < 28)
        migrants_l_to_r_550 = int(np.sum(am550 & (st.birth_x < 28) & (st.x >= 36)))
        migrants_r_to_l_550 = int(np.sum(am550 & (st.birth_x >= 36) & (st.x < 28)))
        g_all_550 = _region_gene_means(st, am550)
        g_left_550 = _region_gene_means(st, left550)

        for _ in range(500):
            s = step(st, event_engine=ev_eng)
            branch_hist.append(s)
            pop_total.append(s.n_alive)
            pop_left.append(int(np.sum(st.alive & (st.x < 28))))

        am1050 = st.alive
        born1050 = am1050 & (st.birth_tick > 550)
        left_born1050 = born1050 & (st.x < 28)
        g_born_1050 = _region_gene_means(st, born1050)
        g_left_born_1050 = _region_gene_means(st, left_born1050)
        return {
            "extinct": st.n_alive == 0,
            "pop_total": np.array(pop_total, dtype=np.int32),
            "pop_left": np.array(pop_left, dtype=np.int32),
            "min_pop_during_shock": int(min(pop_total[:150])),
            "min_left_during_shock": int(min(pop_left[:150])),
            "migrants_l_to_r_550": migrants_l_to_r_550,
            "migrants_r_to_l_550": migrants_r_to_l_550,
            "g_all_550": g_all_550,
            "g_left_550": g_left_550,
            "g_born_1050": g_born_1050,
            "g_left_born_1050": g_left_born_1050,
            "demographics": _summarize_demographics(base_hist + branch_hist, 1050),
        }

    with tempfile.TemporaryDirectory() as td:
        snap = Path(td) / f"seed_{seed}_t400"
        save_snapshot(base_state, snap)

        ctrl = _run_branch(snap, [])
        local_drought = _run_branch(
            snap,
            [
                EventSpec(
                    id="local_drought_left",
                    type="drought",
                    start_tick=401,
                    duration=150,
                    region={"kind": "circle", "cx": 18, "cy": 32, "radius": 10},
                    params={"m_r": 0.3, "m_K": 0.6},
                )
            ],
        )
        severe_global = _run_branch(
            snap,
            [
                EventSpec(
                    id="severe_global_drought",
                    type="drought",
                    start_tick=401,
                    duration=150,
                    region={"kind": "all"},
                    params={"m_r": 0.15, "m_K": 0.4},
                )
            ],
        )

    rec_local_left = compute_recovery_time(
        ctrl["pop_left"], local_drought["pop_left"], shock_end_idx=150, threshold=0.9, window=20, horizon=500
    )
    rec_global = compute_recovery_time(
        ctrl["pop_total"], severe_global["pop_total"], shock_end_idx=150, threshold=0.9, window=20, horizon=500
    )

    out: dict[str, Any] = {
        "seed": seed,
        "extinct_ctrl": ctrl["extinct"],
        "extinct_local": local_drought["extinct"],
        "extinct_global": severe_global["extinct"],
        "ctrl_min_pop": ctrl["min_pop_during_shock"],
        "global_min_pop": severe_global["min_pop_during_shock"],
        "ctrl_min_left": ctrl["min_left_during_shock"],
        "local_min_left": local_drought["min_left_during_shock"],
        "migrants_l_to_r_ctrl": ctrl["migrants_l_to_r_550"],
        "migrants_l_to_r_local": local_drought["migrants_l_to_r_550"],
        "rec_local_left": rec_local_left,
        "rec_global": rec_global,
        "ctrl_pop_left": ctrl["pop_left"],
        "local_pop_left": local_drought["pop_left"],
        "ctrl_pop_total": ctrl["pop_total"],
        "global_pop_total": severe_global["pop_total"],
        "ctrl_demographics": ctrl["demographics"],
    }
    for gname in GENE_NAMES:
        out[f"local_left_550_d_{gname}"] = local_drought["g_left_550"][gname] - ctrl["g_left_550"][gname]
        out[f"local_left_1050_d_{gname}"] = local_drought["g_left_born_1050"][gname] - ctrl["g_left_born_1050"][gname]
        out[f"global_550_d_{gname}"] = severe_global["g_all_550"][gname] - ctrl["g_all_550"][gname]
        out[f"global_1050_d_{gname}"] = severe_global["g_born_1050"][gname] - ctrl["g_born_1050"][gname]
    return out


def _summarize_paired_wilcoxon(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    raw_ps: list[float] = []
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        valid = vals[~np.isnan(vals)]
        if len(valid) >= 3 and np.any(valid != 0.0):
            p = float(sp_stats.wilcoxon(valid, alternative="two-sided").pvalue)
        else:
            p = 1.0
        raw_ps.append(p)
        res[k] = {
            "n_valid": int(len(valid)),
            "median": round(float(np.median(valid)), 5) if len(valid) else None,
            "ci95": [round(x, 5) for x in bootstrap_ci(valid, n_boot=5000, seed=13)] if len(valid) else None,
            "p_raw": p,
        }
    for k, p_adj in zip(keys, holm_bonferroni(raw_ps)):
        res[k]["p_holm"] = p_adj
    return res


def _trajectory_quantiles(mat: np.ndarray, stride: int = 5) -> dict[str, list[float]]:
    sub = mat[:, ::stride]
    return {
        "ticks": [int(401 + i * stride) for i in range(sub.shape[1])],
        "median": [round(float(x), 1) for x in np.median(sub, axis=0)],
        "q25": [round(float(x), 1) for x in np.quantile(sub, 0.25, axis=0)],
        "q75": [round(float(x), 1) for x in np.quantile(sub, 0.75, axis=0)],
    }


def run_e3_prime_drought_deep(
    out_dir: str | Path,
    seeds: list[int] | None = None,
    m0: float = 0.25,
    r_mult: float = 1.0,
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
) -> dict[str, Any]:
    """E3': Local oasis drought & severe global drought with neutral controls, demographics & trajectories."""
    seeds = list(range(2000, 2030)) if seeds is None else list(seeds)
    n_workers = compute_safe_workers(cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, n_workers=n_workers)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_process_init) as ex:
        rows = list(ex.map(_worker_e3_prime, [(s, m0, r_mult) for s in seeds]))
    elapsed = time.perf_counter() - t0

    local_adapt_keys = [f"local_left_550_d_{g}" for g in ("vision", "storage", "mobility")] + [
        f"local_left_1050_d_{g}" for g in ("vision", "storage", "mobility")
    ]
    local_neutral_keys = [f"local_left_550_d_{g}" for g in ("neutral_0", "neutral_1")] + [
        f"local_left_1050_d_{g}" for g in ("neutral_0", "neutral_1")
    ]
    global_adapt_keys = [f"global_550_d_{g}" for g in ("vision", "storage", "mobility")] + [
        f"global_1050_d_{g}" for g in ("vision", "storage", "mobility")
    ]
    global_neutral_keys = [f"global_550_d_{g}" for g in ("neutral_0", "neutral_1")] + [
        f"global_1050_d_{g}" for g in ("neutral_0", "neutral_1")
    ]

    rec_ll = [r["rec_local_left"] for r in rows if r["rec_local_left"]["status"] != "control_extinct"]
    rec_gl = [r["rec_global"] for r in rows if r["rec_global"]["status"] != "control_extinct"]

    mig_diff = np.array([r["migrants_l_to_r_local"] - r["migrants_l_to_r_ctrl"] for r in rows], dtype=np.float64)
    p_mig = (
        float(sp_stats.wilcoxon(mig_diff, alternative="two-sided").pvalue)
        if np.any(mig_diff != 0.0)
        else 1.0
    )

    ctrl_demos = [r["ctrl_demographics"] for r in rows]
    demographics_ctrl = {
        "median_mean_generation": round(float(np.median([d["final_mean_generation"] for d in ctrl_demos])), 2),
        "median_generation_time_ticks": round(float(np.median([d["mean_generation_time_ticks"] for d in ctrl_demos if d["mean_generation_time_ticks"]])), 2),
        "median_age_at_death": round(float(np.median([d["mean_age_at_death"] for d in ctrl_demos if d["mean_age_at_death"]])), 2),
        "median_starvation_death_share": round(float(np.median([d["starvation_death_share"] for d in ctrl_demos if d["starvation_death_share"] is not None])), 4),
        "median_age_death_share": round(float(np.median([d["age_death_share"] for d in ctrl_demos if d["age_death_share"] is not None])), 4),
    }

    trajectories = {
        "ctrl_left": _trajectory_quantiles(np.vstack([r["ctrl_pop_left"] for r in rows]), stride=5),
        "local_drought_left": _trajectory_quantiles(np.vstack([r["local_pop_left"] for r in rows]), stride=5),
        "ctrl_total": _trajectory_quantiles(np.vstack([r["ctrl_pop_total"] for r in rows]), stride=5),
        "global_drought_total": _trajectory_quantiles(np.vstack([r["global_pop_total"] for r in rows]), stride=5),
    }

    seed_deltas = {
        k: [round(float(r[k]), 5) for r in rows if not np.isnan(r[k])]
        for k in (
            "local_left_550_d_storage",
            "local_left_550_d_mobility",
            "local_left_550_d_neutral_0",
            "global_550_d_vision",
            "global_550_d_storage",
            "global_550_d_mobility",
            "global_550_d_neutral_0",
            "global_550_d_neutral_1",
        )
    }

    report = {
        "schema_version": SCHEMA_VERSION,
        "model_id": MODEL_ID,
        "git_commit": get_git_commit(),
        "experiment": "E3_prime",
        "seed_split": "verification_2",
        "seeds": seeds,
        "n_workers": n_workers,
        "elapsed_sec": round(elapsed, 2),
        "effective_base_config": SimConfig(horizon=1050, r_multiplier=r_mult).to_dict(),
        "demographics_control": demographics_ctrl,
        "trajectories": trajectories,
        "seed_deltas": seed_deltas,
        "local_drought_left_oasis": {
            "median_ctrl_min_left_pop": round(float(np.median([r["ctrl_min_left"] for r in rows])), 1),
            "median_shock_min_left_pop": round(float(np.median([r["local_min_left"] for r in rows])), 1),
            "mcnemar_extinction": mcnemar_exact(
                [r["extinct_ctrl"] for r in rows], [r["extinct_local"] for r in rows]
            ),
            "local_left_recovery": {
                "fraction_recovered": float(np.mean([r["recovered"] for r in rec_ll])) if rec_ll else None,
                "kaplan_meier_median_ticks": kaplan_meier_median(
                    [r["time"] for r in rec_ll], [r["recovered"] for r in rec_ll]
                ),
            },
            "corridor_migration_l_to_r_at_550": {
                "median_ctrl": round(float(np.median([r["migrants_l_to_r_ctrl"] for r in rows])), 2),
                "median_local_drought": round(float(np.median([r["migrants_l_to_r_local"] for r in rows])), 2),
                "median_diff": round(float(np.median(mig_diff)), 2),
                "p_wilcoxon_two_sided": p_mig,
            },
            "local_gene_wilcoxon_two_sided_holm": _summarize_paired_wilcoxon(rows, local_adapt_keys),
            "local_neutral_controls": _summarize_paired_wilcoxon(rows, local_neutral_keys),
        },
        "severe_global_drought_mr015_mk040": {
            "median_ctrl_min_pop": round(float(np.median([r["ctrl_min_pop"] for r in rows])), 1),
            "median_shock_min_pop": round(float(np.median([r["global_min_pop"] for r in rows])), 1),
            "extinction_rate_global": round(float(np.mean([r["extinct_global"] for r in rows])), 4),
            "mcnemar_extinction": mcnemar_exact(
                [r["extinct_ctrl"] for r in rows], [r["extinct_global"] for r in rows]
            ),
            "global_recovery": {
                "fraction_recovered": float(np.mean([r["recovered"] for r in rec_gl])) if rec_gl else None,
                "kaplan_meier_median_ticks": kaplan_meier_median(
                    [r["time"] for r in rec_gl], [r["recovered"] for r in rec_gl]
                ),
            },
            "global_gene_wilcoxon_two_sided_holm": _summarize_paired_wilcoxon(rows, global_adapt_keys),
            "global_neutral_controls": _summarize_paired_wilcoxon(rows, global_neutral_keys),
        },
    }
    save_json(report, Path(out_dir) / "series_manifest.json")
    return report


# ---------------------------------------------------------------------------
# Benchmarks (ENG-06: active biology, aligned windows, 95% CI, us/agent, RSS)
# ---------------------------------------------------------------------------


def _bench_subprocess_worker(args: tuple[str, int, int, str, int, bool, int, int]) -> dict[str, Any]:
    label, w, h, preset, n0, metab, ticks, n_seeds = args
    rss_before_jit_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    warm = create_initial_state(SimConfig(sim_seed=0, population=PopulationConfig(initial_count=50)))
    run(warm, 3)
    rss_after_jit_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    seeds = [42 + i for i in range(max(1, n_seeds))]
    per_seed_ms: list[float] = []
    per_seed_us_agent: list[float] = []
    per_seed_tps: list[float] = []
    per_seed_mean_pop: list[float] = []
    snap_kb = 0.0
    end_pop_seed0 = 0

    for idx, s in enumerate(seeds):
        cap = max(20_000, n0 * 2 + 1024)
        cfg = SimConfig(
            sim_seed=s,
            map=MapConfig(width=w, height=h, preset=preset),
            population=PopulationConfig(
                initial_count=n0,
                pool_capacity=cap,
                pool_auto_grow=True,
                max_pool_capacity=max(200_000, cap * 2),
            ),
        )
        cfg.lifecycle.metabolism_enabled = metab
        state = create_initial_state(cfg)

        t0 = time.perf_counter()
        hist = run(state, ticks, collect_gene_stats=True)
        dt = time.perf_counter() - t0
        mean_pop = float(np.mean([h_row.n_alive for h_row in hist])) if hist else float(n0)
        ms_tick = (dt * 1000.0) / max(1, ticks)
        tps = ticks / dt if dt > 0 else float("inf")
        us_agent = (ms_tick * 1000.0) / max(mean_pop, 1.0)

        per_seed_ms.append(ms_tick)
        per_seed_us_agent.append(us_agent)
        per_seed_tps.append(tps)
        per_seed_mean_pop.append(mean_pop)

        if idx == 0:
            end_pop_seed0 = state.n_alive
            with tempfile.TemporaryDirectory() as td:
                snap_prefix = Path(td) / label
                npz_path, json_path, _ = save_snapshot(state, snap_prefix)
                snap_kb = (npz_path.stat().st_size + json_path.stat().st_size) / 1024.0

    us_arr = np.asarray(per_seed_us_agent, dtype=np.float64)
    mean_us = float(np.mean(us_arr))
    if us_arr.size >= 2:
        se_us = float(np.std(us_arr, ddof=1) / np.sqrt(us_arr.size))
        t_crit = float(sp_stats.t.ppf(0.975, df=us_arr.size - 1))
        ci95_us = [round(mean_us - t_crit * se_us, 4), round(mean_us + t_crit * se_us, 4)]
    else:
        ci95_us = [round(mean_us, 4), round(mean_us, 4)]

    rss_after_run_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {
        "case": label,
        "metabolism_enabled": metab,
        "ticks": ticks,
        "n_seeds": len(seeds),
        "start_pop": n0,
        "mean_pop": round(float(np.mean(per_seed_mean_pop)), 1),
        "end_pop_seed0": end_pop_seed0,
        "ms_per_tick_mean": round(float(np.mean(per_seed_ms)), 4),
        "ticks_per_sec_mean": round(float(np.mean(per_seed_tps)), 2),
        "us_per_agent_mean": round(mean_us, 4),
        "us_per_agent_ci95": ci95_us,
        "snapshot_kb": round(snap_kb, 1),
        "rss_before_jit_mb": round(rss_before_jit_mb, 1),
        "rss_after_jit_mb": round(rss_after_jit_mb, 1),
        "rss_after_run_mb": round(rss_after_run_mb, 1),
        "jit_delta_mb": round(rss_after_jit_mb - rss_before_jit_mb, 1),
        "sim_delta_mb": round(rss_after_run_mb - rss_after_jit_mb, 1),
    }


def run_benchmarks(ticks: int = 60, n_seeds: int = 5) -> list[dict[str, Any]]:
    """Measure honest active-biology TPS, us/agent (with 95% CI), isolated RSS, and snapshot size (ENG-06)."""
    cases = [
        ("100_agents_64x64_two_oases_active", 64, 64, "two_oases", 100, True, ticks, n_seeds),
        ("1000_agents_128x128_two_oases_active", 128, 128, "two_oases", 1000, True, ticks, n_seeds),
        ("10000_agents_256x256_two_oases_active", 256, 256, "two_oases", 10_000, True, min(ticks, 40), n_seeds),
    ]
    ctx = mp.get_context("spawn")
    results: list[dict[str, Any]] = []
    for case in cases:
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as ex:
            results.append(ex.submit(_bench_subprocess_worker, case).result())
    return results


# ---------------------------------------------------------------------------
# Block B: One-factor ablation (B1) + high-storage counterfactual + behavior sweep (B2)
# ---------------------------------------------------------------------------


def _build_ablation_config(variant: str, seed: int, horizon: int = 1050) -> SimConfig:
    """Build single-factor ablation configs around v0.1a.2 (fresh seeds 5000..5029)."""
    cfg = SimConfig(sim_seed=seed, horizon=horizon)
    if variant == "0_v01a2_base":
        pass
    elif variant == "1_mild_season":
        cfg.season.amplitude = 0.30
        cfg.season.period = 50
    elif variant == "2_high_cs":
        cfg.genetics.c_s = 0.003
    elif variant == "3_high_repro_cost":
        cfg.lifecycle.e_repro_threshold = 10.0
        cfg.lifecycle.e_overhead = 5.0
    elif variant == "4_wide_emax":
        cfg.genetics.e_max_min = 20.0
        cfg.genetics.e_max_span = 60.0
    elif variant == "5_v01a_like_combo":
        cfg.season.amplitude = 0.30
        cfg.season.period = 50
        cfg.genetics.c_s = 0.003
        cfg.genetics.e_max_min = 20.0
        cfg.genetics.e_max_span = 60.0
        cfg.lifecycle.e_repro_threshold = 16.0
        cfg.lifecycle.e_overhead = 5.0
    else:
        raise ValueError(f"Unknown ablation variant: {variant!r}")
    cfg.validate()
    return cfg


def _worker_b1_ablation(args: tuple[str, int, bool]) -> dict[str, Any]:
    variant, seed, force_high_storage_cf = args
    cfg = _build_ablation_config(variant, seed, horizon=1050)
    state = create_initial_state(cfg)
    run(state, 400)

    # Pre-shock physical phenotype summary at tick 400
    gc = cfg.genetics
    if state.n_alive > 0:
        am = state.alive
        e_max_400 = float(gc.e_max_min + gc.e_max_span * np.mean(state.genome[am, GENE_STORAGE]))
        r_cont_400 = float(gc.r_min + gc.r_span * np.mean(state.genome[am, GENE_VISION]))
        mob_400 = float(np.mean(state.genome[am, GENE_MOBILITY]))
    else:
        e_max_400 = r_cont_400 = mob_400 = float("nan")

    # Apply counterfactual high storage right before the global drought if requested
    if force_high_storage_cf and state.n_alive > 0:
        am = state.alive
        state.genome[am, GENE_STORAGE] = 0.80
        new_emax = gc.e_max_min + gc.e_max_span * 0.80
        delta_e = float(np.sum(0.80 * new_emax - state.energy[am]))
        state.energy[am] = 0.80 * new_emax
        state.energy_ledger.cum_external_inflow += delta_e
        e_max_400 = float(new_emax)

    # Global severe drought (m_r=0.15, m_K=0.40) on ticks 401..550, then 500 ticks recovery
    state.config.events = [
        EventSpec(
            id="global_drought_cf",
            type="drought",
            start_tick=401,
            duration=150,
            region={"kind": "all"},
            params={"m_r": 0.15, "m_K": 0.40},
        )
    ]
    h_shock = run(state, 150)
    min_pop_shock = min((h.n_alive for h in h_shock), default=0)
    h_post = run(state, 500)
    final_pop = state.n_alive
    return {
        "label": f"{variant}_forced_high_storage" if force_high_storage_cf else variant,
        "seed": seed,
        "e_max_400": e_max_400,
        "r_cont_400": r_cont_400,
        "mob_400": mob_400,
        "min_pop_shock": min_pop_shock,
        "final_pop": final_pop,
        "extinct": final_pop == 0,
    }


def run_b1_ablation(
    out_dir: str | Path,
    seeds: list[int] | None = None,
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
) -> dict[str, Any]:
    """B1: Single-factor ablation (v0.1a.2 vs 1 factor at a time) + high-storage counterfactual."""
    seeds = list(range(5000, 5030)) if seeds is None else list(seeds)
    n_workers = compute_safe_workers(cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, n_workers=n_workers)
    variants = [
        ("0_v01a2_base", False),
        ("1_mild_season", False),
        ("2_high_cs", False),
        ("3_high_repro_cost", False),
        ("4_wide_emax", False),
        ("5_v01a_like_combo", False),
        ("5_v01a_like_combo", True),   # Counterfactual: same v0.1a-like world with high storage before shock
        ("0_v01a2_base", True),        # Counterfactual: v0.1a.2 with high storage before shock
    ]
    tasks = [(v, s, cf) for (v, cf) in variants for s in seeds]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_process_init) as ex:
        rows = list(ex.map(_worker_b1_ablation, tasks))
    elapsed = time.perf_counter() - t0

    summary: list[dict[str, Any]] = []
    for v, cf in variants:
        lbl = f"{v}_forced_high_storage" if cf else v
        sub = [r for r in rows if r["label"] == lbl]
        em = np.array([r["e_max_400"] for r in sub], dtype=np.float64)
        rc = np.array([r["r_cont_400"] for r in sub], dtype=np.float64)
        mb = np.array([r["mob_400"] for r in sub], dtype=np.float64)
        summary.append(
            {
                "label": lbl,
                "n_seeds": len(sub),
                "median_e_max_tick400": round(float(np.nanmedian(em)), 2),
                "median_r_cont_tick400": round(float(np.nanmedian(rc)), 3),
                "median_mob_tick400": round(float(np.nanmedian(mb)), 4),
                "median_min_pop_shock": round(float(np.median([r["min_pop_shock"] for r in sub])), 1),
                "median_final_pop": round(float(np.median([r["final_pop"] for r in sub])), 1),
                "extinction_rate": round(float(np.mean([r["extinct"] for r in sub])), 4),
            }
        )

    # Exact McNemar comparing 5_v01a_like_combo natural vs forced high storage
    nat5 = [r for r in rows if r["label"] == "5_v01a_like_combo"]
    cf5 = [r for r in rows if r["label"] == "5_v01a_like_combo_forced_high_storage"]
    nat5.sort(key=lambda r: r["seed"])
    cf5.sort(key=lambda r: r["seed"])
    mcn_cf = mcnemar_exact([r["extinct"] for r in nat5], [r["extinct"] for r in cf5])

    report = {
        "schema_version": SCHEMA_VERSION,
        "model_id": MODEL_ID,
        "git_commit": get_git_commit(),
        "experiment": "B1_ablation",
        "seed_split": "block_b_5000",
        "seeds": seeds,
        "n_workers": n_workers,
        "elapsed_sec": round(elapsed, 2),
        "effective_base_config": SimConfig(horizon=1050).to_dict(),
        "summary": summary,
        "counterfactual_mcnemar_v01a_like": mcn_cf,
    }
    save_json(report, Path(out_dir) / "series_manifest.json")
    return report


def _worker_b2_behavior(args: tuple[str, float, int, int]) -> dict[str, Any]:
    param_name, val, seed, horizon = args
    cfg = SimConfig(
        sim_seed=seed,
        horizon=horizon,
        map=MapConfig(width=64, height=64, preset="north_south_gradient"),
    )
    if param_name == "h_plan":
        cfg.decision.h_plan = int(val)
    elif param_name == "k_patch":
        cfg.decision.k_patch = float(val)
    elif param_name == "p_straight":
        cfg.decision.p_straight = float(val)
    elif param_name == "u_explore_max":
        cfg.decision.u_explore_max = float(val)
    elif param_name != "baseline":
        raise ValueError(f"Unknown sweep param: {param_name!r}")
    cfg.validate()

    state = create_initial_state(cfg)
    hist = run(state, horizon, stop_on_extinction=True)
    tot_f = sum(h.act_forage for h in hist)
    tot_m = sum(h.act_move for h in hist)
    tot_r = sum(h.act_reproduce for h in hist)
    tot_rest = sum(h.act_rest for h in hist)
    tot_a = max(1, tot_f + tot_m + tot_r + tot_rest)
    gc = cfg.genetics

    if state.n_alive == 0:
        return {
            "param": param_name,
            "val": val,
            "seed": seed,
            "extinct": True,
            "final_pop": 0,
            "max_action_share": max(tot_f, tot_m, tot_r, tot_rest) / tot_a,
            "rest_share": tot_rest / tot_a,
            "move_share": tot_m / tot_a,
            "forage_share": tot_f / tot_a,
            "e_max_all": float("nan"),
            "r_cont_all": float("nan"),
            "mob_all": float("nan"),
            "d_e_max_ba": float("nan"),
            "d_mob_ba": float("nan"),
        }

    am = state.alive
    g = state.genome[am]
    b = state.birth_biome[am]
    ma = b == BIOME_RIVER_OASIS
    mb = (b == BIOME_PLAINS) | (b == BIOME_HIGHLANDS)
    if np.sum(ma) >= 10 and np.sum(mb) >= 10:
        d_emax = float(gc.e_max_span * (np.mean(g[mb, GENE_STORAGE]) - np.mean(g[ma, GENE_STORAGE])))
        d_mob = float(np.mean(g[mb, GENE_MOBILITY]) - np.mean(g[ma, GENE_MOBILITY]))
    else:
        d_emax = float("nan")
        d_mob = float("nan")

    return {
        "param": param_name,
        "val": val,
        "seed": seed,
        "extinct": False,
        "final_pop": state.n_alive,
        "max_action_share": max(tot_f, tot_m, tot_r, tot_rest) / tot_a,
        "rest_share": tot_rest / tot_a,
        "move_share": tot_m / tot_a,
        "forage_share": tot_f / tot_a,
        "e_max_all": float(gc.e_max_min + gc.e_max_span * np.mean(g[:, GENE_STORAGE])),
        "r_cont_all": float(gc.r_min + gc.r_span * np.mean(g[:, GENE_VISION])),
        "mob_all": float(np.mean(g[:, GENE_MOBILITY])),
        "d_e_max_ba": d_emax,
        "d_mob_ba": d_mob,
    }


def run_b2_behavior_sweep(
    out_dir: str | Path,
    seeds: list[int] | None = None,
    horizon: int = 2000,
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
) -> dict[str, Any]:
    """B2: Sensitivity sweep over Utility AI parameters (H_plan, k_patch, p_straight, u_explore_max)."""
    seeds = list(range(5000, 5030)) if seeds is None else list(seeds)
    n_workers = compute_safe_workers(cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, n_workers=n_workers)
    sweep_points: list[tuple[str, float]] = [
        ("h_plan", 8),
        ("h_plan", 20),
        ("h_plan", 32),
        ("k_patch", 0.0),
        ("k_patch", 0.15),
        ("k_patch", 0.30),
        ("p_straight", 0.33),
        ("p_straight", 0.70),
        ("p_straight", 0.90),
        ("u_explore_max", 0.04),
        ("u_explore_max", 0.12),
        ("u_explore_max", 0.25),
    ]
    tasks = [(p, v, s, horizon) for (p, v) in sweep_points for s in seeds]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_process_init) as ex:
        rows = list(ex.map(_worker_b2_behavior, tasks))
    elapsed = time.perf_counter() - t0

    summary: list[dict[str, Any]] = []
    for p, v in sweep_points:
        sub = [r for r in rows if r["param"] == p and r["val"] == v]
        surv = [r for r in sub if not r["extinct"]]
        d_em = np.array([r["d_e_max_ba"] for r in surv], dtype=np.float64)
        d_em = d_em[~np.isnan(d_em)]
        d_mb = np.array([r["d_mob_ba"] for r in surv], dtype=np.float64)
        d_mb = d_mb[~np.isnan(d_mb)]
        summary.append(
            {
                "param": p,
                "val": v,
                "extinction_rate": round(float(np.mean([r["extinct"] for r in sub])), 4),
                "median_final_pop": round(float(np.median([r["final_pop"] for r in sub])), 1),
                "median_forage_share": round(float(np.median([r["forage_share"] for r in sub])), 4),
                "median_move_share": round(float(np.median([r["move_share"] for r in sub])), 4),
                "median_rest_share": round(float(np.median([r["rest_share"] for r in sub])), 4),
                "median_max_action_share": round(float(np.median([r["max_action_share"] for r in sub])), 4),
                "median_e_max": round(float(np.nanmedian([r["e_max_all"] for r in surv])), 2) if surv else None,
                "median_r_cont": round(float(np.nanmedian([r["r_cont_all"] for r in surv])), 3) if surv else None,
                "median_mob": round(float(np.nanmedian([r["mob_all"] for r in surv])), 4) if surv else None,
                "median_d_e_max_ba": round(float(np.median(d_em)), 3) if len(d_em) else None,
                "median_d_mob_ba": round(float(np.median(d_mb)), 4) if len(d_mb) else None,
            }
        )

    report = {
        "schema_version": SCHEMA_VERSION,
        "model_id": MODEL_ID,
        "git_commit": get_git_commit(),
        "experiment": "B2_behavior_sweep",
        "seed_split": "block_b_5000",
        "seeds": seeds,
        "horizon": horizon,
        "n_workers": n_workers,
        "elapsed_sec": round(elapsed, 2),
        "effective_base_config": SimConfig(horizon=horizon).to_dict(),
        "summary": summary,
    }
    save_json(report, Path(out_dir) / "series_manifest.json")
    return report
