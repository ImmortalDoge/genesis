"""ENG-06 active-biology performance benchmarks (100 / 1,000 / 10,000 agents, 95% CI, us/agent, RSS)."""

from __future__ import annotations

import multiprocessing as mp
import resource
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sp_stats

from genesis.config import MapConfig, PopulationConfig, SimConfig
from genesis.core.engine import run
from genesis.core.state import create_initial_state
from genesis.storage import save_snapshot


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


def _ext_bench_subprocess_worker(args: tuple[str, dict[str, Any], str, int, int, int]) -> dict[str, Any]:
    label, extensions_cfg, inb_mode, n0, ticks, n_seeds = args
    # Warm up JIT for this exact extension combination
    warm_cfg = SimConfig(
        sim_seed=0,
        population=PopulationConfig(initial_count=50),
        extensions=extensions_cfg,
    )
    warm_cfg.genetics.inbreeding_effect_mode = inb_mode
    warm = create_initial_state(warm_cfg)
    run(warm, 5)

    seeds = [100 + i for i in range(max(2, n_seeds))]
    per_seed_tps: list[float] = []
    per_seed_tps_10k: list[float] = []
    per_seed_us: list[float] = []
    per_seed_pop: list[float] = []

    for s in seeds:
        cap = max(25_000, n0 * 2 + 2048)
        cfg = SimConfig(
            sim_seed=s,
            map=MapConfig(width=256, height=256, mode="preset", preset="uniform_control"),
            population=PopulationConfig(
                initial_count=n0,
                pool_capacity=cap,
                pool_auto_grow=True,
                max_pool_capacity=max(120_000, cap * 2),
            ),
            extensions=extensions_cfg,
        )
        cfg.genetics.inbreeding_effect_mode = inb_mode
        state = create_initial_state(cfg)

        t0 = time.perf_counter()
        hist = run(state, ticks, collect_gene_stats=True)
        dt = time.perf_counter() - t0
        mean_pop = float(np.mean([h.n_alive for h in hist])) if hist else float(n0)
        tps = ticks / dt if dt > 0 else float("inf")
        us_agent = (dt * 1e6) / max(ticks * mean_pop, 1.0)
        tps_10k = 1e6 / (us_agent * 10_000.0) if us_agent > 0 else float("inf")
        per_seed_tps.append(tps)
        per_seed_tps_10k.append(tps_10k)
        per_seed_us.append(us_agent)
        per_seed_pop.append(mean_pop)

    tps_arr = np.asarray(per_seed_tps, dtype=np.float64)
    tps10k_arr = np.asarray(per_seed_tps_10k, dtype=np.float64)
    us_arr = np.asarray(per_seed_us, dtype=np.float64)
    t_crit = float(sp_stats.t.ppf(0.975, df=tps_arr.size - 1))
    tps_mean = float(np.mean(tps_arr))
    tps_se = float(np.std(tps_arr, ddof=1) / np.sqrt(tps_arr.size))
    tps10k_mean = float(np.mean(tps10k_arr))
    tps10k_se = float(np.std(tps10k_arr, ddof=1) / np.sqrt(tps10k_arr.size))
    us_mean = float(np.mean(us_arr))
    us_se = float(np.std(us_arr, ddof=1) / np.sqrt(us_arr.size))
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    tps_ci_lo = tps_mean - t_crit * tps_se
    tps_ci_hi = tps_mean + t_crit * tps_se
    tps10k_ci_lo = tps10k_mean - t_crit * tps10k_se
    tps10k_ci_hi = tps10k_mean + t_crit * tps10k_se
    return {
        "case": label,
        "start_pop": n0,
        "mean_pop": round(float(np.mean(per_seed_pop)), 1),
        "ticks": ticks,
        "n_seeds": len(seeds),
        "ticks_per_sec_mean": round(tps_mean, 2),
        "ticks_per_sec_ci95": [round(tps_ci_lo, 2), round(tps_ci_hi, 2)],
        "ticks_per_sec_10k_mean": round(tps10k_mean, 2),
        "ticks_per_sec_10k_ci95": [round(tps10k_ci_lo, 2), round(tps10k_ci_hi, 2)],
        "us_per_agent_mean": round(us_mean, 4),
        "us_per_agent_ci95": [round(us_mean - t_crit * us_se, 4), round(us_mean + t_crit * us_se, 4)],
        "rss_mb": round(rss_mb, 1),
        "passes_c2_ext_gate_15tps": bool(tps10k_ci_lo >= 15.0),
    }


def run_ext_benchmarks(ticks: int = 40, n_seeds: int = 5, n_agents: int = 10_000) -> list[dict[str, Any]]:
    """ADR-0003 C2-ext throughput benchmarks normalized to 10k agents (clean, noop, virology V2/V3, genetics_ext, joint)."""
    init_inf = max(200, n_agents // 10)  # 10% initial active prevalence for realistic epidemic load
    cases: list[tuple[str, dict[str, Any], str, int, int, int]] = [
        ("clean_v02_fastpath", {}, "recessive_load", n_agents, ticks, n_seeds),
        ("ext_noop", {"noop": {"enabled": True}}, "recessive_load", n_agents, ticks, n_seeds),
        (
            "ext_virology_v2",
            {"virology": {"enabled": True, "init_infected": init_inf, "evolution_enabled": True}},
            "recessive_load",
            n_agents,
            ticks,
            n_seeds,
        ),
        (
            "ext_virology_v3",
            {
                "virology": {
                    "enabled": True,
                    "init_infected": init_inf,
                    "init_latency": 0.25,
                    "evolution_enabled": True,
                    "latency_enabled": True,
                    "erv_enabled": True,
                }
            },
            "recessive_load",
            n_agents,
            ticks,
            n_seeds,
        ),
        ("ext_genetics_dfe", {"genetics_ext": {"enabled": True}}, "off", n_agents, ticks, n_seeds),
        (
            "ext_joint_genetics_virology",
            {
                "genetics_ext": {"enabled": True},
                "virology": {"enabled": True, "init_infected": init_inf, "evolution_enabled": True},
            },
            "off",
            n_agents,
            ticks,
            n_seeds,
        ),
    ]
    ctx = mp.get_context("spawn")
    results: list[dict[str, Any]] = []
    for case in cases:
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as ex:
            results.append(ex.submit(_ext_bench_subprocess_worker, case).result())
    return results
