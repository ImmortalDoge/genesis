"""E9: Spatial r vs K selection on repro_strategy & storage x repro_strategy co-adaptation vs uniform_control."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sp_stats

from genesis.config import MapConfig, SimConfig
from genesis.core.engine import run
from genesis.core.genetics import (
    GENE_NAMES,
    GENE_NEUTRAL_0,
    GENE_NEUTRAL_1,
    GENE_REPRO_STRATEGY,
    GENE_STORAGE,
)
from genesis.core.state import create_initial_state
from genesis.experiments.runner import SeriesRunner
from genesis.experiments.stats import (
    _standardized_diff,
    holm_bonferroni,
    neutral_vs_half_test,
)
from genesis.worldgen.biomes import BIOME_HIGHLANDS, BIOME_PLAINS, BIOME_RIVER_OASIS
from genesis.worldgen.presets import get_virtual_gradient_biomes


def _worker_e9(args: tuple[str, int, int]) -> dict[str, Any]:
    preset, seed, horizon = args
    cfg = SimConfig(
        sim_seed=seed,
        horizon=horizon,
        map=MapConfig(width=64, height=64, mode="preset", preset=preset),
    )
    state = create_initial_state(cfg)
    run(state, horizon, stop_on_extinction=True)

    if state.n_alive == 0:
        return {"preset": preset, "seed": seed, "valid": False, "final_pop": 0}

    am = state.alive
    g = state.genome[am]
    if preset == "uniform_control":
        virt = get_virtual_gradient_biomes(state.width, state.height)
        b = virt[state.birth_y[am], state.birth_x[am]]
    else:
        b = state.birth_biome[am]

    mask_a = b == BIOME_RIVER_OASIS
    mask_b = (b == BIOME_PLAINS) | (b == BIOME_HIGHLANDS)
    valid = int(np.sum(mask_a)) >= 5 and int(np.sum(mask_b)) >= 5

    row: dict[str, Any] = {
        "preset": preset,
        "seed": seed,
        "valid": valid,
        "final_pop": int(state.n_alive),
        "mean_repro_strategy": round(float(np.mean(g[:, GENE_REPRO_STRATEGY])), 5),
        "mean_storage": round(float(np.mean(g[:, GENE_STORAGE])), 5),
        "mean_neutral_0": round(float(np.mean(g[:, GENE_NEUTRAL_0])), 5),
        "mean_neutral_1": round(float(np.mean(g[:, GENE_NEUTRAL_1])), 5),
    }
    if valid:
        d_repro = _standardized_diff(g[mask_a, GENE_REPRO_STRATEGY], g[mask_b, GENE_REPRO_STRATEGY])
        d_stor = _standardized_diff(g[mask_a, GENE_STORAGE], g[mask_b, GENE_STORAGE])
        row["diff_repro_strategy"] = round(float(d_repro), 5)
        row["diff_storage"] = round(float(d_stor), 5)
        row["coadapt_product"] = round(float(d_repro * d_stor), 5)
        row["diff_neutral_0"] = round(float(_standardized_diff(g[mask_a, GENE_NEUTRAL_0], g[mask_b, GENE_NEUTRAL_0])), 5)
        row["diff_neutral_1"] = round(float(_standardized_diff(g[mask_a, GENE_NEUTRAL_1], g[mask_b, GENE_NEUTRAL_1])), 5)
    else:
        for k in ("diff_repro_strategy", "diff_storage", "coadapt_product", "diff_neutral_0", "diff_neutral_1"):
            row[k] = None
    return row


def run_e9_repro_strategy(
    out_dir: str | Path,
    *,
    seeds: list[int] | None = None,
    horizon: int = 2000,
    presets: tuple[str, ...] = ("north_south_gradient", "two_oases", "uniform_control"),
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """Run E9 spatial r vs K selection on repro_strategy vs uniform_control null (§6.2)."""
    seeds = list(range(9000, 9030)) if seeds is None else list(seeds)
    runner = SeriesRunner(
        out_dir=out_dir,
        cpu_frac=cpu_frac,
        max_ram_gb=max_ram_gb,
        n_workers=n_workers,
        table_format=table_format,
    )
    tasks = [(p, s, horizon) for p in presets for s in seeds]
    rows, elapsed = runner.map(_worker_e9, tasks)
    artifacts = runner.save_raw_table(rows, stem="runs")

    by_p = {p: [r for r in rows if r["preset"] == p] for p in presets}
    null_rows = [r for r in by_p.get("uniform_control", []) if r["valid"]]

    tests: dict[str, Any] = {}
    p_keys: list[str] = []
    p_vals: list[float] = []
    for p in presets:
        if p == "uniform_control":
            continue
        valid_rows = [r for r in by_p[p] if r["valid"]]
        for metric in ("diff_repro_strategy", "coadapt_product", "diff_neutral_0", "diff_neutral_1"):
            a = np.array([r[metric] for r in valid_rows], dtype=np.float64)
            b = np.array([r[metric] for r in null_rows], dtype=np.float64)
            pval = float(sp_stats.mannwhitneyu(a, b, alternative="two-sided").pvalue) if (a.size >= 2 and b.size >= 2) else 1.0
            key = f"{p}__{metric}"
            tests[key] = {
                "n_treat": int(a.size),
                "n_null": int(b.size),
                "median_treat": round(float(np.median(a)), 4) if a.size else None,
                "median_null": round(float(np.median(b)), 4) if b.size else None,
                "p_raw": pval,
            }
            p_keys.append(key)
            p_vals.append(pval)

    if p_vals:
        for k, padj in zip(p_keys, holm_bonferroni(p_vals)):
            tests[k]["p_holm"] = padj

    neutral_check = {
        p: {
            "neutral_0": neutral_vs_half_test(
                np.array([r["mean_neutral_0"] for r in by_p[p] if r.get("mean_neutral_0") is not None])
            ),
            "neutral_1": neutral_vs_half_test(
                np.array([r["mean_neutral_1"] for r in by_p[p] if r.get("mean_neutral_1") is not None])
            ),
        }
        for p in presets
    }

    report = {
        "experiment": "E9_repro_strategy_r_vs_K",
        "seeds": seeds,
        "horizon": horizon,
        "presets": list(presets),
        "elapsed_sec": round(elapsed, 2),
        "artifacts": artifacts,
        "tests": tests,
        "neutral_controls": neutral_check,
        "gene_names": list(GENE_NAMES),
    }
    runner.save_manifest(report)
    return report
