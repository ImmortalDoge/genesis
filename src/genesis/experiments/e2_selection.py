"""E2 & E2' spatial niche selection experiments vs uniform_control null model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sp_stats

from genesis.config import MapConfig, SimConfig
from genesis.core.engine import run
from genesis.core.genetics import GENE_MOBILITY, GENE_NAMES, GENE_STORAGE, GENE_VISION
from genesis.core.state import create_initial_state
from genesis.experiments.runner import SeriesRunner
from genesis.experiments.stats import (
    _standardized_diff,
    _summarize_demographics,
    bootstrap_ci,
    holm_bonferroni,
    neutral_vs_half_test,
    within_run_permutation_p,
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
    table_format: str | None = None,
) -> dict[str, Any]:
    """Run E2 spatial selection vs uniform_control on held-out seeds 1000..1029."""
    seeds = list(range(1000, 1030)) if seeds is None else list(seeds)
    runner = SeriesRunner(
        out_dir=out_dir,
        cpu_frac=cpu_frac,
        max_ram_gb=max_ram_gb,
        n_workers=n_workers,
        table_format=table_format,
    )
    tasks = [
        (preset, s, horizon, m0, r_mult)
        for preset in ("two_oases", "uniform_control")
        for s in seeds
    ]
    res, elapsed = runner.map(_worker_e2, tasks)

    flat_rows = [
        {
            "preset": r["preset"],
            "seed": r["seed"],
            "extinct": r["extinct"],
            "valid": r["valid"],
            "n_a": r.get("n_a", 0),
            "n_b": r.get("n_b", 0),
            **{f"diff_{k}": r["diffs"][k] if r["valid"] else None for k in GENE_NAMES[:3]},
        }
        for r in res
    ]
    raw_artifacts = runner.save_raw_table(flat_rows, stem="runs")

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
        "experiment": "E2",
        "seed_split": "verification",
        "seeds": seeds,
        "horizon": horizon,
        "elapsed_sec": round(elapsed, 2),
        "artifacts": raw_artifacts,
        "effective_base_config": SimConfig(horizon=horizon, r_multiplier=r_mult).to_dict(),
        "valid_counts": {"two_oases": len(valid_two), "uniform_control": len(valid_uni)},
        "excluded_by_min_group": {
            "two_oases": [r["seed"] for r in two if not r["valid"]],
            "uniform_control": [r["seed"] for r in uni if not r["valid"]],
        },
        "gene_tests": gene_tests,
    }
    runner.save_manifest(report)
    return report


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
    table_format: str | None = None,
) -> dict[str, Any]:
    """E2': Spatial selection on north_south_gradient vs uniform_control with demographics & physical units."""
    seeds = list(range(2000, 2030)) if seeds is None else list(seeds)
    runner = SeriesRunner(
        out_dir=out_dir,
        cpu_frac=cpu_frac,
        max_ram_gb=max_ram_gb,
        n_workers=n_workers,
        table_format=table_format,
    )
    tasks = [
        (preset, s, horizon, m0, r_mult)
        for preset in ("north_south_gradient", "uniform_control")
        for s in seeds
    ]
    res, elapsed = runner.map(_worker_e2_prime, tasks)

    flat_rows = [
        {
            "preset": r["preset"],
            "seed": r["seed"],
            "extinct": r["extinct"],
            "valid": r["valid"],
            "n_alive": r.get("n_alive", 0),
            "n_a": r.get("n_a", 0),
            "n_b": r.get("n_b", 0),
            **{f"diff_{k}": r["diffs"][k] if r["valid"] else None for k in GENE_NAMES},
            **{pk: r["phys_diffs"][pk] if r["valid"] else None for pk in ("d_r_cont_cells", "d_e_max_energy", "d_harvest_rate")},
        }
        for r in res
    ]
    raw_artifacts = runner.save_raw_table(flat_rows, stem="runs")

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
        "experiment": "E2_prime",
        "seed_split": "verification_2",
        "seeds": seeds,
        "horizon": horizon,
        "elapsed_sec": round(elapsed, 2),
        "artifacts": raw_artifacts,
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
    runner.save_manifest(report)
    return report
