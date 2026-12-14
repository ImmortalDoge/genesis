"""E8: Island inbreeding, Allee effect, and genetic purging (off vs pedigree_ibd vs recessive_load + asexual + avoid_close_kin)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sp_stats

from genesis.config import (
    GeneticsConfig,
    MapConfig,
    PopulationConfig,
    ProceduralMapConfig,
    ReproductionConfig,
    SimConfig,
)
from genesis.core.engine import run
from genesis.core.recessive_load import count_hom_het
from genesis.core.state import create_initial_state
from genesis.experiments.runner import SeriesRunner
from genesis.experiments.stats import bootstrap_ci, holm_bonferroni, mcnemar_exact


def _build_e8_config(arm: str, seed: int, map_seed: int, horizon: int) -> SimConfig:
    gen = GeneticsConfig()
    rep = ReproductionConfig()
    if arm == "off":
        gen.inbreeding_effect_mode = "off"
        rep.mode = "sexual"
        rep.mate_choice = "random"
    elif arm == "pedigree_ibd":
        gen.inbreeding_effect_mode = "pedigree_ibd"
        rep.mode = "sexual"
        rep.mate_choice = "random"
    elif arm == "recessive_load":
        gen.inbreeding_effect_mode = "recessive_load"
        rep.mode = "sexual"
        rep.mate_choice = "random"
    elif arm == "asexual":
        gen.inbreeding_effect_mode = "recessive_load"
        rep.mode = "asexual"
    elif arm == "avoid_close_kin":
        gen.inbreeding_effect_mode = "recessive_load"
        rep.mode = "sexual"
        rep.mate_choice = "avoid_close_kin"
    else:
        raise ValueError(f"Unknown E8 arm: {arm!r}")

    return SimConfig(
        sim_seed=seed,
        horizon=horizon,
        map=MapConfig(
            width=96,
            height=96,
            mode="procedural",
            map_seed=map_seed,
            procedural=ProceduralMapConfig(
                world_archetype="isolated_island",
                min_island_cells=80,
                spawn_on_islands=True,
            ),
        ),
        genetics=gen,
        reproduction=rep,
        population=PopulationConfig(initial_count=300, pool_capacity=20_000),
    )


def _worker_e8(args: tuple[str, int, int, int]) -> dict[str, Any]:
    arm, seed, map_seed, horizon = args
    cfg = _build_e8_config(arm, seed, map_seed, horizon)
    state = create_initial_state(cfg)
    hist = run(state, horizon, stop_on_extinction=True)

    am = state.alive
    if state.n_alive > 0:
        cids = state.component_id[state.y[am], state.x[am]]
        slots = np.flatnonzero(am)
        m_main = cids == 1
        m_isl = cids > 1

        def _zone_stats(zmask: np.ndarray) -> tuple[int, float, float, float]:
            n_z = int(np.sum(zmask))
            if n_z == 0:
                return 0, float("nan"), float("nan"), float("nan")
            z_slots = slots[zmask]
            f_m = float(np.mean(state.inbreeding_f[z_slots]))
            homs = []
            hets = []
            for s in z_slots:
                nh, nht = count_hom_het(state.chrom_a[int(s)], state.chrom_b[int(s)])
                homs.append(nh)
                hets.append(nht)
            return n_z, f_m, float(np.mean(homs)), float(np.mean(hets))

        n_main, f_main, hom_main, het_main = _zone_stats(m_main)
        n_isl, f_isl, hom_isl, het_isl = _zone_stats(m_isl)
    else:
        n_main = n_isl = 0
        f_main = f_isl = hom_main = hom_isl = het_main = het_isl = float("nan")

    delta_het = (
        float(het_isl - het_main)
        if (n_isl > 0 and n_main > 0 and not np.isnan(het_isl) and not np.isnan(het_main))
        else float("nan")
    )
    delta_f = (
        float(f_isl - f_main)
        if (n_isl > 0 and n_main > 0 and not np.isnan(f_isl) and not np.isnan(f_main))
        else float("nan")
    )
    return {
        "arm": arm,
        "seed": seed,
        "final_pop": int(state.n_alive),
        "mainland_pop": n_main,
        "island_pop": n_isl,
        "island_extinct": n_isl == 0,
        "mainland_mean_f": None if np.isnan(f_main) else round(f_main, 6),
        "island_mean_f": None if np.isnan(f_isl) else round(f_isl, 6),
        "delta_f_isl_main": None if np.isnan(delta_f) else round(delta_f, 6),
        "mainland_mean_n_hom": None if np.isnan(hom_main) else round(hom_main, 4),
        "island_mean_n_hom": None if np.isnan(hom_isl) else round(hom_isl, 4),
        "mainland_mean_n_het": None if np.isnan(het_main) else round(het_main, 4),
        "island_mean_n_het": None if np.isnan(het_isl) else round(het_isl, 4),
        "delta_n_het_isl_main": None if np.isnan(delta_het) else round(delta_het, 4),
        "total_deaths_load": int(sum(h.deaths_load for h in hist)),
        "final_generation": round(float(hist[-1].mean_generation), 2) if hist else 0.0,
    }


def run_e8_inbreeding(
    out_dir: str | Path,
    *,
    seeds: list[int] | None = None,
    map_seed: int = 101,
    horizon: int = 2500,
    arms: tuple[str, ...] = ("off", "pedigree_ibd", "recessive_load", "asexual", "avoid_close_kin"),
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """Run E8 island inbreeding, Allee effect, and genetic purging experiment (§6.2)."""
    seeds = list(range(8000, 8030)) if seeds is None else list(seeds)
    runner = SeriesRunner(
        out_dir=out_dir,
        cpu_frac=cpu_frac,
        max_ram_gb=max_ram_gb,
        n_workers=n_workers,
        table_format=table_format,
    )
    tasks = [(arm, s, map_seed, horizon) for arm in arms for s in seeds]
    rows, elapsed = runner.map(_worker_e8, tasks)
    artifacts = runner.save_raw_table(rows, stem="runs")

    by_arm: dict[str, list[dict[str, Any]]] = {
        arm: sorted([r for r in rows if r["arm"] == arm], key=lambda x: x["seed"]) for arm in arms
    }

    summary: dict[str, Any] = {}
    for arm, sub in by_arm.items():
        d_het = np.array([r["delta_n_het_isl_main"] for r in sub if r["delta_n_het_isl_main"] is not None], dtype=np.float64)
        d_f = np.array([r["delta_f_isl_main"] for r in sub if r["delta_f_isl_main"] is not None], dtype=np.float64)
        isl_f = np.array([r["island_mean_f"] for r in sub if r["island_mean_f"] is not None], dtype=np.float64)
        summary[arm] = {
            "n_seeds": len(sub),
            "island_extinction_rate": round(float(np.mean([r["island_extinct"] for r in sub])), 4),
            "median_island_pop": round(float(np.median([r["island_pop"] for r in sub])), 1),
            "median_mainland_pop": round(float(np.median([r["mainland_pop"] for r in sub])), 1),
            "median_island_f": round(float(np.median(isl_f)), 5) if isl_f.size else None,
            "median_delta_f_isl_main": round(float(np.median(d_f)), 5) if d_f.size else None,
            "median_delta_n_het_isl_main": round(float(np.median(d_het)), 4) if d_het.size else None,
            "ci95_delta_n_het": [round(x, 4) for x in bootstrap_ci(d_het, n_boot=2000, seed=8)] if d_het.size >= 2 else None,
        }

    # Formal contrasts with Holm correction
    contrasts: dict[str, Any] = {}
    p_keys: list[str] = []
    p_vals: list[float] = []

    if "recessive_load" in by_arm and "pedigree_ibd" in by_arm:
        a = np.array([r["delta_n_het_isl_main"] for r in by_arm["recessive_load"] if r["delta_n_het_isl_main"] is not None])
        b = np.array([r["delta_n_het_isl_main"] for r in by_arm["pedigree_ibd"] if r["delta_n_het_isl_main"] is not None])
        p = float(sp_stats.mannwhitneyu(a, b, alternative="less").pvalue) if (a.size >= 2 and b.size >= 2) else 1.0
        contrasts["purging_recessive_vs_pedigree_ibd"] = {"p_raw": p, "n_a": int(a.size), "n_b": int(b.size)}
        p_keys.append("purging_recessive_vs_pedigree_ibd")
        p_vals.append(p)

    if "recessive_load" in by_arm and "avoid_close_kin" in by_arm:
        a = np.array([r["island_mean_f"] for r in by_arm["avoid_close_kin"] if r["island_mean_f"] is not None])
        b = np.array([r["island_mean_f"] for r in by_arm["recessive_load"] if r["island_mean_f"] is not None])
        p = float(sp_stats.mannwhitneyu(a, b, alternative="less").pvalue) if (a.size >= 2 and b.size >= 2) else 1.0
        contrasts["avoid_close_kin_lowers_island_f"] = {"p_raw": p, "n_a": int(a.size), "n_b": int(b.size)}
        p_keys.append("avoid_close_kin_lowers_island_f")
        p_vals.append(p)

    if "recessive_load" in by_arm and "off" in by_arm:
        mcn = mcnemar_exact(
            [r["island_extinct"] for r in by_arm["off"]],
            [r["island_extinct"] for r in by_arm["recessive_load"]],
        )
        contrasts["island_extinction_mcnemar_load_vs_off"] = mcn
        p_keys.append("island_extinction_mcnemar_load_vs_off")
        p_vals.append(float(mcn["p_value"]))

    if p_vals:
        adj = holm_bonferroni(p_vals)
        for k, p_adj in zip(p_keys, adj):
            contrasts[k]["p_holm"] = p_adj

    report = {
        "experiment": "E8_inbreeding_and_purging",
        "seeds": seeds,
        "map_seed": map_seed,
        "horizon": horizon,
        "arms": list(arms),
        "elapsed_sec": round(elapsed, 2),
        "artifacts": artifacts,
        "summary": summary,
        "contrasts": contrasts,
    }
    runner.save_manifest(report)
    return report
