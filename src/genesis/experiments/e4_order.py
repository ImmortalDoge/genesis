"""E4 activation-order TOST equivalence experiment (`random` vs `id`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from genesis.config import SimConfig
from genesis.core.engine import run
from genesis.core.genetics import GENE_NAMES, GENE_STORAGE, GENE_VISION, NUM_GENES
from genesis.core.state import create_initial_state
from genesis.experiments.runner import SeriesRunner
from genesis.experiments.stats import _summarize_demographics, tost_equivalence


def _worker_e4(args: tuple[str, int, int, float, float]) -> dict[str, Any]:
    order_mode, seed, horizon, m0, r_mult = args
    cfg = SimConfig(sim_seed=seed, horizon=horizon, activation_order=order_mode, r_multiplier=r_mult)
    cfg.genetics.m0 = m0
    state = create_initial_state(cfg)
    hist = run(state, horizon, stop_on_extinction=True)
    am = state.alive
    g = state.genome[am] if state.n_alive else np.empty((0, NUM_GENES))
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
    table_format: str | None = None,
) -> dict[str, Any]:
    """Run E4 TOST equivalence test (random vs id activation order)."""
    seeds = list(range(1000, 1030)) if seeds is None else list(seeds)
    runner = SeriesRunner(
        out_dir=out_dir,
        cpu_frac=cpu_frac,
        max_ram_gb=max_ram_gb,
        n_workers=n_workers,
        table_format=table_format,
    )
    tasks = [(mode, s, horizon, m0, r_mult) for mode in ("random", "id") for s in seeds]
    rows, elapsed = runner.map(_worker_e4, tasks)

    flat_rows = [
        {
            "mode": r["mode"],
            "seed": r["seed"],
            "final_pop": r["final_pop"],
            **{k: (None if np.isnan(r[k]) else r[k]) for k in (*GENE_NAMES, "e_max", "r_cont")},
        }
        for r in rows
    ]
    raw_artifacts = runner.save_raw_table(flat_rows, stem="runs")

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
        "experiment": "E4",
        "seed_split": "verification",
        "seeds": seeds,
        "horizon": horizon,
        "elapsed_sec": round(elapsed, 2),
        "artifacts": raw_artifacts,
        "effective_base_config": SimConfig(horizon=horizon, r_multiplier=r_mult).to_dict(),
        "tost": tost_results,
        "seed_values": {
            "random": {
                k: [None if np.isnan(r[k]) else round(float(r[k]), 5) for r in rnd]
                for k in ("final_pop", *GENE_NAMES, "e_max", "r_cont")
            },
            "id": {
                k: [None if np.isnan(r[k]) else round(float(r[k]), 5) for r in ord_id]
                for k in ("final_pop", *GENE_NAMES, "e_max", "r_cont")
            },
        },
    }
    runner.save_manifest(report)
    return report
