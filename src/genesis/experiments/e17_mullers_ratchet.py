"""E17: Muller's Ratchet under 2-class 128-bit DFE (asexual clones vs sexual recombination)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from genesis.config import (
    GeneticsConfig,
    MapConfig,
    PopulationConfig,
    ReproductionConfig,
    SimConfig,
)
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


def _build_e17_config(arm: str, seed: int, horizon: int) -> SimConfig:
    if arm not in ("asexual", "sexual"):
        raise ValueError(f"Unknown E17 arm: {arm!r}")
    gen = GeneticsConfig()
    gen.inbreeding_effect_mode = "off"
    cfg = SimConfig(
        sim_seed=seed,
        horizon=horizon,
        map=MapConfig(width=64, height=64, mode="preset", preset="two_oases"),
        genetics=gen,
        reproduction=ReproductionConfig(mode=arm),
        population=PopulationConfig(initial_count=200, pool_capacity=20_000),
        extensions={"genetics_ext": {"enabled": True}},
    )
    cfg.validate()
    return cfg


def _worker_e17(args: tuple[str, int, int]) -> dict[str, Any]:
    arm, seed, horizon = args
    cfg = _build_e17_config(arm, seed, horizon)
    state = create_initial_state(cfg)
    hist = run(state, horizon, stop_on_extinction=True)

    # Track monotonicity violations of min_load_mild while n_alive > 0 (must be 0 in asexual!)
    ratchet_violations = 0
    prev_mm: int | None = None
    for h in hist:
        if h.n_alive > 0:
            mm = int(h.ext_metrics["ext_genetics_ext_min_load_mild"])
            if prev_mm is not None and mm < prev_mm:
                ratchet_violations += 1
            prev_mm = mm

    alive_hist = [h for h in hist if h.n_alive > 0]
    last_m = alive_hist[-1].ext_metrics if alive_hist else {}
    final_min_mild = int(last_m.get("ext_genetics_ext_min_load_mild", 0))
    final_min_lethal = int(last_m.get("ext_genetics_ext_min_load_lethal", 0))
    final_met_mult = float(last_m.get("ext_genetics_ext_mean_met_load_mult", float("nan")))

    tot_starv = sum(h.deaths_starvation for h in hist)
    tot_age = sum(h.deaths_age for h in hist)
    tot_load = sum(h.deaths_load for h in hist)
    tot_ext = sum(h.deaths_ext for h in hist)
    tot_deaths = tot_starv + tot_age + tot_load + tot_ext
    ext_share = float(tot_ext / tot_deaths) if tot_deaths > 0 else 0.0
    starv_share = float(tot_starv / tot_deaths) if tot_deaths > 0 else 0.0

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
        "final_min_load_mild": final_min_mild,
        "final_min_load_lethal": final_min_lethal,
        "final_mean_met_load_mult": final_met_mult,
        "ratchet_monotonicity_violations": int(ratchet_violations),
        "deaths_load_core": int(tot_load),
        "deaths_ext": int(tot_ext),
        "ext_death_share": ext_share,
        "starvation_death_share": starv_share,
        "mean_neutral_0": n0,
        "mean_neutral_1": n1,
    }


def run_e17_mullers_ratchet(
    out_dir: str | Path,
    *,
    seeds: list[int] | None = None,
    horizon: int = 2000,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """E17 (genetics_ext G2): Muller's Ratchet irreversible mild-load clicks in asexual vs sexual."""
    seeds = seeds if seeds is not None else list(range(17_000, 17_030))
    arms = ("asexual", "sexual")
    tasks = [(arm, s, horizon) for arm in arms for s in seeds]
    runner = SeriesRunner(out_dir, cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, table_format=table_format)
    rows, _ = runner.map(_worker_e17, tasks)

    by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[int(r["seed"])] = r

    summary: dict[str, Any] = {}
    for arm in arms:
        rlist = [by_arm[arm][s] for s in seeds]
        summary[arm] = {
            "n_seeds": len(rlist),
            "extinction_rate": round(float(np.mean([r["extinct"] for r in rlist])), 4),
            "total_ratchet_violations": int(sum(r["ratchet_monotonicity_violations"] for r in rlist)),
            "final_min_load_mild": bootstrap_ci_json([r["final_min_load_mild"] for r in rlist], seed=17),
            "final_mean_met_load_mult": bootstrap_ci_json([r["final_mean_met_load_mult"] for r in rlist], seed=17),
            "ext_death_share": bootstrap_ci_json([r["ext_death_share"] for r in rlist], seed=17),
            "starvation_death_share": bootstrap_ci_json([r["starvation_death_share"] for r in rlist], seed=17),
            "neutral_0_check": neutral_vs_half_test(np.asarray([r["mean_neutral_0"] for r in rlist], dtype=np.float64)),
            "neutral_1_check": neutral_vs_half_test(np.asarray([r["mean_neutral_1"] for r in rlist], dtype=np.float64)),
        }

    asex = [by_arm["asexual"][s] for s in seeds]
    sex = [by_arm["sexual"][s] for s in seeds]
    test_keys = (
        "asexual_vs_sexual_min_load_mild",
        "asexual_vs_sexual_met_load_mult",
        "asexual_vs_sexual_ext_death_share",
    )
    tests: dict[str, Any] = {
        "asexual_vs_sexual_min_load_mild": paired_wilcoxon_summary(
            paired_diffs([r["final_min_load_mild"] for r in asex], [r["final_min_load_mild"] for r in sex])
        ),
        "asexual_vs_sexual_met_load_mult": paired_wilcoxon_summary(
            paired_diffs([r["final_mean_met_load_mult"] for r in asex], [r["final_mean_met_load_mult"] for r in sex])
        ),
        "asexual_vs_sexual_ext_death_share": paired_wilcoxon_summary(
            paired_diffs([r["ext_death_share"] for r in asex], [r["ext_death_share"] for r in sex])
        ),
    }
    tests["holm_bonferroni_alpha001"] = holm_summary(tests, test_keys, alpha=0.01)

    artifacts = runner.save_raw_table(rows)
    report = {
        "experiment": "E17_mullers_ratchet_dfe",
        "horizon": horizon,
        "artifacts": artifacts,
        "arms": summary,
        "tests": tests,
    }
    runner.save_manifest(report)
    return report
