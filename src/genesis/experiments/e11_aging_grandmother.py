"""E11: Grandmother hypothesis & 3-phase aging compensator ablation (pheromones ON and OFF slices)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from genesis.config import (
    AgingConfig,
    KinAltruismConfig,
    MapConfig,
    PheromoneConfig,
    SimConfig,
)
from genesis.core.engine import step
from genesis.core.genetics import GENE_NEUTRAL_0, GENE_NEUTRAL_1, GENE_SOCIALITY
from genesis.core.state import build_kernel_params, create_initial_state
from genesis.events import EventEngine
from genesis.experiments.runner import SeriesRunner
from genesis.experiments.stats import (
    holm_bonferroni,
    neutral_vs_half_test,
    paired_wilcoxon_summary,
)


def _worker_e11(args: tuple[bool, bool, int, int]) -> dict[str, Any]:
    phero_on, comp_on, seed, horizon = args
    cfg = SimConfig(
        sim_seed=seed,
        horizon=horizon,
        map=MapConfig(width=64, height=64, mode="preset", preset="two_oases"),
        aging=AgingConfig(mode="three_phase", compensator_enabled=comp_on),
        kin_altruism=KinAltruismConfig(enabled=True),
        pheromones=PheromoneConfig(enabled=phero_on),
    )
    st = create_initial_state(cfg)
    ev = EventEngine(cfg.events, st.width, st.height)
    p = build_kernel_params(cfg)
    mat_age = int(cfg.lifecycle.maturity_age)
    cohort_cutoff_tick = horizon - mat_age

    total_births = 0
    total_shares = 0
    cohort_born: set[int] = set()
    cohort_matured: set[int] = set()
    for _ in range(horizon):
        ts = step(st, event_engine=ev, params=p)
        total_births += ts.births
        total_shares += ts.share_events
        if ts.n_alive == 0:
            break
        cur_t = int(st.tick)
        slots = st.alive_by_id[: st.n_alive]
        if cur_t <= cohort_cutoff_tick and ts.births > 0:
            idx = st.n_alive - 1
            while idx >= 0:
                s_i = int(slots[idx])
                if int(st.birth_tick[s_i]) != cur_t:
                    break
                cohort_born.add(int(st.agent_id[s_i]))
                idx -= 1
        if cohort_born:
            ages = st.age[slots]
            matured_mask = ages == mat_age
            if np.any(matured_mask):
                for aid_m in st.agent_id[slots[matured_mask]]:
                    aid_i = int(aid_m)
                    if aid_i in cohort_born:
                        cohort_matured.add(aid_i)

    juv_surv = (
        float(len(cohort_matured)) / float(len(cohort_born))
        if cohort_born
        else float("nan")
    )

    if st.n_alive > 0:
        am = st.alive
        g = st.genome[am]
        mean_soc = float(np.mean(g[:, GENE_SOCIALITY]))
        mean_n0 = float(np.mean(g[:, GENE_NEUTRAL_0]))
        mean_n1 = float(np.mean(g[:, GENE_NEUTRAL_1]))
        juv_frac = float(np.mean(st.age[am] < mat_age))
    else:
        mean_soc = mean_n0 = mean_n1 = juv_frac = float("nan")

    return {
        "pheromones_on": phero_on,
        "compensator_on": comp_on,
        "seed": seed,
        "final_pop": int(st.n_alive),
        "total_births": total_births,
        "total_shares": total_shares,
        "juvenile_cohort_n": len(cohort_born),
        "juvenile_survival_rate": None if np.isnan(juv_surv) else round(juv_surv, 5),
        "juvenile_frac_final": None if np.isnan(juv_frac) else round(juv_frac, 4),
        "mean_sociality": None if np.isnan(mean_soc) else round(mean_soc, 5),
        "mean_neutral_0": None if np.isnan(mean_n0) else round(mean_n0, 5),
        "mean_neutral_1": None if np.isnan(mean_n1) else round(mean_n1, 5),
    }


def run_e11_aging_grandmother(
    out_dir: str | Path,
    *,
    seeds: list[int] | None = None,
    horizon: int = 1500,
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """Run E11 grandmother-effect compensator ablation across pheromones ON and OFF slices (§6.2)."""
    seeds = list(range(11000, 11030)) if seeds is None else list(seeds)
    runner = SeriesRunner(
        out_dir=out_dir,
        cpu_frac=cpu_frac,
        max_ram_gb=max_ram_gb,
        n_workers=n_workers,
        table_format=table_format,
    )
    tasks = [
        (ph, comp, s, horizon)
        for ph in (True, False)
        for comp in (False, True)
        for s in seeds
    ]
    rows, elapsed = runner.map(_worker_e11, tasks)
    artifacts = runner.save_raw_table(rows, stem="runs")

    slices: dict[str, Any] = {}
    p_keys: list[tuple[str, str]] = []
    p_vals: list[float] = []

    for ph in (True, False):
        sl_name = "pheromones_on" if ph else "pheromones_off"
        off_r = sorted([r for r in rows if r["pheromones_on"] == ph and not r["compensator_on"]], key=lambda x: x["seed"])
        on_r = sorted([r for r in rows if r["pheromones_on"] == ph and r["compensator_on"]], key=lambda x: x["seed"])

        def _paired(metric: str) -> dict[str, Any]:
            diffs = [
                float(rn[metric]) - float(ro[metric])
                for ro, rn in zip(off_r, on_r)
                if ro[metric] is not None and rn[metric] is not None
            ]
            return paired_wilcoxon_summary(diffs)

        w_juv = _paired("juvenile_survival_rate")
        w_soc = _paired("mean_sociality")
        w_sh = _paired("total_shares")
        w_pop = _paired("final_pop")
        slices[sl_name] = {
            "juvenile_survival_rate": w_juv,
            "mean_sociality": w_soc,
            "total_shares": w_sh,
            "final_pop": w_pop,
            "neutral_0_comp_on": neutral_vs_half_test(
                np.array([r["mean_neutral_0"] for r in on_r if r["mean_neutral_0"] is not None])
            ),
            "neutral_1_comp_on": neutral_vs_half_test(
                np.array([r["mean_neutral_1"] for r in on_r if r["mean_neutral_1"] is not None])
            ),
        }
        for mname, w in (
            ("juvenile_survival_rate", w_juv),
            ("mean_sociality", w_soc),
            ("total_shares", w_sh),
            ("final_pop", w_pop),
        ):
            p_keys.append((sl_name, mname))
            p_vals.append(float(w["p_raw"]) if w.get("p_raw") is not None else 1.0)

    if p_vals:
        for (sl_name, mname), padj in zip(p_keys, holm_bonferroni(p_vals)):
            slices[sl_name][mname]["p_holm"] = padj

    report = {
        "experiment": "E11_aging_grandmother",
        "seeds": seeds,
        "horizon": horizon,
        "elapsed_sec": round(elapsed, 2),
        "artifacts": artifacts,
        "slices": slices,
    }
    runner.save_manifest(report)
    return report
