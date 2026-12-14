"""E3 & E3' paired drought branching experiments (local oasis & severe global drought)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sp_stats

from genesis.config import EventSpec, SimConfig
from genesis.core.engine import run, step
from genesis.core.genetics import GENE_MOBILITY, GENE_NAMES, GENE_STORAGE
from genesis.core.state import WorldState, create_initial_state
from genesis.events import EventEngine
from genesis.experiments.runner import SeriesRunner
from genesis.experiments.stats import (
    _summarize_demographics,
    _summarize_paired_wilcoxon,
    _trajectory_quantiles,
    bootstrap_ci,
    compute_recovery_time,
    holm_bonferroni,
    kaplan_meier_median,
    mcnemar_exact,
)
from genesis.storage import load_snapshot, save_snapshot


def _region_gene_means(state: WorldState, mask: np.ndarray) -> dict[str, float]:
    if not np.any(mask):
        return {n: float("nan") for n in GENE_NAMES}
    g = state.genome[mask]
    return {name: float(np.mean(g[:, k])) for k, name in enumerate(GENE_NAMES)}


def _worker_e3(args: tuple[int, float, float]) -> dict[str, Any]:
    seed, m0, r_mult = args
    base_cfg = SimConfig(sim_seed=seed, horizon=1050, r_multiplier=r_mult)
    base_cfg.genetics.m0 = m0

    base_state = create_initial_state(base_cfg)
    run(base_state, 400)

    with tempfile.TemporaryDirectory() as td:
        snap = Path(td) / f"seed_{seed}_t400"
        save_snapshot(base_state, snap)

        ctrl = load_snapshot(snap)
        ctrl_h1 = run(ctrl, 150)
        ctrl_s550 = float(np.mean(ctrl.genome[ctrl.alive, GENE_STORAGE])) if ctrl.n_alive else float("nan")
        ctrl_m550 = float(np.mean(ctrl.genome[ctrl.alive, GENE_MOBILITY])) if ctrl.n_alive else float("nan")
        ctrl_h2 = run(ctrl, 500)
        ctrl_born = ctrl.alive & (ctrl.birth_tick > 550)
        ctrl_s1050 = float(np.mean(ctrl.genome[ctrl_born, GENE_STORAGE])) if np.any(ctrl_born) else float("nan")
        ctrl_m1050 = float(np.mean(ctrl.genome[ctrl_born, GENE_MOBILITY])) if np.any(ctrl_born) else float("nan")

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
    table_format: str | None = None,
) -> dict[str, Any]:
    """Run E3 paired drought branching on held-out seeds 1000..1029 (30 separate snapshots)."""
    seeds = list(range(1000, 1030)) if seeds is None else list(seeds)
    runner = SeriesRunner(
        out_dir=out_dir,
        cpu_frac=cpu_frac,
        max_ram_gb=max_ram_gb,
        n_workers=n_workers,
        table_format=table_format,
    )
    rows, elapsed = runner.map(_worker_e3, [(s, m0, r_mult) for s in seeds])

    flat_rows = [
        {
            "seed": r["seed"],
            "extinct_ctrl": r["extinct_ctrl"],
            "extinct_shock": r["extinct_shock"],
            "d_storage_550": None if np.isnan(r["d_storage_550"]) else r["d_storage_550"],
            "d_mobility_550": None if np.isnan(r["d_mobility_550"]) else r["d_mobility_550"],
            "d_storage_1050_born": None if np.isnan(r["d_storage_1050_born"]) else r["d_storage_1050_born"],
            "d_mobility_1050_born": None if np.isnan(r["d_mobility_1050_born"]) else r["d_mobility_1050_born"],
            "recovery_status": r["recovery"]["status"],
            "recovery_time": r["recovery"]["time"],
        }
        for r in rows
    ]
    raw_artifacts = runner.save_raw_table(flat_rows, stem="runs")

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
        "experiment": "E3",
        "seed_split": "verification",
        "seeds": seeds,
        "elapsed_sec": round(elapsed, 2),
        "artifacts": raw_artifacts,
        "effective_base_config": SimConfig(horizon=1050, r_multiplier=r_mult).to_dict(),
        "wilcoxon_holm": wilcoxon_res,
        "mcnemar_extinction": mcn,
        "recovery_summary": {
            "n_control_extinct": sum(1 for r in rows if r["recovery"]["status"] == "control_extinct"),
            "fraction_recovered": float(np.mean([r["recovered"] for r in rec_valid])) if rec_valid else None,
            "kaplan_meier_median_ticks": km_med,
        },
    }
    runner.save_manifest(report)
    return report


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


def run_e3_prime_drought_deep(
    out_dir: str | Path,
    seeds: list[int] | None = None,
    m0: float = 0.25,
    r_mult: float = 1.0,
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """E3': Local oasis drought & severe global drought with neutral controls, demographics & trajectories."""
    seeds = list(range(2000, 2030)) if seeds is None else list(seeds)
    runner = SeriesRunner(
        out_dir=out_dir,
        cpu_frac=cpu_frac,
        max_ram_gb=max_ram_gb,
        n_workers=n_workers,
        table_format=table_format,
    )
    rows, elapsed = runner.map(_worker_e3_prime, [(s, m0, r_mult) for s in seeds])

    flat_rows = [
        {
            "seed": r["seed"],
            "extinct_ctrl": r["extinct_ctrl"],
            "extinct_local": r["extinct_local"],
            "extinct_global": r["extinct_global"],
            "ctrl_min_pop": r["ctrl_min_pop"],
            "global_min_pop": r["global_min_pop"],
            "ctrl_min_left": r["ctrl_min_left"],
            "local_min_left": r["local_min_left"],
            "migrants_l_to_r_ctrl": r["migrants_l_to_r_ctrl"],
            "migrants_l_to_r_local": r["migrants_l_to_r_local"],
            **{
                k: (None if np.isnan(r[k]) else r[k])
                for g in GENE_NAMES
                for k in (
                    f"local_left_550_d_{g}",
                    f"local_left_1050_d_{g}",
                    f"global_550_d_{g}",
                    f"global_1050_d_{g}",
                )
            },
        }
        for r in rows
    ]
    raw_artifacts = runner.save_raw_table(flat_rows, stem="runs")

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
        "experiment": "E3_prime",
        "seed_split": "verification_2",
        "seeds": seeds,
        "elapsed_sec": round(elapsed, 2),
        "artifacts": raw_artifacts,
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
    runner.save_manifest(report)
    return report
