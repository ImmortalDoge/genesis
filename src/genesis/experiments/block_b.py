"""Block B experiments: B1 one-factor ablation + high-storage counterfactual & B2 Utility AI sweep."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from genesis.config import EventSpec, MapConfig, SimConfig
from genesis.core.engine import run
from genesis.core.genetics import GENE_MOBILITY, GENE_STORAGE, GENE_VISION
from genesis.core.state import create_initial_state
from genesis.experiments.runner import SeriesRunner
from genesis.experiments.stats import mcnemar_exact
from genesis.worldgen.biomes import BIOME_HIGHLANDS, BIOME_PLAINS, BIOME_RIVER_OASIS


def _build_ablation_config(variant: str, seed: int, horizon: int = 1050) -> SimConfig:
    """Build single-factor ablation configs around v0.1a.2 (fresh seeds 5000..5029)."""
    cfg = SimConfig(sim_seed=seed, horizon=horizon)
    if variant == "0_v01a2_base":
        pass
    elif variant == "1_mild_season":
        cfg.season.amplitude = 0.30
        cfg.season.period = 50
    elif variant == "2_high_cs":
        cfg.genetics.c_s_load = 0.004
    elif variant == "3_high_repro_cost":
        cfg.reproduction.e_repro_min = 10.0
        cfg.reproduction.e_overhead = 5.0
    elif variant == "4_wide_emax":
        cfg.genetics.e_max_min = 20.0
        cfg.genetics.e_max_span = 60.0
    elif variant == "5_v01a_like_combo":
        cfg.season.amplitude = 0.30
        cfg.season.period = 50
        cfg.genetics.c_s_load = 0.004
        cfg.genetics.e_max_min = 20.0
        cfg.genetics.e_max_span = 60.0
        cfg.reproduction.e_repro_min = 16.0
        cfg.reproduction.e_overhead = 5.0
    else:
        raise ValueError(f"Unknown ablation variant: {variant!r}")
    cfg.validate()
    return cfg


def _worker_b1_ablation(args: tuple[str, int, bool]) -> dict[str, Any]:
    variant, seed, force_high_storage_cf = args
    cfg = _build_ablation_config(variant, seed, horizon=1050)
    state = create_initial_state(cfg)
    run(state, 400)

    gc = cfg.genetics
    if state.n_alive > 0:
        am = state.alive
        e_max_400 = float(gc.e_max_min + gc.e_max_span * np.mean(state.genome[am, GENE_STORAGE]))
        r_cont_400 = float(gc.r_min + gc.r_span * np.mean(state.genome[am, GENE_VISION]))
        mob_400 = float(np.mean(state.genome[am, GENE_MOBILITY]))
    else:
        e_max_400 = r_cont_400 = mob_400 = float("nan")

    if force_high_storage_cf and state.n_alive > 0:
        am = state.alive
        state.genome[am, GENE_STORAGE] = 0.80
        new_emax = gc.e_max_min + gc.e_max_span * 0.80
        delta_e = float(np.sum(0.80 * new_emax - state.energy[am]))
        state.energy[am] = 0.80 * new_emax
        state.energy_ledger.cum_external_inflow += delta_e
        e_max_400 = float(new_emax)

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
    run(state, 500)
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
    table_format: str | None = None,
) -> dict[str, Any]:
    """B1: Single-factor ablation (v0.1a.2 vs 1 factor at a time) + high-storage counterfactual."""
    seeds = list(range(5000, 5030)) if seeds is None else list(seeds)
    runner = SeriesRunner(
        out_dir=out_dir,
        cpu_frac=cpu_frac,
        max_ram_gb=max_ram_gb,
        n_workers=n_workers,
        table_format=table_format,
    )
    variants = [
        ("0_v01a2_base", False),
        ("1_mild_season", False),
        ("2_high_cs", False),
        ("3_high_repro_cost", False),
        ("4_wide_emax", False),
        ("5_v01a_like_combo", False),
        ("5_v01a_like_combo", True),
        ("0_v01a2_base", True),
    ]
    tasks = [(v, s, cf) for (v, cf) in variants for s in seeds]
    rows, elapsed = runner.map(_worker_b1_ablation, tasks)

    flat_rows = [
        {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
        for r in rows
    ]
    raw_artifacts = runner.save_raw_table(flat_rows, stem="runs")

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

    nat5 = [r for r in rows if r["label"] == "5_v01a_like_combo"]
    cf5 = [r for r in rows if r["label"] == "5_v01a_like_combo_forced_high_storage"]
    nat5.sort(key=lambda r: r["seed"])
    cf5.sort(key=lambda r: r["seed"])
    mcn_cf = mcnemar_exact([r["extinct"] for r in nat5], [r["extinct"] for r in cf5])

    report = {
        "experiment": "B1_ablation",
        "seed_split": "block_b_5000",
        "seeds": seeds,
        "elapsed_sec": round(elapsed, 2),
        "artifacts": raw_artifacts,
        "effective_base_config": SimConfig(horizon=1050).to_dict(),
        "summary": summary,
        "counterfactual_mcnemar_v01a_like": mcn_cf,
    }
    runner.save_manifest(report)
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
    tot_sh = sum(getattr(h, "act_share", 0) for h in hist)
    tot_rest = sum(h.act_rest for h in hist)
    tot_a = max(1, tot_f + tot_m + tot_r + tot_sh + tot_rest)
    gc = cfg.genetics

    if state.n_alive == 0:
        return {
            "param": param_name,
            "val": val,
            "seed": seed,
            "extinct": True,
            "final_pop": 0,
            "max_action_share": max(tot_f, tot_m, tot_r, tot_sh, tot_rest) / tot_a,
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
        "max_action_share": max(tot_f, tot_m, tot_r, tot_sh, tot_rest) / tot_a,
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
    table_format: str | None = None,
) -> dict[str, Any]:
    """B2: Sensitivity sweep over Utility AI parameters (H_plan, k_patch, p_straight, u_explore_max)."""
    seeds = list(range(5000, 5030)) if seeds is None else list(seeds)
    runner = SeriesRunner(
        out_dir=out_dir,
        cpu_frac=cpu_frac,
        max_ram_gb=max_ram_gb,
        n_workers=n_workers,
        table_format=table_format,
    )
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
    rows, elapsed = runner.map(_worker_b2_behavior, tasks)

    flat_rows = [
        {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
        for r in rows
    ]
    raw_artifacts = runner.save_raw_table(flat_rows, stem="runs")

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
        "experiment": "B2_behavior_sweep",
        "seed_split": "block_b_5000",
        "seeds": seeds,
        "horizon": horizon,
        "elapsed_sec": round(elapsed, 2),
        "artifacts": raw_artifacts,
        "effective_base_config": SimConfig(horizon=horizon).to_dict(),
        "summary": summary,
    }
    runner.save_manifest(report)
    return report
