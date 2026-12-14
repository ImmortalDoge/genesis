"""Reproducible v0.1b experiment runners: paired climate_shift A/B & isolated_island divergence."""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from genesis.config import (
    EventSpec,
    MapConfig,
    PopulationConfig,
    ProceduralMapConfig,
    SimConfig,
)
from genesis.core.engine import run
from genesis.core.genetics import GENE_NAMES
from genesis.core.state import WorldState, create_initial_state
from genesis.experiments.runner import SeriesRunner
from genesis.experiments.stats import (
    compute_recovery_time,
    holm_bonferroni,
    kaplan_meier_median,
    mcnemar_exact,
    paired_wilcoxon_summary,
)
from genesis.storage import load_snapshot, save_snapshot
from genesis.worldgen.biomes import BIOME_FOREST_FERTILE, BIOME_RIVER_OASIS


def _extract_group_metrics(state: WorldState, mask: np.ndarray) -> dict[str, Any]:
    g_cfg = state.config.genetics
    n = int(np.sum(mask))
    if n == 0:
        return {
            "n_alive": 0,
            "n_lineages": 0,
            "mean_y": float("nan"),
            "refuge_share": float("nan"),
            "mean_gen": float("nan"),
            "e_max": float("nan"),
            "r_cont": float("nan"),
            **{name: float("nan") for name in GENE_NAMES},
        }
    ys = state.y[mask].astype(np.float64)
    xs = state.x[mask].astype(np.int32)
    yi = state.y[mask].astype(np.int32)
    b = state.biome_id[yi, xs]
    refuge = float(np.mean((b == BIOME_RIVER_OASIS) | (b == BIOME_FOREST_FERTILE)))
    gm = np.mean(state.genome[mask], axis=0)
    genes = {name: float(gm[i]) for i, name in enumerate(GENE_NAMES)}
    return {
        "n_alive": n,
        "n_lineages": int(np.unique(state.lineage_id[mask]).size),
        "mean_y": float(np.mean(ys)),
        "refuge_share": refuge,
        "mean_gen": float(np.mean(state.generation[mask])),
        "e_max": float(g_cfg.e_max_min + g_cfg.e_max_span * genes["storage"]),
        "r_cont": float(g_cfg.r_min + g_cfg.r_span * genes["vision"]),
        **genes,
    }


def _worker_climate_ab(
    args: tuple[int, int, float, float, int, int, int, int],
) -> dict[str, Any]:
    seed, map_seed, delta_t, delta_m, fork_tick, shock_dur, post_ticks, ramp_ticks = args
    horizon = fork_tick + shock_dur + post_ticks
    base_cfg = SimConfig(
        sim_seed=seed,
        horizon=horizon,
        map=MapConfig(
            width=64,
            height=64,
            mode="procedural",
            map_seed=map_seed,
            procedural=ProceduralMapConfig(world_archetype="natural", spawn_mode="multi_focus", spawn_foci=3),
        ),
        population=PopulationConfig(initial_count=200, pool_capacity=20_000),
    )
    st0 = create_initial_state(base_cfg)
    run(st0, fork_tick)

    with tempfile.TemporaryDirectory() as td:
        snap = Path(td) / f"seed_{seed}_t{fork_tick}"
        save_snapshot(st0, snap)

        ctrl = load_snapshot(snap)
        ctrl.config = copy.deepcopy(base_cfg)
        ctrl.config.events = []
        h_c1 = run(ctrl, shock_dur)
        mc_end = _extract_group_metrics(ctrl, ctrl.alive)
        h_c2 = run(ctrl, post_ticks)
        mc_final = _extract_group_metrics(ctrl, ctrl.alive)

        shock = load_snapshot(snap)
        shock.config = copy.deepcopy(base_cfg)
        shock.config.events = [
            EventSpec(
                id="climate_ab_shock",
                type="climate_shift",
                start_tick=fork_tick + 1,
                duration=shock_dur,
                region={"kind": "all"},
                params={
                    "delta_t": delta_t,
                    "delta_m": delta_m,
                    "ramp_ticks": ramp_ticks,
                    "recovery_ticks": min(50, post_ticks // 2),
                    "permanent": False,
                },
            )
        ]
        h_s1 = run(shock, shock_dur)
        ms_end = _extract_group_metrics(shock, shock.alive)
        h_s2 = run(shock, post_ticks)
        ms_final = _extract_group_metrics(shock, shock.alive)

    ctrl_pops = np.asarray([h.n_alive for h in (h_c1 + h_c2)], dtype=np.int32)
    shock_pops = np.asarray([h.n_alive for h in (h_s1 + h_s2)], dtype=np.int32)
    rec = compute_recovery_time(
        ctrl_pops, shock_pops, shock_end_idx=shock_dur, threshold=0.9, window=20, horizon=post_ticks
    )
    return {
        "seed": seed,
        "map_seed": map_seed,
        "delta_t": delta_t,
        "delta_m": delta_m,
        "extinct_ctrl": ctrl.n_alive == 0,
        "extinct_shock": shock.n_alive == 0,
        "ctrl_pop_shock_end": mc_end["n_alive"],
        "shock_pop_shock_end": ms_end["n_alive"],
        "delta_pop_shock_end": ms_end["n_alive"] - mc_end["n_alive"],
        "delta_mean_y_shock_end": ms_end["mean_y"] - mc_end["mean_y"],
        "delta_refuge_share_shock_end": ms_end["refuge_share"] - mc_end["refuge_share"],
        "delta_e_max_shock_end": ms_end["e_max"] - mc_end["e_max"],
        "delta_r_cont_shock_end": ms_end["r_cont"] - mc_end["r_cont"],
        "delta_mobility_shock_end": ms_end["mobility"] - mc_end["mobility"],
        "delta_neutral_0_shock_end": ms_end["neutral_0"] - mc_end["neutral_0"],
        "delta_neutral_1_shock_end": ms_end["neutral_1"] - mc_end["neutral_1"],
        "delta_e_max_final": ms_final["e_max"] - mc_final["e_max"],
        "delta_r_cont_final": ms_final["r_cont"] - mc_final["r_cont"],
        "delta_mobility_final": ms_final["mobility"] - mc_final["mobility"],
        "recovery_status": rec["status"],
        "recovery_time": rec["time"],
        "recovered": rec["recovered"],
    }


def run_climate_ab(
    out_dir: str | Path,
    seeds: list[int] | None = None,
    map_seed: int = 42,
    delta_t: float = 6.0,
    delta_m: float = 0.0,
    fork_tick: int = 400,
    shock_duration: int = 250,
    post_ticks: int = 400,
    ramp_ticks: int = 30,
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """Paired A/B climate_shift (D-lite `tpc_moisture`) on a procedural world with raw table persistence."""
    seeds = list(range(6000, 6030)) if seeds is None else list(seeds)
    runner = SeriesRunner(
        out_dir=out_dir,
        cpu_frac=cpu_frac,
        max_ram_gb=max_ram_gb,
        n_workers=n_workers,
        table_format=table_format,
    )
    tasks = [
        (s, map_seed, delta_t, delta_m, fork_tick, shock_duration, post_ticks, ramp_ticks)
        for s in seeds
    ]
    rows, elapsed = runner.map(_worker_climate_ab, tasks)
    flat_rows = [
        {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
        for r in rows
    ]
    raw_artifacts = runner.save_raw_table(flat_rows, stem="runs")

    spatial_keys = ("delta_pop_shock_end", "delta_mean_y_shock_end", "delta_refuge_share_shock_end")
    spatial_stats = {k: paired_wilcoxon_summary([float(r[k]) for r in rows]) for k in spatial_keys}
    sp_p = [spatial_stats[k]["p_raw"] for k in spatial_keys]
    if all(p is not None for p in sp_p):
        for k, pa in zip(spatial_keys, holm_bonferroni(sp_p)):
            spatial_stats[k]["p_holm"] = pa

    gene_keys = ("delta_e_max_shock_end", "delta_r_cont_shock_end", "delta_mobility_shock_end")
    gene_stats = {k: paired_wilcoxon_summary([float(r[k]) for r in rows]) for k in gene_keys}
    gp = [gene_stats[k]["p_raw"] for k in gene_keys]
    if all(p is not None for p in gp):
        for k, pa in zip(gene_keys, holm_bonferroni(gp)):
            gene_stats[k]["p_holm"] = pa

    rec_valid = [r for r in rows if r["recovery_status"] != "control_extinct" and r["recovery_time"] is not None]
    report = {
        "experiment": "climate_ab",
        "seeds": seeds,
        "map_seed": map_seed,
        "delta_t": delta_t,
        "delta_m": delta_m,
        "horizon": fork_tick + shock_duration + post_ticks,
        "elapsed_sec": round(elapsed, 2),
        "artifacts": raw_artifacts,
        "mcnemar_extinction": mcnemar_exact([r["extinct_ctrl"] for r in rows], [r["extinct_shock"] for r in rows]),
        "recovery": {
            "fraction_recovered": round(float(np.mean([r["recovered"] for r in rec_valid])), 4) if rec_valid else None,
            "kaplan_meier_median_ticks": kaplan_meier_median(
                [int(r["recovery_time"]) for r in rec_valid],
                [bool(r["recovered"]) for r in rec_valid],
            ),
        },
        "spatial_shock_end": spatial_stats,
        "genes_shock_end": gene_stats,
        "neutrals_shock_end": {
            "delta_neutral_0": paired_wilcoxon_summary([float(r["delta_neutral_0_shock_end"]) for r in rows]),
            "delta_neutral_1": paired_wilcoxon_summary([float(r["delta_neutral_1_shock_end"]) for r in rows]),
        },
    }
    runner.save_manifest(report)
    return report


def _worker_isolated_island(args: tuple[int, int, int, int, int]) -> dict[str, Any]:
    seed, map_seed, width, height, horizon = args
    cfg = SimConfig(
        sim_seed=seed,
        horizon=horizon,
        map=MapConfig(
            width=width,
            height=height,
            mode="procedural",
            map_seed=map_seed,
            procedural=ProceduralMapConfig(
                world_archetype="isolated_island",
                spawn_mode="multi_focus",
                spawn_foci=3,
                spawn_on_islands=True,
            ),
        ),
        population=PopulationConfig(initial_count=240, pool_capacity=20_000),
    )
    st = create_initial_state(cfg)
    am0 = st.alive
    c0 = st.component_id[st.y[am0], st.x[am0]]
    isl_cids = c0[c0 > 1]
    isl_cid = int(isl_cids[0]) if isl_cids.size > 0 else 2
    lin_main_0 = set(int(v) for v in st.lineage_id[am0][c0 == 1])
    lin_isl_0 = set(int(v) for v in st.lineage_id[am0][c0 == isl_cid])

    run(st, horizon)
    am = st.alive
    alive_idx = np.flatnonzero(am)
    c_end = st.component_id[st.y[am], st.x[am]] if st.n_alive > 0 else np.empty(0, dtype=np.int32)
    main_mask = np.zeros_like(am)
    isl_mask = np.zeros_like(am)
    if alive_idx.size > 0:
        main_mask[alive_idx[c_end == 1]] = True
        isl_mask[alive_idx[c_end == isl_cid]] = True

    lin_main_end = set(int(v) for v in st.lineage_id[main_mask])
    lin_isl_end = set(int(v) for v in st.lineage_id[isl_mask])
    cross = len(lin_main_end & lin_isl_0) + len(lin_isl_end & lin_main_0)

    mm = _extract_group_metrics(st, main_mask)
    im = _extract_group_metrics(st, isl_mask)
    return {
        "seed": seed,
        "map_seed": map_seed,
        "cross_migrations": int(cross),
        "mainland_pop": mm["n_alive"],
        "island_pop": im["n_alive"],
        "mainland_lineages": mm["n_lineages"],
        "island_lineages": im["n_lineages"],
        "mainland_e_max": mm["e_max"],
        "island_e_max": im["e_max"],
        "delta_e_max": im["e_max"] - mm["e_max"],
        "delta_r_cont": im["r_cont"] - mm["r_cont"],
        "delta_mobility": im["mobility"] - mm["mobility"],
        "delta_neutral_0": im["neutral_0"] - mm["neutral_0"],
        "delta_neutral_1": im["neutral_1"] - mm["neutral_1"],
    }


def run_isolated_island(
    out_dir: str | Path,
    seeds: list[int] | None = None,
    map_seed: int = 101,
    width: int = 64,
    height: int = 64,
    horizon: int = 1200,
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """Run independent mainland vs isolated-island evolution series with zero-crossing check."""
    seeds = list(range(6100, 6130)) if seeds is None else list(seeds)
    runner = SeriesRunner(
        out_dir=out_dir,
        cpu_frac=cpu_frac,
        max_ram_gb=max_ram_gb,
        n_workers=n_workers,
        table_format=table_format,
    )
    tasks = [(s, map_seed, width, height, horizon) for s in seeds]
    rows, elapsed = runner.map(_worker_isolated_island, tasks)
    flat_rows = [
        {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
        for r in rows
    ]
    raw_artifacts = runner.save_raw_table(flat_rows, stem="runs")

    trait_keys = ("delta_e_max", "delta_r_cont", "delta_mobility")
    divergence = {k: paired_wilcoxon_summary([float(r[k]) for r in rows]) for k in trait_keys}
    ps = [divergence[k]["p_raw"] for k in trait_keys]
    if all(p is not None for p in ps):
        for k, pa in zip(trait_keys, holm_bonferroni(ps)):
            divergence[k]["p_holm"] = pa

    report = {
        "experiment": "isolated_island",
        "seeds": seeds,
        "map_seed": map_seed,
        "width": width,
        "height": height,
        "horizon": horizon,
        "elapsed_sec": round(elapsed, 2),
        "artifacts": raw_artifacts,
        "total_cross_migrations": int(sum(r["cross_migrations"] for r in rows)),
        "mainland_survived": int(sum(1 for r in rows if r["mainland_pop"] > 0)),
        "island_survived": int(sum(1 for r in rows if r["island_pop"] > 0)),
        "mainland_median_pop": round(float(np.median([r["mainland_pop"] for r in rows])), 1),
        "island_median_pop": round(float(np.median([r["island_pop"] for r in rows])), 1),
        "divergence_island_minus_mainland": divergence,
        "neutrals": {
            "delta_neutral_0": paired_wilcoxon_summary([float(r["delta_neutral_0"]) for r in rows]),
            "delta_neutral_1": paired_wilcoxon_summary([float(r["delta_neutral_1"]) for r in rows]),
        },
    }
    runner.save_manifest(report)
    return report
