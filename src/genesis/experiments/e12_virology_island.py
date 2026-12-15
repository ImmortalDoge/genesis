"""E12: Isolated island vs mainland bottleneck, MHC diversity, and Genetic Rescue (virology V4)."""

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
    ReproductionConfig,
    SimConfig,
)
from genesis.core.engine import run, step
from genesis.core.genetics import GENE_NEUTRAL_0, GENE_NEUTRAL_1
from genesis.core.state import WorldState, build_kernel_params, create_initial_state
from genesis.events import EventEngine, resolve_component_mask
from genesis.experiments.runner import SeriesRunner
from genesis.experiments.stats import (
    bootstrap_ci_json,
    holm_summary,
    mcnemar_exact,
    neutral_vs_half_test,
    paired_diffs,
    paired_wilcoxon_summary,
)
from genesis.extensions.base import CAUSE_EXT
from genesis.extensions.virology.extension import _compute_mhc_eff_alleles
from genesis.storage import load_snapshot, save_snapshot


def _component_mhc_stats(state: WorldState, zone_mask: np.ndarray) -> dict[str, float | int]:
    """Compute population count, MHC heterozygosity, and effective alleles N_e inside a 2D cell mask."""
    if state.n_alive == 0:
        return {"pop": 0, "het": float("nan"), "ne": float("nan"), "active": 0}
    slots = state.alive_by_id[: state.n_alive]
    in_zone = zone_mask[state.y[slots], state.x[slots]]
    z_slots = slots[in_zone]
    n_z = int(z_slots.shape[0])
    if n_z == 0:
        return {"pop": 0, "het": float("nan"), "ne": float("nan"), "active": 0}
    arr = state.extensions["virology"].arrays
    het = float(np.mean(arr["mhc_a"][z_slots] != arr["mhc_b"][z_slots]))
    ne = float(_compute_mhc_eff_alleles(arr["mhc_a"], arr["mhc_b"], z_slots, n_z))
    n_act = int(np.count_nonzero(arr["inf_state"][z_slots] == 1))
    return {"pop": n_z, "het": het, "ne": ne, "active": n_act}


def _build_e12_base_config(
    seed: int,
    map_seed: int,
    horizon: int,
    *,
    mate_choice: str = "random",
) -> SimConfig:
    cfg = SimConfig(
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
        reproduction=ReproductionConfig(mode="sexual", mate_choice=mate_choice),
        population=PopulationConfig(initial_count=300, pool_capacity=20_000),
        extensions={"virology": {"enabled": True, "init_infected": 0}},
    )
    cfg.validate()
    return cfg


def _e12_events(branch_tick: int, outbreak_tick: int, *, with_rescue: bool) -> list[EventSpec]:
    evs: list[EventSpec] = []
    if with_rescue:
        evs.append(
            EventSpec(
                id="e12_rescue_mig",
                type="migration",
                start_tick=branch_tick + 1,
                duration=1,
                region={"kind": "component", "target": "mainland"},
                params={
                    "target_region": {"kind": "component", "target": "island"},
                    "count": 4,
                    "only_healthy": True,
                },
            )
        )
    evs.extend(
        [
            EventSpec(
                id="e12_seed_mainland",
                type="ext:virology:seed_outbreak",
                start_tick=outbreak_tick,
                duration=1,
                region={"kind": "component", "target": "mainland"},
                params={"count": 5, "strain_id": 1, "virulence": 0.45},
            ),
            EventSpec(
                id="e12_seed_island",
                type="ext:virology:seed_outbreak",
                start_tick=outbreak_tick,
                duration=1,
                region={"kind": "component", "target": "island"},
                params={"count": 3, "strain_id": 2, "virulence": 0.45},
            ),
        ]
    )
    return evs


def _run_e12_branch(
    state: WorldState,
    events: list[EventSpec],
    outbreak_tick: int,
    horizon: int,
    main_mask: np.ndarray,
    isl_mask: np.ndarray,
) -> dict[str, Any]:
    cfg = copy.deepcopy(state.config)
    cfg.events = events
    cfg.validate()
    state.config = cfg
    ee = EventEngine(cfg.events, state.width, state.height)
    params = build_kernel_params(cfg)

    pre_ticks = max(0, outbreak_tick - 1 - state.tick)
    for _ in range(pre_ticks):
        if state.n_alive == 0:
            break
        step(state, event_engine=ee, params=params)
    main_pre = _component_mhc_stats(state, main_mask)
    isl_pre = _component_mhc_stats(state, isl_mask)

    rem = max(0, horizon - state.tick)
    min_isl_pop = int(isl_pre["pop"])
    tot_deaths_ext = 0
    isl_deaths_ext = 0
    for _ in range(rem):
        if state.n_alive == 0:
            min_isl_pop = 0
            break
        st_tick = step(state, event_engine=ee, params=params)
        tot_deaths_ext += int(st_tick.deaths_ext)
        if st_tick.deaths_ext > 0 and state._ext_runtime is not None:
            lv = state._ext_runtime.lifecycle_view
            dc = lv.died_count
            if dc > 0:
                bufs = lv.bufs
                ext_mask = bufs.died_cause[:dc] == CAUSE_EXT
                if np.any(ext_mask):
                    dx = bufs.died_x[:dc][ext_mask]
                    dy = bufs.died_y[:dc][ext_mask]
                    isl_deaths_ext += int(np.count_nonzero(isl_mask[dy, dx]))
        isl_now = int(np.sum(state.agent_count[isl_mask]))
        if isl_now < min_isl_pop:
            min_isl_pop = isl_now

    main_end = _component_mhc_stats(state, main_mask)
    isl_end = _component_mhc_stats(state, isl_mask)
    if state.n_alive > 0:
        slots = state.alive_by_id[: state.n_alive]
        n0 = float(np.mean(state.genome[slots, GENE_NEUTRAL_0]))
        n1 = float(np.mean(state.genome[slots, GENE_NEUTRAL_1]))
    else:
        n0 = float("nan")
        n1 = float("nan")

    return {
        "mainland_pop_pre": int(main_pre["pop"]),
        "island_pop_pre": int(isl_pre["pop"]),
        "island_extinct_pre": int(isl_pre["pop"]) == 0,
        "mainland_mhc_ne_pre": float(main_pre["ne"]),
        "island_mhc_ne_pre": float(isl_pre["ne"]),
        "mainland_mhc_het_pre": float(main_pre["het"]),
        "island_mhc_het_pre": float(isl_pre["het"]),
        "mainland_pop_final": int(main_end["pop"]),
        "island_pop_final": int(isl_end["pop"]),
        "island_min_pop": int(min_isl_pop),
        "island_extinct": int(isl_end["pop"]) == 0,
        "mainland_mhc_ne_final": float(main_end["ne"]),
        "island_mhc_ne_final": float(isl_end["ne"]),
        "island_mhc_het_final": float(isl_end["het"]),
        "island_deaths_ext": int(isl_deaths_ext),
        "total_deaths_ext": int(tot_deaths_ext),
        "mean_neutral_0": n0,
        "mean_neutral_1": n1,
    }


def _worker_e12(args: tuple[int, int, int, int, int]) -> list[dict[str, Any]]:
    seed, map_seed, horizon, branch_tick, outbreak_tick = args
    rows: list[dict[str, Any]] = []

    # Shared pre-branch drift 0..branch_tick for no_rescue (A) and genetic_rescue (B)
    base_cfg = _build_e12_base_config(seed, map_seed, horizon, mate_choice="random")
    st_base = create_initial_state(base_cfg)
    main_mask = resolve_component_mask("mainland", st_base.component_id, st_base.passable)
    isl_mask = resolve_component_mask("island", st_base.component_id, st_base.passable)
    run(st_base, branch_tick, stop_on_extinction=True)

    with tempfile.TemporaryDirectory() as td:
        snap_prefix = Path(td) / f"e12_s{seed}_t{branch_tick}"
        save_snapshot(st_base, snap_prefix)

        st_a = load_snapshot(snap_prefix)
        res_a = _run_e12_branch(
            st_a,
            _e12_events(branch_tick, outbreak_tick, with_rescue=False),
            outbreak_tick,
            horizon,
            main_mask,
            isl_mask,
        )
        rows.append({"arm": "no_rescue", "seed": seed, **res_a})

        st_b = load_snapshot(snap_prefix)
        res_b = _run_e12_branch(
            st_b,
            _e12_events(branch_tick, outbreak_tick, with_rescue=True),
            outbreak_tick,
            horizon,
            main_mask,
            isl_mask,
        )
        rows.append({"arm": "genetic_rescue", "seed": seed, **res_b})

    # Control arm: avoid_close_kin
    kin_cfg = _build_e12_base_config(seed, map_seed, horizon, mate_choice="avoid_close_kin")
    st_c = create_initial_state(kin_cfg)
    main_mask_c = resolve_component_mask("mainland", st_c.component_id, st_c.passable)
    isl_mask_c = resolve_component_mask("island", st_c.component_id, st_c.passable)
    run(st_c, branch_tick, stop_on_extinction=True)
    res_c = _run_e12_branch(
        st_c,
        _e12_events(branch_tick, outbreak_tick, with_rescue=False),
        outbreak_tick,
        horizon,
        main_mask_c,
        isl_mask_c,
    )
    rows.append({"arm": "avoid_close_kin", "seed": seed, **res_c})
    return rows


def run_e12_virology_island(
    out_dir: str | Path,
    *,
    seeds: list[int] | None = None,
    map_seed: int = 2026,
    horizon: int = 2000,
    branch_tick: int = 400,
    outbreak_tick: int = 501,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """E12 (virology V4): Island MHC bottleneck + Genetic Rescue (4 migrants) vs no_rescue & avoid_close_kin."""
    if not (0 < branch_tick < outbreak_tick <= horizon):
        raise ValueError(
            f"E12 requires 0 < branch_tick ({branch_tick}) < outbreak_tick ({outbreak_tick}) <= horizon ({horizon})."
        )
    seeds = seeds if seeds is not None else list(range(12_000, 12_030))
    tasks = [(s, map_seed, horizon, branch_tick, outbreak_tick) for s in seeds]
    runner = SeriesRunner(out_dir, cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, table_format=table_format)
    nested, _ = runner.map(_worker_e12, tasks)
    rows = [r for grp in nested for r in grp]

    by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[int(r["seed"])] = r

    summary: dict[str, Any] = {}
    for arm, smap in by_arm.items():
        rlist = [smap[s] for s in seeds if s in smap]
        summary[arm] = {
            "n_seeds": len(rlist),
            "island_extinction_pre_rate": round(float(np.mean([r["island_extinct_pre"] for r in rlist])), 4),
            "island_extinction_rate": round(float(np.mean([r["island_extinct"] for r in rlist])), 4),
            "island_mhc_ne_pre": bootstrap_ci_json([r["island_mhc_ne_pre"] for r in rlist], seed=12),
            "mainland_mhc_ne_pre": bootstrap_ci_json([r["mainland_mhc_ne_pre"] for r in rlist], seed=12),
            "island_min_pop": bootstrap_ci_json([r["island_min_pop"] for r in rlist], seed=12),
            "island_pop_final": bootstrap_ci_json([r["island_pop_final"] for r in rlist], seed=12),
            "island_deaths_ext": bootstrap_ci_json([r["island_deaths_ext"] for r in rlist], seed=12),
            "neutral_0_check": neutral_vs_half_test(np.asarray([r["mean_neutral_0"] for r in rlist], dtype=np.float64)),
            "neutral_1_check": neutral_vs_half_test(np.asarray([r["mean_neutral_1"] for r in rlist], dtype=np.float64)),
        }

    # Paired tests: genetic_rescue vs no_rescue, avoid_close_kin vs no_rescue, plus island vs mainland bottleneck
    a_rows = [by_arm["no_rescue"][s] for s in seeds]
    b_rows = [by_arm["genetic_rescue"][s] for s in seeds]
    c_rows = [by_arm["avoid_close_kin"][s] for s in seeds]
    test_keys = (
        "bottleneck_ne_island_vs_mainland_pre",
        "rescue_vs_no_rescue_island_ne_pre",
        "rescue_vs_no_rescue_island_min_pop",
        "rescue_vs_no_rescue_island_pop_final",
        "rescue_vs_no_rescue_island_deaths_ext",
        "rescue_vs_no_rescue_island_extinct_mcnemar",
        "avoid_close_kin_vs_no_rescue_island_ne_pre",
        "avoid_close_kin_vs_no_rescue_island_min_pop",
    )
    tests: dict[str, Any] = {
        "bottleneck_ne_island_vs_mainland_pre": paired_wilcoxon_summary(
            paired_diffs([r["island_mhc_ne_pre"] for r in a_rows], [r["mainland_mhc_ne_pre"] for r in a_rows])
        ),
        "rescue_vs_no_rescue_island_ne_pre": paired_wilcoxon_summary(
            paired_diffs([r["island_mhc_ne_pre"] for r in b_rows], [r["island_mhc_ne_pre"] for r in a_rows])
        ),
        "rescue_vs_no_rescue_island_min_pop": paired_wilcoxon_summary(
            paired_diffs([r["island_min_pop"] for r in b_rows], [r["island_min_pop"] for r in a_rows])
        ),
        "rescue_vs_no_rescue_island_pop_final": paired_wilcoxon_summary(
            paired_diffs([r["island_pop_final"] for r in b_rows], [r["island_pop_final"] for r in a_rows])
        ),
        "rescue_vs_no_rescue_island_deaths_ext": paired_wilcoxon_summary(
            paired_diffs([r["island_deaths_ext"] for r in b_rows], [r["island_deaths_ext"] for r in a_rows])
        ),
        "rescue_vs_no_rescue_island_extinct_mcnemar": mcnemar_exact(
            [bool(r["island_extinct"]) for r in a_rows],
            [bool(r["island_extinct"]) for r in b_rows],
        ),
        "avoid_close_kin_vs_no_rescue_island_ne_pre": paired_wilcoxon_summary(
            paired_diffs([r["island_mhc_ne_pre"] for r in c_rows], [r["island_mhc_ne_pre"] for r in a_rows])
        ),
        "avoid_close_kin_vs_no_rescue_island_min_pop": paired_wilcoxon_summary(
            paired_diffs([r["island_min_pop"] for r in c_rows], [r["island_min_pop"] for r in a_rows])
        ),
    }
    tests["holm_bonferroni_alpha001"] = holm_summary(tests, test_keys, alpha=0.01)

    artifacts = runner.save_raw_table(rows)
    report = {
        "experiment": "E12_virology_island_genetic_rescue",
        "horizon": horizon,
        "branch_tick": branch_tick,
        "outbreak_tick": outbreak_tick,
        "artifacts": artifacts,
        "arms": summary,
        "tests": tests,
    }
    runner.save_manifest(report)
    return report
