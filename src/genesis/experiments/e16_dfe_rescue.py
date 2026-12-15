"""E16: Simultaneous Genetic Purging (L), Mutational Meltdown (M), and Genetic Rescue (genetics_ext G2)."""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from genesis.config import (
    EventSpec,
    GeneticsConfig,
    MapConfig,
    PopulationConfig,
    ProceduralMapConfig,
    ReproductionConfig,
    SimConfig,
)
from genesis.core.engine import run, step
from genesis.core.genetics import GENE_NEUTRAL_0, GENE_NEUTRAL_1
from genesis.core.recessive_load import count_hom_het, popcount64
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
from genesis.storage import load_snapshot, save_snapshot


def _component_dfe_stats(state: WorldState, zone_mask: np.ndarray) -> dict[str, float | int]:
    """Compute per-component DFE (L and M classes) statistics for mainland vs island comparison."""
    if state.n_alive == 0:
        return {
            "pop": 0,
            "het_lethal": float("nan"),
            "hom_lethal": float("nan"),
            "fixed_lethal": float("nan"),
            "het_mild": float("nan"),
            "hom_mild": float("nan"),
            "fixed_mild": float("nan"),
        }
    slots = state.alive_by_id[: state.n_alive]
    in_zone = zone_mask[state.y[slots], state.x[slots]]
    z_slots = slots[in_zone]
    n_z = int(z_slots.shape[0])
    if n_z == 0:
        return {
            "pop": 0,
            "het_lethal": float("nan"),
            "hom_lethal": float("nan"),
            "fixed_lethal": float("nan"),
            "het_mild": float("nan"),
            "hom_mild": float("nan"),
            "fixed_mild": float("nan"),
        }
    arr = state.extensions["genetics_ext"].arrays
    la = arr["lethal_a"]
    lb = arr["lethal_b"]
    ma = arr["mild_a"]
    mb = arr["mild_b"]

    hom_l = 0
    het_l = 0
    hom_m = 0
    het_m = 0
    fix_l_mask = np.uint64(0xFFFFFFFFFFFFFFFF)
    fix_m_mask = np.uint64(0xFFFFFFFFFFFFFFFF)
    for s in z_slots:
        si = int(s)
        hl, htl = count_hom_het(la[si], lb[si])
        hm, htm = count_hom_het(ma[si], mb[si])
        hom_l += int(hl)
        het_l += int(htl)
        hom_m += int(hm)
        het_m += int(htm)
        fix_l_mask &= la[si] & lb[si]
        fix_m_mask &= ma[si] & mb[si]

    return {
        "pop": n_z,
        "het_lethal": het_l / n_z,
        "hom_lethal": hom_l / n_z,
        "fixed_lethal": int(popcount64(fix_l_mask)),
        "het_mild": het_m / n_z,
        "hom_mild": hom_m / n_z,
        "fixed_mild": int(popcount64(fix_m_mask)),
    }


def _build_e16_config(seed: int, map_seed: int, horizon: int) -> SimConfig:
    gen = GeneticsConfig()
    gen.inbreeding_effect_mode = "off"
    cfg = SimConfig(
        sim_seed=seed,
        horizon=horizon,
        map=MapConfig(
            width=64,
            height=64,
            mode="procedural",
            map_seed=map_seed,
            procedural=ProceduralMapConfig(
                world_archetype="isolated_island",
                min_island_cells=36,
                spawn_on_islands=True,
            ),
        ),
        genetics=gen,
        reproduction=ReproductionConfig(mode="sexual", mate_choice="random"),
        population=PopulationConfig(initial_count=200, pool_capacity=20_000),
        extensions={"genetics_ext": {"enabled": True}},
    )
    cfg.validate()
    return cfg


def _worker_e16(args: tuple[int, int, int, int]) -> list[dict[str, Any]]:
    seed, map_seed, horizon, branch_tick = args
    cfg = _build_e16_config(seed, map_seed, horizon)
    st_base = create_initial_state(cfg)
    main_mask = resolve_component_mask("mainland", st_base.component_id, st_base.passable)
    isl_mask = resolve_component_mask("island", st_base.component_id, st_base.passable)

    run(st_base, branch_tick, stop_on_extinction=True)
    main_pre = _component_dfe_stats(st_base, main_mask)
    isl_pre = _component_dfe_stats(st_base, isl_mask)

    rem = max(0, horizon - st_base.tick)
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        snap_prefix = Path(td) / f"e16_s{seed}_t{branch_tick}"
        save_snapshot(st_base, snap_prefix)

        for arm, with_rescue in (("isolation_control", False), ("genetic_rescue", True)):
            st_b = load_snapshot(snap_prefix)
            b_cfg = copy.deepcopy(st_b.config)
            if with_rescue:
                b_cfg.events = [
                    EventSpec(
                        id="e16_rescue_mig",
                        type="migration",
                        start_tick=branch_tick + 1,
                        duration=1,
                        region={"kind": "component", "target": "mainland"},
                        params={
                            "target_region": {"kind": "component", "target": "island"},
                            "count": 4,
                            "only_healthy": False,
                        },
                    )
                ]
                b_cfg.validate()
            st_b.config = b_cfg
            ee = EventEngine(b_cfg.events, st_b.width, st_b.height)
            params = build_kernel_params(b_cfg)
            for _ in range(rem):
                if st_b.n_alive == 0:
                    break
                step(st_b, event_engine=ee, params=params)

            main_end = _component_dfe_stats(st_b, main_mask)
            isl_end = _component_dfe_stats(st_b, isl_mask)
            if st_b.n_alive > 0:
                slots = st_b.alive_by_id[: st_b.n_alive]
                n0 = float(np.mean(st_b.genome[slots, GENE_NEUTRAL_0]))
                n1 = float(np.mean(st_b.genome[slots, GENE_NEUTRAL_1]))
            else:
                n0 = float("nan")
                n1 = float("nan")

            rows.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "mainland_pop_pre": int(main_pre["pop"]),
                    "island_pop_pre": int(isl_pre["pop"]),
                    "island_extinct_pre": int(isl_pre["pop"]) == 0,
                    "mainland_het_lethal_pre": float(main_pre["het_lethal"]),
                    "island_het_lethal_pre": float(isl_pre["het_lethal"]),
                    "mainland_hom_mild_pre": float(main_pre["hom_mild"]),
                    "island_hom_mild_pre": float(isl_pre["hom_mild"]),
                    "mainland_fixed_mild_pre": float(main_pre["fixed_mild"]),
                    "island_fixed_mild_pre": float(isl_pre["fixed_mild"]),
                    "mainland_pop_final": int(main_end["pop"]),
                    "island_pop_final": int(isl_end["pop"]),
                    "island_extinct": int(isl_end["pop"]) == 0,
                    "island_het_lethal_final": float(isl_end["het_lethal"]),
                    "island_hom_mild_final": float(isl_end["hom_mild"]),
                    "island_fixed_mild_final": float(isl_end["fixed_mild"]),
                    "mean_neutral_0": n0,
                    "mean_neutral_1": n1,
                }
            )
    return rows


def run_e16_dfe_rescue(
    out_dir: str | Path,
    *,
    seeds: list[int] | None = None,
    map_seed: int = 2026,
    horizon: int = 2500,
    branch_tick: int = 1500,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """E16 (genetics_ext G2): Simultaneous Purging (L) + Meltdown (M) & Genetic Rescue on compact island."""
    if not (0 < branch_tick < horizon):
        raise ValueError(f"E16 requires 0 < branch_tick ({branch_tick}) < horizon ({horizon}).")
    seeds = seeds if seeds is not None else list(range(16_000, 16_030))
    tasks = [(s, map_seed, horizon, branch_tick) for s in seeds]
    runner = SeriesRunner(out_dir, cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, table_format=table_format)
    nested, _ = runner.map(_worker_e16, tasks)
    rows = [r for grp in nested for r in grp]

    by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[int(r["seed"])] = r

    summary: dict[str, Any] = {}
    for arm in ("isolation_control", "genetic_rescue"):
        rlist = [by_arm[arm][s] for s in seeds]
        summary[arm] = {
            "n_seeds": len(rlist),
            "island_extinction_pre_rate": round(float(np.mean([r["island_extinct_pre"] for r in rlist])), 4),
            "island_extinction_rate": round(float(np.mean([r["island_extinct"] for r in rlist])), 4),
            "island_pop_pre": bootstrap_ci_json([r["island_pop_pre"] for r in rlist], seed=16),
            "island_pop_final": bootstrap_ci_json([r["island_pop_final"] for r in rlist], seed=16),
            "island_het_lethal_pre": bootstrap_ci_json([r["island_het_lethal_pre"] for r in rlist], seed=16),
            "mainland_het_lethal_pre": bootstrap_ci_json([r["mainland_het_lethal_pre"] for r in rlist], seed=16),
            "island_hom_mild_pre": bootstrap_ci_json([r["island_hom_mild_pre"] for r in rlist], seed=16),
            "island_hom_mild_final": bootstrap_ci_json([r["island_hom_mild_final"] for r in rlist], seed=16),
            "island_fixed_mild_pre": bootstrap_ci_json([r["island_fixed_mild_pre"] for r in rlist], seed=16),
            "island_fixed_mild_final": bootstrap_ci_json([r["island_fixed_mild_final"] for r in rlist], seed=16),
            "neutral_0_check": neutral_vs_half_test(np.asarray([r["mean_neutral_0"] for r in rlist], dtype=np.float64)),
            "neutral_1_check": neutral_vs_half_test(np.asarray([r["mean_neutral_1"] for r in rlist], dtype=np.float64)),
        }

    ctrl = [by_arm["isolation_control"][s] for s in seeds]
    resc = [by_arm["genetic_rescue"][s] for s in seeds]
    test_keys = (
        "h1a_purging_het_lethal_island_vs_mainland_pre",
        "h1a_drift_hom_mild_island_vs_mainland_pre",
        "h1a_drift_fixed_mild_island_vs_mainland_pre",
        "h1b_rescue_vs_ctrl_fixed_mild_final",
        "h1b_rescue_vs_ctrl_hom_mild_final",
        "h1b_rescue_vs_ctrl_island_pop_final",
        "h1b_rescue_vs_ctrl_island_extinct_mcnemar",
    )
    tests: dict[str, Any] = {
        "h1a_purging_het_lethal_island_vs_mainland_pre": paired_wilcoxon_summary(
            paired_diffs([r["island_het_lethal_pre"] for r in ctrl], [r["mainland_het_lethal_pre"] for r in ctrl])
        ),
        "h1a_drift_hom_mild_island_vs_mainland_pre": paired_wilcoxon_summary(
            paired_diffs([r["island_hom_mild_pre"] for r in ctrl], [r["mainland_hom_mild_pre"] for r in ctrl])
        ),
        "h1a_drift_fixed_mild_island_vs_mainland_pre": paired_wilcoxon_summary(
            paired_diffs([r["island_fixed_mild_pre"] for r in ctrl], [r["mainland_fixed_mild_pre"] for r in ctrl])
        ),
        "h1b_rescue_vs_ctrl_fixed_mild_final": paired_wilcoxon_summary(
            paired_diffs([r["island_fixed_mild_final"] for r in resc], [r["island_fixed_mild_final"] for r in ctrl])
        ),
        "h1b_rescue_vs_ctrl_hom_mild_final": paired_wilcoxon_summary(
            paired_diffs([r["island_hom_mild_final"] for r in resc], [r["island_hom_mild_final"] for r in ctrl])
        ),
        "h1b_rescue_vs_ctrl_island_pop_final": paired_wilcoxon_summary(
            paired_diffs([r["island_pop_final"] for r in resc], [r["island_pop_final"] for r in ctrl])
        ),
        "h1b_rescue_vs_ctrl_island_extinct_mcnemar": mcnemar_exact(
            [bool(r["island_extinct"]) for r in ctrl],
            [bool(r["island_extinct"]) for r in resc],
        ),
    }
    tests["holm_bonferroni_alpha001"] = holm_summary(tests, test_keys, alpha=0.01)

    artifacts = runner.save_raw_table(rows)
    report = {
        "experiment": "E16_dfe_purging_meltdown_genetic_rescue",
        "horizon": horizon,
        "branch_tick": branch_tick,
        "artifacts": artifacts,
        "arms": summary,
        "tests": tests,
    }
    runner.save_manifest(report)
    return report
