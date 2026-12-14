"""E10: Emergent pheromone proto-roads on two_oases (corridor traffic Gini, move_burn/step, post-drought recovery)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from genesis.config import EventSpec, MapConfig, PheromoneConfig, SimConfig
from genesis.core.engine import run, step
from genesis.core.state import build_kernel_params, create_initial_state
from genesis.events import EventEngine
from genesis.experiments.runner import SeriesRunner
from genesis.experiments.stats import (
    compute_recovery_time,
    holm_bonferroni,
    kaplan_meier_median,
    paired_wilcoxon_summary,
)
from genesis.worldgen.biomes import BIOME_ARID


def _gini(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64).ravel()
    arr = arr[arr >= 0.0]
    if arr.size == 0 or float(np.sum(arr)) <= 0.0:
        return 0.0
    s = np.sort(arr)
    n = s.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * s) / (n * np.sum(s))) - (n + 1.0) / n)


def _worker_e10(args: tuple[int, int, int, int]) -> dict[str, Any]:
    seed, fork_tick, drought_dur, post_ticks = args
    horizon = fork_tick + drought_dur + post_ticks
    base_cfg = SimConfig(
        sim_seed=seed,
        horizon=horizon,
        map=MapConfig(width=64, height=64, mode="preset", preset="two_oases"),
        pheromones=PheromoneConfig(enabled=True),
    )
    # Run paired branches: pheromones ON vs OFF with identical drought shock at fork_tick+1
    drought_ev = EventSpec(
        id="e10_local_drought",
        type="drought",
        start_tick=fork_tick + 1,
        duration=drought_dur,
        region={"kind": "circle", "cx": 18, "cy": 32, "radius": 10},
        params={"m_r": 0.30, "m_K": 0.60},
    )

    out: dict[str, Any] = {"seed": seed}
    for label, ph_on in (("on", True), ("off", False)):
        cfg = SimConfig.from_dict(base_cfg.to_dict())
        cfg.pheromones.enabled = ph_on
        cfg.events = [drought_ev]
        st = create_initial_state(cfg)
        ev = EventEngine(cfg.events, st.width, st.height)
        p = build_kernel_params(cfg)
        corridor_mask = st.biome_id == BIOME_ARID
        corridor_visits = np.zeros((st.height, st.width), dtype=np.float64)

        pops = np.zeros(horizon, dtype=np.int32)
        tot_move_burn = 0.0
        tot_moves = 0
        for t in range(horizon):
            ts = step(st, event_engine=ev, params=p)
            pops[t] = ts.n_alive
            tot_move_burn += st.energy_ledger.tick_move_burn
            tot_moves += ts.act_move
            corridor_visits += st.agent_count
            if ts.n_alive == 0:
                break

        # Control baseline without drought for recovery_time
        cfg_ctrl = SimConfig.from_dict(base_cfg.to_dict())
        cfg_ctrl.pheromones.enabled = ph_on
        cfg_ctrl.events = []
        st_c = create_initial_state(cfg_ctrl)
        h_c = run(st_c, horizon, stop_on_extinction=True)
        ctrl_pops = np.zeros(horizon, dtype=np.int32)
        for i, h in enumerate(h_c):
            ctrl_pops[i] = h.n_alive

        rec = compute_recovery_time(
            ctrl_pops, pops, shock_end_idx=fork_tick + drought_dur, horizon=post_ticks
        )
        out[f"gini_{label}"] = round(_gini(corridor_visits[corridor_mask]), 5)
        out[f"burn_per_move_{label}"] = round(tot_move_burn / max(1, tot_moves), 5)
        out[f"final_pop_{label}"] = int(st.n_alive)
        out[f"recovery_time_{label}"] = rec["time"]
        out[f"recovered_{label}"] = bool(rec["recovered"])

    return out


def run_e10_pheromones(
    out_dir: str | Path,
    *,
    seeds: list[int] | None = None,
    fork_tick: int = 300,
    drought_dur: int = 150,
    post_ticks: int = 400,
    n_workers: int | None = None,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """Run E10 emergent pheromone proto-roads paired experiment (§6.2)."""
    seeds = list(range(10000, 10030)) if seeds is None else list(seeds)
    runner = SeriesRunner(
        out_dir=out_dir,
        cpu_frac=cpu_frac,
        max_ram_gb=max_ram_gb,
        n_workers=n_workers,
        table_format=table_format,
    )
    tasks = [(s, fork_tick, drought_dur, post_ticks) for s in seeds]
    rows, elapsed = runner.map(_worker_e10, tasks)
    rows.sort(key=lambda r: r["seed"])
    artifacts = runner.save_raw_table(rows, stem="runs")

    w_gini = paired_wilcoxon_summary([float(r["gini_on"] - r["gini_off"]) for r in rows])
    w_burn = paired_wilcoxon_summary([float(r["burn_per_move_on"] - r["burn_per_move_off"]) for r in rows])
    p_raws = [
        float(w_gini["p_raw"]) if w_gini["p_raw"] is not None else 1.0,
        float(w_burn["p_raw"]) if w_burn["p_raw"] is not None else 1.0,
    ]
    p_adj = holm_bonferroni(p_raws)
    w_gini["p_holm"] = p_adj[0]
    w_burn["p_holm"] = p_adj[1]

    km_on = kaplan_meier_median(
        [r["recovery_time_on"] for r in rows if r["recovery_time_on"] is not None],
        [r["recovered_on"] for r in rows if r["recovery_time_on"] is not None],
    )
    km_off = kaplan_meier_median(
        [r["recovery_time_off"] for r in rows if r["recovery_time_off"] is not None],
        [r["recovered_off"] for r in rows if r["recovery_time_off"] is not None],
    )

    report = {
        "experiment": "E10_pheromone_proto_roads",
        "seeds": seeds,
        "elapsed_sec": round(elapsed, 2),
        "artifacts": artifacts,
        "wilcoxon_corridor_gini_on_minus_off": w_gini,
        "wilcoxon_burn_per_move_on_minus_off": w_burn,
        "kaplan_meier_recovery_median": {"pheromones_on": km_on, "pheromones_off": km_off},
    }
    runner.save_manifest(report)
    return report
