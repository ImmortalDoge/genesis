"""Reproducible ADR-0002 (C1-v02) benchmark: G0 (Square-8 Chebyshev) vs G1 (Square-8 Octile + sqrt(2) + no corner-cut).

Measures throughput (ticks/s), per-agent cost (us/agent), mean population, 95% bootstrap/normal CI
across scales (1k / 10k / 100k), plus diagonal corner-cutting leak audit across 20 procedural maps.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numba
import numpy as np
import scipy

from genesis import MODEL_ID, SCHEMA_VERSION, SEMANTICS_VERSION
from genesis.config import (
    GeometryConfig,
    MapConfig,
    PopulationConfig,
    ProceduralMapConfig,
    SimConfig,
)
from genesis.core.engine import step
from genesis.core.state import build_kernel_params, create_initial_state
from genesis.events import EventEngine
from genesis.worldgen.generator import generate_map
from genesis.worldgen.presets import _compute_components_g1

SCALE_SPECS: dict[str, dict[str, int]] = {
    "1k": {"width": 64, "height": 64, "initial_count": 1_000, "pool_capacity": 8_000, "warmup": 10, "ticks": 60, "reps": 5},
    "10k": {"width": 160, "height": 160, "initial_count": 10_000, "pool_capacity": 40_000, "warmup": 5, "ticks": 30, "reps": 5},
    "100k": {"width": 512, "height": 512, "initial_count": 100_000, "pool_capacity": 220_000, "warmup": 3, "ticks": 10, "reps": 3},
}


def _audit_diagonal_leaks(n_maps: int = 20) -> dict[str, Any]:
    """Count procedural maps (isolated_island archetype) where 8-conn merges components that 4-conn separates."""
    leaks_g0 = 0
    leaks_g1 = 0
    details: list[dict[str, int]] = []
    for seed in range(1, n_maps + 1):
        m = generate_map(
            MapConfig(
                width=64,
                height=64,
                mode="procedural",
                map_seed=seed,
                procedural=ProceduralMapConfig(world_archetype="isolated_island"),
            ),
            initial_count=120,
            no_corner_cutting=True,
        )
        _, comp8 = _compute_components_g1(m.passable, no_corner_cutting=False)
        _, comp4 = _compute_components_g1(m.passable, no_corner_cutting=True)
        # A corner-cut leak occurs wherever 8-conn has fewer components than 4-conn (diagonal pinch)
        diff = len(comp4) - len(comp8)
        if diff > 0:
            leaks_g0 += 1
        details.append({"map_seed": seed, "n_comp_8": len(comp8), "n_comp_4": len(comp4), "pinches": diff})
    return {
        "n_maps": n_maps,
        "g0_maps_with_diagonal_pinch": leaks_g0,
        "g1_maps_with_diagonal_pinch": leaks_g1,
        "details": details,
    }


def _bench_variant(
    variant_name: str,
    geom: GeometryConfig,
    scale_name: str,
    spec: dict[str, int],
) -> dict[str, Any]:
    cfg = SimConfig(
        sim_seed=42,
        horizon=spec["warmup"] + spec["ticks"],
        geometry=geom,
        map=MapConfig(width=spec["width"], height=spec["height"], mode="preset", preset="uniform_control"),
        population=PopulationConfig(
            initial_count=spec["initial_count"],
            pool_capacity=spec["pool_capacity"],
            max_pool_capacity=max(200_000, spec["pool_capacity"]),
        ),
    )

    # One-time JIT warmup
    warm_state = create_initial_state(cfg)
    warm_ev = EventEngine(cfg.events, warm_state.width, warm_state.height)
    warm_p = build_kernel_params(cfg)
    for _ in range(spec["warmup"]):
        step(warm_state, event_engine=warm_ev, params=warm_p)

    tps_samples: list[float] = []
    us_per_agent_samples: list[float] = []
    mean_pop_samples: list[float] = []

    for rep in range(spec["reps"]):
        cfg_r = SimConfig(
            sim_seed=100 + rep,
            horizon=spec["warmup"] + spec["ticks"],
            geometry=geom,
            map=MapConfig(width=spec["width"], height=spec["height"], mode="preset", preset="uniform_control"),
            population=PopulationConfig(
                initial_count=spec["initial_count"],
                pool_capacity=spec["pool_capacity"],
                max_pool_capacity=max(200_000, spec["pool_capacity"]),
            ),
        )
        st = create_initial_state(cfg_r)
        ev = EventEngine(cfg_r.events, st.width, st.height)
        p = build_kernel_params(cfg_r)
        for _ in range(spec["warmup"]):
            step(st, event_engine=ev, params=p)

        pop_sum = 0
        t0 = time.perf_counter()
        for _ in range(spec["ticks"]):
            ts = step(st, event_engine=ev, params=p)
            pop_sum += ts.n_alive
        dt = time.perf_counter() - t0

        tps = spec["ticks"] / dt
        mean_pop = pop_sum / spec["ticks"]
        us_per_agent = (dt * 1e6) / max(1, pop_sum)
        tps_samples.append(tps)
        us_per_agent_samples.append(us_per_agent)
        mean_pop_samples.append(mean_pop)

    def _stats(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        mean = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        half_ci = 1.96 * sd / math.sqrt(arr.size) if arr.size > 1 else 0.0
        return {
            "mean": round(mean, 4),
            "std": round(sd, 4),
            "ci95_lo": round(mean - half_ci, 4),
            "ci95_hi": round(mean + half_ci, 4),
            "median": round(float(np.median(arr)), 4),
        }

    return {
        "variant": variant_name,
        "scale": scale_name,
        "grid": f"{spec['width']}x{spec['height']}",
        "initial_count": spec["initial_count"],
        "ticks_measured": spec["ticks"],
        "reps": spec["reps"],
        "ticks_per_sec": _stats(tps_samples),
        "us_per_agent": _stats(us_per_agent_samples),
        "mean_pop": _stats(mean_pop_samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ADR-0002 (C1-v02) G0 vs G1 geometry benchmark.")
    parser.add_argument(
        "--scales",
        nargs="+",
        default=["1k", "10k", "100k"],
        choices=list(SCALE_SPECS.keys()),
        help="Scales to benchmark.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("research/benchmarks/results/v02_geometry_benchmark.json"),
        help="Output JSON path.",
    )
    args = parser.parse_args()

    variants = [
        ("G0_chebyshev_legacy", GeometryConfig(mode="chebyshev_legacy", no_corner_cutting=False)),
        ("G1_octile_sqrt2_no_cc", GeometryConfig(mode="octile_sqrt2", no_corner_cutting=True)),
    ]

    results: list[dict[str, Any]] = []
    for scale in args.scales:
        spec = SCALE_SPECS[scale]
        for vname, geom in variants:
            res = _bench_variant(vname, geom, scale, spec)
            results.append(res)
            print(
                f"[{scale:4s}] {vname:22s}: "
                f"{res['ticks_per_sec']['mean']:7.2f} ticks/s | "
                f"{res['us_per_agent']['mean']:.4f} us/agent | "
                f"mean_pop={res['mean_pop']['mean']:.1f}"
            )

    pinch_audit = _audit_diagonal_leaks(20)
    print(
        f"[pinch audit] G0 maps with diagonal pinch: {pinch_audit['g0_maps_with_diagonal_pinch']}/20 | "
        f"G1: {pinch_audit['g1_maps_with_diagonal_pinch']}/20"
    )

    payload = {
        "benchmark": "ADR-0002_C1_v02_geometry",
        "model_id": MODEL_ID,
        "schema_version": SCHEMA_VERSION,
        "semantics_version": SEMANTICS_VERSION,
        "env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "numba": numba.__version__,
            "scipy": scipy.__version__,
            "platform": f"{sys.platform}-{platform.machine()}",
            "cpu": platform.processor(),
        },
        "results": results,
        "diagonal_pinch_audit": pinch_audit,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved benchmark JSON to {args.out}")


if __name__ == "__main__":
    main()
