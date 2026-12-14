"""Reproducible ADR-0002 / v0.2d 10k performance gate benchmark.

Measures throughput (ticks/s), per-agent cost (us/agent), mean population,
95% CI, and peak RSS across incremental v0.2 subsystems at 10k agents (160x160):
  1. v02a_asexual_clean    (G1 + SplitMix64, asexual, no load/phero/share/3-phase)
  2. v02b_sexual_random    (+ sexual matching random + PedigreeTable IBD + 64-bit load)
  3. v02b_sexual_avoid_kin (+ mate_choice=avoid_close_kin hot IBD in matching)
  4. v02d_full_random      (full v0.2 defaults: + pheromones + ACTION_SHARE + 3-phase aging)
  5. v02d_full_avoid_kin   (full v0.2 + avoid_close_kin: worst-case hot-loop IBD)

Checks the ADR-0001 / ADR-0002 gate: >= 15 ticks/s at 10k agents.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numba
import numpy as np
import scipy

from genesis import MODEL_ID, SCHEMA_VERSION, SEMANTICS_VERSION
from genesis.config import (
    AgingConfig,
    GeneticsConfig,
    GeometryConfig,
    KinAltruismConfig,
    MapConfig,
    PheromoneConfig,
    PopulationConfig,
    ReproductionConfig,
    SeasonConfig,
    SimConfig,
)
from genesis.core.engine import step
from genesis.core.state import build_kernel_params, create_initial_state
from genesis.events import EventEngine


def _read_cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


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


def _build_variant_cfg(
    variant: str,
    seed: int,
    horizon: int,
    *,
    regime: str = "sustained_10k_deep_pedigree",
) -> SimConfig:
    if regime == "sustained_10k_deep_pedigree":
        # High-productivity uniform plains to sustain ~10k live agents through 120+ warmup ticks
        # so multi-generation IBD, sexual matching, pheromones, and ACTION_SHARE run at full load.
        base_map = MapConfig(width=160, height=160, mode="preset", preset="uniform_control")
        r_mult = 6.0
        season = SeasonConfig(amplitude=0.0)
    elif regime == "standard_10k_early_window":
        # Directly matches bench_v02_geometry.py 10k configuration
        base_map = MapConfig(width=160, height=160, mode="preset", preset="uniform_control")
        r_mult = 1.0
        season = SeasonConfig()
    else:
        raise ValueError(f"Unknown regime: {regime!r}")

    base_pop = PopulationConfig(
        initial_count=10_000,
        pool_capacity=60_000,
        max_pool_capacity=200_000,
    )
    geom = GeometryConfig(mode="octile_sqrt2", no_corner_cutting=True)

    if variant == "v02a_asexual_clean":
        return SimConfig(
            sim_seed=seed,
            horizon=horizon,
            r_multiplier=r_mult,
            season=season,
            geometry=geom,
            map=base_map,
            population=base_pop,
            genetics=GeneticsConfig(inbreeding_effect_mode="off"),
            reproduction=ReproductionConfig(mode="asexual"),
            pheromones=PheromoneConfig(enabled=False),
            aging=AgingConfig(mode="gompertz_1phase"),
            kin_altruism=KinAltruismConfig(enabled=False),
        )
    if variant == "v02b_sexual_random":
        return SimConfig(
            sim_seed=seed,
            horizon=horizon,
            r_multiplier=r_mult,
            season=season,
            geometry=geom,
            map=base_map,
            population=base_pop,
            genetics=GeneticsConfig(inbreeding_effect_mode="recessive_load"),
            reproduction=ReproductionConfig(mode="sexual", mate_choice="random"),
            pheromones=PheromoneConfig(enabled=False),
            aging=AgingConfig(mode="gompertz_1phase"),
            kin_altruism=KinAltruismConfig(enabled=False),
        )
    if variant == "v02b_sexual_avoid_kin":
        return SimConfig(
            sim_seed=seed,
            horizon=horizon,
            r_multiplier=r_mult,
            season=season,
            geometry=geom,
            map=base_map,
            population=base_pop,
            genetics=GeneticsConfig(inbreeding_effect_mode="recessive_load"),
            reproduction=ReproductionConfig(mode="sexual", mate_choice="avoid_close_kin"),
            pheromones=PheromoneConfig(enabled=False),
            aging=AgingConfig(mode="gompertz_1phase"),
            kin_altruism=KinAltruismConfig(enabled=False),
        )
    if variant == "v02d_full_random":
        return SimConfig(
            sim_seed=seed,
            horizon=horizon,
            r_multiplier=r_mult,
            season=season,
            geometry=geom,
            map=base_map,
            population=base_pop,
            genetics=GeneticsConfig(inbreeding_effect_mode="recessive_load"),
            reproduction=ReproductionConfig(mode="sexual", mate_choice="random"),
            pheromones=PheromoneConfig(enabled=True),
            aging=AgingConfig(mode="three_phase", compensator_enabled=True),
            kin_altruism=KinAltruismConfig(enabled=True),
        )
    if variant == "v02d_full_avoid_kin":
        return SimConfig(
            sim_seed=seed,
            horizon=horizon,
            r_multiplier=r_mult,
            season=season,
            geometry=geom,
            map=base_map,
            population=base_pop,
            genetics=GeneticsConfig(inbreeding_effect_mode="recessive_load"),
            reproduction=ReproductionConfig(mode="sexual", mate_choice="avoid_close_kin"),
            pheromones=PheromoneConfig(enabled=True),
            aging=AgingConfig(mode="three_phase", compensator_enabled=True),
            kin_altruism=KinAltruismConfig(enabled=True),
        )
    raise ValueError(f"Unknown variant: {variant!r}")


def _bench_variant(
    variant: str,
    *,
    regime: str,
    warmup: int,
    ticks: int,
    reps: int,
) -> dict[str, Any]:
    w_cfg = _build_variant_cfg(variant, seed=42, horizon=warmup + 5, regime=regime)
    w_st = create_initial_state(w_cfg)
    w_ev = EventEngine(w_cfg.events, w_st.width, w_st.height)
    w_p = build_kernel_params(w_cfg)
    for _ in range(5):
        step(w_st, event_engine=w_ev, params=w_p)

    tps_s: list[float] = []
    us_s: list[float] = []
    pop_s: list[float] = []
    births_s: list[float] = []
    pairs_s: list[float] = []
    shares_s: list[float] = []
    f_s: list[float] = []
    gen_s: list[float] = []

    for rep in range(reps):
        cfg = _build_variant_cfg(variant, seed=200 + rep, horizon=warmup + ticks, regime=regime)
        st = create_initial_state(cfg)
        ev = EventEngine(cfg.events, st.width, st.height)
        p = build_kernel_params(cfg)
        for _ in range(warmup):
            step(st, event_engine=ev, params=p)

        pop_sum = 0
        b_sum = 0
        pair_sum = 0
        sh_sum = 0
        t0 = time.perf_counter()
        for _ in range(ticks):
            ts = step(st, event_engine=ev, params=p)
            pop_sum += ts.n_alive
            b_sum += ts.births
            pair_sum += ts.mate_pairs
            sh_sum += ts.share_events
        dt = time.perf_counter() - t0

        tps_s.append(ticks / dt)
        pop_s.append(pop_sum / ticks)
        us_s.append((dt * 1e6) / max(1, pop_sum))
        births_s.append(b_sum / ticks)
        pairs_s.append(pair_sum / ticks)
        shares_s.append(sh_sum / ticks)
        f_s.append(float(np.mean(st.inbreeding_f[st.alive])) if st.n_alive > 0 else 0.0)
        gen_s.append(float(np.mean(st.generation[st.alive])) if st.n_alive > 0 else 0.0)

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    tps_stats = _stats(tps_s)
    return {
        "regime": regime,
        "variant": variant,
        "grid": "160x160",
        "initial_count": 10_000,
        "warmup_ticks": warmup,
        "ticks_measured": ticks,
        "reps": reps,
        "ticks_per_sec": tps_stats,
        "us_per_agent": _stats(us_s),
        "mean_pop": _stats(pop_s),
        "births_per_tick": round(float(np.mean(births_s)), 2),
        "pairs_per_tick": round(float(np.mean(pairs_s)), 2),
        "shares_per_tick": round(float(np.mean(shares_s)), 2),
        "end_mean_generation": round(float(np.mean(gen_s)), 2),
        "end_mean_F": round(float(np.mean(f_s)), 5),
        "gate_15_tps_pass": bool(tps_stats["ci95_lo"] >= 15.0),
        "margin_vs_15_tps": round(tps_stats["mean"] / 15.0, 2),
        "process_max_rss_mb": round(rss_mb, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ADR-0002 / v0.2d 10k full-stack performance gate.")
    parser.add_argument("--reps", type=int, default=5, help="Repetitions per variant.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("research/benchmarks/results/v02_full_profile_10k.json"),
    )
    args = parser.parse_args()

    variants = [
        "v02a_asexual_clean",
        "v02b_sexual_random",
        "v02b_sexual_avoid_kin",
        "v02d_full_random",
        "v02d_full_avoid_kin",
    ]
    regimes = [
        ("standard_10k_early_window", 5, 30),
        ("sustained_10k_deep_pedigree", 120, 30),
    ]
    results: list[dict[str, Any]] = []
    for regime, warmup, ticks in regimes:
        print(f"\n=== Regime: {regime} (warmup={warmup}, ticks={ticks}) ===")
        for v in variants:
            r = _bench_variant(v, regime=regime, warmup=warmup, ticks=ticks, reps=args.reps)
            results.append(r)
            print(
                f"[{v:22s}] {r['ticks_per_sec']['mean']:7.2f} t/s "
                f"[{r['ticks_per_sec']['ci95_lo']:.2f}, {r['ticks_per_sec']['ci95_hi']:.2f}] | "
                f"{r['us_per_agent']['mean']:.4f} us/ag | "
                f"pop={r['mean_pop']['mean']:7.1f} | gen={r['end_mean_generation']:4.2f} | "
                f"b/t={r['births_per_tick']:5.1f} sh/t={r['shares_per_tick']:5.1f} | "
                f"gate={r['gate_15_tps_pass']} ({r['margin_vs_15_tps']}x)"
            )

    payload = {
        "benchmark": "ADR-0002_v02d_full_profile_10k",
        "model_id": MODEL_ID,
        "schema_version": SCHEMA_VERSION,
        "semantics_version": SEMANTICS_VERSION,
        "env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "numba": numba.__version__,
            "scipy": scipy.__version__,
            "platform": f"{sys.platform}-{platform.machine()}",
            "cpu": _read_cpu_model(),
        },
        "gate_threshold_tps": 15.0,
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
