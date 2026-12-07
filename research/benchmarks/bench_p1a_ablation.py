"""Controlled ablation benchmark: A0 (v0.1a.2) vs A1+ (P1a+, bitwise-compatible) vs A1 (P1b, RNG-reordered).

Measures aligned tick windows, per-agent microseconds (mean + 95% CI across 5 seeds),
and isolates the exact contribution of P1a+ vs P1b (addressing REV-01 & REV-08).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from research.prototypes.a0_genesis_baseline import GenesisBaselinePrototype
from research.prototypes.a1_genesis_opt_numba import GenesisOptNumbaPrototype
from research.prototypes.a1_plus_legacy_rng import GenesisP1aPlusPrototype
from research.prototypes.common import ScenarioSpec, make_scaled_spec


def run_ablation_scale(n_agents: int, ticks: int, seeds: list[int]) -> dict[str, Any]:
    variants = [
        ("A0_v01a2", GenesisBaselinePrototype),
        ("A1_plus_P1a_plus", GenesisP1aPlusPrototype),
        ("A1_P1b_reordered_rng", GenesisOptNumbaPrototype),
    ]
    # Warmup all 3 JIT kernels
    for _, cls in variants:
        w = cls()
        w.setup(ScenarioSpec(sim_seed=0, width=32, height=32, initial_count=20, collect_stats=True))
        for _ in range(3):
            w.step()

    out: dict[str, Any] = {"n_agents": n_agents, "ticks": ticks, "seeds": seeds, "variants": {}}
    for label, cls in variants:
        seed_ms: list[float] = []
        seed_us_per_agent: list[float] = []
        seed_mean_pop: list[float] = []
        for s in seeds:
            spec = make_scaled_spec(n_agents, sim_seed=s, collect_stats=True)
            p = cls()
            p.setup(spec)
            t0 = time.perf_counter_ns()
            pop_sum = 0
            for _ in range(ticks):
                rep = p.step()
                pop_sum += rep.n_alive
            elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
            avg_pop = pop_sum / ticks
            seed_ms.append(elapsed_ms / ticks)
            seed_us_per_agent.append((elapsed_ms * 1000.0) / pop_sum if pop_sum > 0 else 0.0)
            seed_mean_pop.append(avg_pop)

        arr_ms = np.array(seed_ms, dtype=np.float64)
        arr_us = np.array(seed_us_per_agent, dtype=np.float64)
        mean_us = float(np.mean(arr_us))
        se_us = float(np.std(arr_us, ddof=1) / np.sqrt(len(arr_us))) if len(arr_us) > 1 else 0.0
        out["variants"][label] = {
            "mean_tick_ms": round(float(np.mean(arr_ms)), 4),
            "mean_live_pop": round(float(np.mean(seed_mean_pop)), 1),
            "us_per_agent_mean": round(mean_us, 4),
            "us_per_agent_ci95": [round(mean_us - 2.776 * se_us, 4), round(mean_us + 2.776 * se_us, 4)],
            "per_seed_us_per_agent": [round(float(x), 4) for x in arr_us],
        }

    u_a0 = out["variants"]["A0_v01a2"]["us_per_agent_mean"]
    u_a1p = out["variants"]["A1_plus_P1a_plus"]["us_per_agent_mean"]
    u_a1 = out["variants"]["A1_P1b_reordered_rng"]["us_per_agent_mean"]
    out["speedups_per_agent"] = {
        "P1a_plus_over_A0": round(u_a0 / u_a1p, 3),
        "A1_P1b_over_A0": round(u_a0 / u_a1, 3),
        "marginal_P1b_over_P1a_plus": round(u_a1p / u_a1, 3),
    }
    return out


def main() -> None:
    results = [
        run_ablation_scale(1_000, ticks=60, seeds=[42, 43, 44, 45, 46]),
        run_ablation_scale(10_000, ticks=30, seeds=[42, 43, 44, 45, 46]),
        run_ablation_scale(100_000, ticks=12, seeds=[42, 43, 44]),
    ]
    out_path = Path("research/benchmarks/results/p1a_plus_ablation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
