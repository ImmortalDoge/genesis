"""Phase-by-phase microsecond profiler of unmodified Genesis v0.1a.2 core (`src/genesis/`)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from genesis.core.chronicle import Chronicle
from genesis.core.engine import (
    _get_alive_sorted_by_id,
    _step_agents_kernel,
    _step_aging_and_metabolism_kernel,
    run,
)
from genesis.core.environment import step_environment_kernel
from genesis.core.rng import RNG_ORDER, rng_shuffle_int32
from genesis.core.state import TickStats, create_initial_state
from genesis.events import EventEngine
from genesis.storage import extract_metrics_row
from research.prototypes.common import make_scaled_spec


def profile_scale(n_agents: int, ticks: int = 40) -> dict[str, Any]:
    spec = make_scaled_spec(n_agents, sim_seed=42, collect_stats=True)
    cfg = spec.to_sim_config(horizon=ticks)

    # Warmup Numba kernels once
    warm = create_initial_state(make_scaled_spec(100, sim_seed=1).to_sim_config(horizon=3))
    run(warm, 2)

    state = create_initial_state(cfg)
    ev_engine = EventEngine(cfg.events, state.width, state.height)
    chron = Chronicle(window=cfg.chronicle_window, drop_frac=cfg.chronicle_drop_frac)
    chron.initialize(state)

    t_events = 0.0
    t_env = 0.0
    t_sort1 = 0.0
    t_aging = 0.0
    t_sort2_shuf = 0.0
    t_agents = 0.0
    t_stats_basic = 0.0
    t_chronicle = 0.0
    t_metrics_row = 0.0

    g = cfg.genetics
    lc = cfg.lifecycle
    dec = cfg.decision

    for _ in range(ticks):
        state.tick += 1

        t0 = time.perf_counter()
        m_r_map, m_k_map, shock_loss, started_ev, ended_ev = ev_engine.apply_for_tick(state)
        t1 = time.perf_counter()
        t_events += t1 - t0

        regen_total, cap_clip_loss = step_environment_kernel(
            state.food, state.k_base, state.r_base, state.passable,
            m_r_map, m_k_map, state.k_eff, state.r_eff, state.tick,
            cfg.season.amplitude, cfg.season.period, cfg.season.s_min, cfg.season.epsilon,
        )
        t2 = time.perf_counter()
        t_env += t2 - t1

        sorted_alive = _get_alive_sorted_by_id(state)
        t3 = time.perf_counter()
        t_sort1 += t3 - t2

        (
            state.n_free, state.n_alive, deaths_starv, deaths_age,
            death_age_sum, metabolism_burn, death_loss,
        ) = _step_aging_and_metabolism_kernel(
            state.alive, state.x, state.y, state.energy, state.age, state.last_action,
            state.genome, state.agent_count, state.free_slots, state.n_free, state.n_alive,
            state.rng_states, g.m0, g.c_v, g.c_s, g.r_min, g.r_span, g.e_max_min, g.e_max_span,
            g.rest_discount, lc.senescence_age, lc.hard_max_age, lc.gompertz_b, lc.gompertz_gamma,
            lc.metabolism_enabled, sorted_alive, sorted_alive.size,
        )
        t4 = time.perf_counter()
        t_aging += t4 - t3

        order = _get_alive_sorted_by_id(state)
        if cfg.activation_order == "random" and order.size > 1:
            rng_shuffle_int32(state.rng_states, RNG_ORDER, order, order.size)
        t5 = time.perf_counter()
        t_sort2_shuf += t5 - t4

        (
            state.n_free, state.n_alive, state.next_agent_id, births,
            act_forage, act_move, act_reproduce, act_rest,
            harvested_food, harvested_energy, assimilation_loss, move_burn,
            repro_overhead, pool_full_hit,
        ) = _step_agents_kernel(
            order, order.size, state.tick, state.width, state.height, state.biome_id,
            state.food, state.passable, state.agent_count, state.max_density, state.move_cost_mult,
            state.agent_id, state.alive, state.x, state.y, state.energy, state.age,
            state.last_action, state.heading, state.mem_x, state.mem_y, state.mem_food, state.mem_tick,
            state.genome, state.lineage_id, state.parent_id, state.generation, state.birth_tick,
            state.birth_x, state.birth_y, state.birth_biome, state.free_slots, state.n_free,
            state.n_alive, state.next_agent_id, state.rng_states,
            g.r_min, g.r_span, g.e_max_min, g.e_max_span, g.move_base_max, g.move_base_span,
            g.harvest_max, g.harvest_span, g.conv_eff, g.p_mut, g.sigma_mut,
            lc.maturity_age, lc.e_repro_threshold, lc.phi_child, lc.e_overhead, lc.metabolism_enabled,
            dec.h_plan, dec.k_patch, dec.e_ref, dec.w_f, dec.w_m, dec.w_r, dec.w_rest,
            dec.w_crowd, dec.w_dist, dec.margin, dec.u_explore_max, dec.p_straight,
            dec.lambda_mem, dec.f_mem_min,
        )
        state.food_ledger.record_tick(regen_total, harvested_food, cap_clip_loss, shock_loss)
        state.energy_ledger.record_tick(
            harvested_energy, assimilation_loss, 0.0, metabolism_burn, move_burn, repro_overhead, death_loss
        )
        t6 = time.perf_counter()
        t_agents += t6 - t5

        total_food = state.total_food()
        if state.n_alive > 0:
            am = state.alive
            total_energy = float(np.sum(state.energy[am]))
            mean_energy = total_energy / state.n_alive
            mean_age = float(np.mean(state.age[am]))
            mean_generation = float(np.mean(state.generation[am]))
            active_lineages = int(np.unique(state.lineage_id[am]).size)
        else:
            total_energy = mean_energy = mean_age = mean_generation = 0.0
            active_lineages = 0
        stats = TickStats(
            tick=state.tick, n_alive=state.n_alive, births=births,
            deaths_starvation=deaths_starv, deaths_age=deaths_age,
            act_forage=act_forage, act_move=act_move, act_reproduce=act_reproduce, act_rest=act_rest,
            total_food=total_food, total_energy=total_energy, mean_energy=mean_energy,
            mean_age=mean_age, mean_generation=mean_generation, death_age_sum=death_age_sum,
            active_lineages=active_lineages, pool_full_hit=pool_full_hit,
        )
        t7 = time.perf_counter()
        t_stats_basic += t7 - t6

        chron.update(state, stats, started_ev, ended_ev)
        t8 = time.perf_counter()
        t_chronicle += t8 - t7

        _ = extract_metrics_row(state, stats)
        t9 = time.perf_counter()
        t_metrics_row += t9 - t8

    tot = t_events + t_env + t_sort1 + t_aging + t_sort2_shuf + t_agents + t_stats_basic + t_chronicle + t_metrics_row
    phases = {
        "1_events_alloc_ms": round(1000.0 * t_events / ticks, 4),
        "2_env_njit_ms": round(1000.0 * t_env / ticks, 4),
        "3_id_sort_pre_ms": round(1000.0 * t_sort1 / ticks, 4),
        "4_aging_njit_ms": round(1000.0 * t_aging / ticks, 4),
        "5_id_sort_shuffle_ms": round(1000.0 * t_sort2_shuf / ticks, 4),
        "6_agents_njit_ms": round(1000.0 * t_agents / ticks, 4),
        "7_python_stats_unique_ms": round(1000.0 * t_stats_basic / ticks, 4),
        "8_chronicle_unique_ms": round(1000.0 * t_chronicle / ticks, 4),
        "9_metrics_row_ms": round(1000.0 * t_metrics_row / ticks, 4),
    }
    python_overhead = t_events + t_sort1 + t_sort2_shuf + t_stats_basic + t_chronicle + t_metrics_row
    return {
        "n_agents": n_agents,
        "map_shape": [state.height, state.width],
        "pool_capacity": state.cap,
        "ticks": ticks,
        "total_tick_ms": round(1000.0 * tot / ticks, 4),
        "python_overhead_share_pct": round(100.0 * python_overhead / tot, 2),
        "njit_compute_share_pct": round(100.0 * (tot - python_overhead) / tot, 2),
        "phases_ms_per_tick": phases,
        "phases_share_pct": {k.replace("_ms", "_pct"): round(100.0 * (v / (1000.0 * tot / ticks)), 2) for k, v in phases.items()},
    }


def main() -> None:
    results = [
        profile_scale(100, ticks=80),
        profile_scale(1_000, ticks=60),
        profile_scale(10_000, ticks=30),
        profile_scale(100_000, ticks=12),
    ]
    out_path = Path("research/benchmarks/results/core_v01a2_profile.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
