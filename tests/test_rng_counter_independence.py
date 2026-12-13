"""v0.2a acceptance tests: ENG-08 SplitMix64 counter independence, sim_seed guard, O(N) spawn, cooldown, and snapshot round-trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from genesis.config import (
    GeneticsConfig,
    MapConfig,
    PopulationConfig,
    ReproductionConfig,
    SimConfig,
)
from genesis.core.decision import evaluate_agent_decision_v2
from genesis.core.engine import run, step
from genesis.core.genetics import GENE_REPRO_STRATEGY, NUM_GENES
from genesis.core.rng import (
    NUM_RNG_STREAMS,
    PURPOSE_EXPLORE_HEADING,
    PURPOSE_GOMPERTZ,
    agent_normal,
    agent_u64,
    agent_uniform,
    init_rng_streams,
)
from genesis.core.state import (
    ACTION_NONE,
    ACTION_REPRODUCE,
    build_kernel_params,
    compute_state_hash,
    create_initial_state,
    heap_pop_min,
    rebuild_bookkeeping,
)
from genesis.storage import load_snapshot, save_snapshot


def test_sim_seed_non_negative_guard() -> None:
    with pytest.raises(ValueError, match="sim_seed"):
        SimConfig(sim_seed=-1).validate()
    with pytest.raises(ValueError, match="sim_seed"):
        init_rng_streams(-42)
    streams = init_rng_streams(0)
    assert streams.shape == (NUM_RNG_STREAMS, 4)
    assert NUM_RNG_STREAMS == 5


def test_splitmix64_counter_independence_from_other_agents_and_order() -> None:
    """REV-03: Permuting activation order or adding non-interacting agents must NOT shift an agent's RNG draws."""
    cfg = SimConfig(
        sim_seed=12345,
        map=MapConfig(width=32, height=32, mode="preset", preset="uniform_control"),
        population=PopulationConfig(initial_count=0, pool_capacity=16),
    )

    def _run_isolated_scenario(reverse_insert: bool) -> dict[int, tuple[int, int, int, float]]:
        state = create_initial_state(cfg)
        state.food[:, :] = 0.0
        state.k_base[:, :] = 0.0
        state.r_base[:, :] = 0.0
        # Two widely separated agents (distance 16 >> max vision 5): no spatial interaction,
        # both will enter EXPLORE mode (which uses SplitMix64 heading/fallback draws).
        specs = [
            (100, 4, 4),
            (200, 24, 24),
        ]
        if reverse_insert:
            specs = list(reversed(specs))
        slots_by_id: dict[int, int] = {}
        for aid, ax, ay in specs:
            slot, state.n_free = heap_pop_min(state.free_slots, state.n_free)
            state.agent_id[slot] = aid
            state.alive[slot] = True
            state.x[slot] = ax
            state.y[slot] = ay
            state.energy[slot] = 20.0
            state.age[slot] = 10
            state.last_action[slot] = ACTION_NONE
            state.heading[slot] = 2
            state.genome[slot] = np.full(NUM_GENES, 0.5, dtype=np.float64)
            state.repro_cooldown[slot] = 0
            state.temperament[slot] = np.float32(1.0)
            state.lineage_id[slot] = aid
            state.parent_a_id[slot] = -1
            state.parent_b_id[slot] = -1
            state.generation[slot] = 0
            state.birth_tick[slot] = 0
            state.birth_x[slot] = ax
            state.birth_y[slot] = ay
            state.birth_biome[slot] = state.biome_id[ay, ax]
            state.agent_count[ay, ax] += 1
            state.n_alive += 1
            slots_by_id[aid] = slot
        state.next_agent_id = 300
        rebuild_bookkeeping(state)

        # Even under random activation order, isolated agents make identical stochastic choices!
        run(state, 8)
        return {
            aid: (
                int(state.x[s]),
                int(state.y[s]),
                int(state.heading[s]),
                round(float(state.energy[s]), 12),
            )
            for aid, s in slots_by_id.items()
        }

    res_a = _run_isolated_scenario(reverse_insert=False)
    res_b = _run_isolated_scenario(reverse_insert=True)
    assert res_a == res_b

    # Direct counter invariance check for SplitMix64 primitives
    u1 = agent_u64(np.uint64(99), np.uint64(17), np.uint64(42), PURPOSE_GOMPERTZ)
    u2 = agent_u64(np.uint64(99), np.uint64(17), np.uint64(42), PURPOSE_GOMPERTZ)
    u3 = agent_u64(np.uint64(99), np.uint64(17), np.uint64(43), PURPOSE_GOMPERTZ)
    assert u1 == u2
    assert u1 != u3
    v = float(agent_uniform(np.uint64(99), np.uint64(17), np.uint64(42), PURPOSE_EXPLORE_HEADING))
    assert 0.0 <= v < 1.0
    z = float(agent_normal(np.uint64(99), np.uint64(17), np.uint64(42), np.uint64(33), np.uint64(34)))
    assert np.isfinite(z)


def test_p1b_single_draw_and_no_rng_mutation_during_decision() -> None:
    """evaluate_agent_decision_v2 does not mutate global rng_states at all."""
    cfg = SimConfig(sim_seed=42, horizon=20)
    state = create_initial_state(cfg)
    rng_before = state.rng_states.copy()
    p = build_kernel_params(cfg)
    nb_f = np.empty(8, dtype=np.bool_)
    nb_c = np.empty(8, dtype=np.float64)
    fdirs = np.empty(8, dtype=np.int8)
    tdirs = np.empty(8, dtype=np.int8)
    slot = int(state.alive_by_id[0])
    evaluate_agent_decision_v2(
        slot,
        1,
        state.width,
        state.height,
        state.food,
        state.passable,
        state.agent_count,
        state.max_density,
        state.move_cost_mult,
        state.trail,
        state.cell_head,
        state.agent_next,
        state.ped_parent_a,
        state.ped_parent_b,
        state.ped_f,
        state.ibd_nodes,
        state.ibd_phi,
        state.agent_id,
        state.alive,
        state.x,
        state.y,
        state.energy,
        state.age,
        state.heading,
        state.mem_x,
        state.mem_y,
        state.mem_food,
        state.mem_tick,
        state.genome,
        state.repro_cooldown,
        state.temperament,
        state.mate_slot,
        state.n_alive,
        state.cap,
        p,
        False,
        nb_f,
        nb_c,
        fdirs,
        tdirs,
    )
    assert np.array_equal(state.rng_states, rng_before)


def test_repro_cooldown_exact_no_off_by_one() -> None:
    """cd == 0 allows repro on t+1; cd == 1 blocks t+1 and allows t+2 (spec §3.1)."""
    cfg = SimConfig(
        sim_seed=19,
        map=MapConfig(width=16, height=16, mode="preset", preset="uniform_control"),
        genetics=GeneticsConfig(p_mut=0.0, sigma_mut=0.0),
        reproduction=ReproductionConfig(
            mode="asexual",
            e_repro_min=9.0,
            e_repro_span=0.0,
            repro_e_max_cap_frac=1.0,
            cooldown_max=1,
            phi_min=0.35,
            phi_span=0.0,
            e_overhead=3.0,
            temperament_std=0.0,
        ),
        population=PopulationConfig(initial_count=0, pool_capacity=16),
    )
    state = create_initial_state(cfg)
    state.food[:, :] = 0.0
    state.k_base[:, :] = 0.0
    state.r_base[:, :] = 0.0

    # Place 1 mature agent with g_repro=1.0 -> cooldown = round(1.0 * 1 * 1.0) = 1
    slot, state.n_free = heap_pop_min(state.free_slots, state.n_free)
    state.agent_id[slot] = 0
    state.alive[slot] = True
    state.x[slot] = 8
    state.y[slot] = 8
    state.energy[slot] = 30.0
    state.age[slot] = 25
    state.last_action[slot] = ACTION_NONE
    state.heading[slot] = 0
    state.genome[slot] = np.full(NUM_GENES, 0.5, dtype=np.float64)
    state.genome[slot, GENE_REPRO_STRATEGY] = 1.0
    state.repro_cooldown[slot] = 0
    state.temperament[slot] = np.float32(1.0)
    state.lineage_id[slot] = 0
    state.parent_a_id[slot] = -1
    state.parent_b_id[slot] = -1
    state.agent_count[8, 8] = 1
    state.n_alive = 1
    state.next_agent_id = 1
    rebuild_bookkeeping(state)

    # Tick 1: reproduces and gets cooldown == 1 (NOT decremented on the birth tick!)
    st1 = step(state)
    assert st1.births == 1
    assert int(state.last_action[slot]) == ACTION_REPRODUCE
    assert int(state.repro_cooldown[slot]) == 1

    # Give parent ample energy again for tick 2; cooldown == 1 MUST block reproduction on tick 2
    state.energy[slot] = 30.0
    st2 = step(state)
    assert st2.births == 0
    assert int(state.last_action[slot]) != ACTION_REPRODUCE
    assert int(state.repro_cooldown[slot]) == 0

    # Tick 3: cooldown == 0 -> parent reproduces again!
    state.energy[slot] = 30.0
    st3 = step(state)
    assert st3.births == 1
    assert int(state.last_action[slot]) == ACTION_REPRODUCE


def test_o_n_spawn_high_density_and_v2_snapshot_roundtrip(tmp_path: Path) -> None:
    """O(N) spawn fills dense map cleanly without O(N*H*W) slowdown; v2.0 snapshot round-trips bitwise."""
    # Small 12x12 uniform_control map has 144 cells * max_density 6 = 864 slots; spawn 800 agents (>92% full!)
    cfg = SimConfig(
        sim_seed=77,
        horizon=60,
        map=MapConfig(width=12, height=12, mode="preset", preset="uniform_control"),
        population=PopulationConfig(initial_count=800, pool_capacity=2000),
    )
    s1 = create_initial_state(cfg)
    assert s1.n_alive == 800
    assert np.all(s1.agent_count <= s1.max_density)
    assert int(np.sum(s1.agent_count)) == 800

    run(s1, 30)
    snap = tmp_path / "v2a_snap"
    _, _, h_saved = save_snapshot(s1, snap)
    s_loaded = load_snapshot(snap)
    assert compute_state_hash(s_loaded) == h_saved
    assert np.array_equal(s_loaded.genome, s1.genome)
    assert np.array_equal(s_loaded.repro_cooldown, s1.repro_cooldown)
    assert np.array_equal(s_loaded.temperament, s1.temperament)
    assert np.array_equal(s_loaded.parent_a_id, s1.parent_a_id)
    assert np.array_equal(s_loaded.parent_b_id, s1.parent_b_id)

    run(s1, 30)
    run(s_loaded, 30)
    assert compute_state_hash(s1) == compute_state_hash(s_loaded)
