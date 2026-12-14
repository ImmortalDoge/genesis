"""Behavioral & Utility AI tests: B1 migration across arid, B3 MOVE energy guard, non-degeneracy."""

from __future__ import annotations

import numpy as np

from genesis.config import MapConfig, PopulationConfig, SimConfig
from genesis.core.decision import explain_agent_decision
from genesis.core.engine import run, step
from genesis.core.state import (
    ACTION_NONE,
    WorldState,
    compute_state_hash,
    create_initial_state,
    heap_pop_min,
)
from genesis.worldgen.biomes import BIOME_ARID, BIOME_RIVER_OASIS


def _place_single_agent(
    state: WorldState,
    x: int,
    y: int,
    energy: float,
    genome: tuple[float, float, float, float, float, float, float] = (0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
    mem_x: int = -1,
    mem_y: int = -1,
    mem_food: float = 0.0,
    mem_tick: int = -1,
) -> int:
    slot, state.n_free = heap_pop_min(state.free_slots, state.n_free)
    aid = state.next_agent_id
    state.next_agent_id += 1
    state.agent_id[slot] = aid
    state.alive[slot] = True
    state.x[slot] = x
    state.y[slot] = y
    state.energy[slot] = energy
    state.age[slot] = 10
    state.last_action[slot] = ACTION_NONE
    state.heading[slot] = 2
    state.mem_x[slot] = mem_x
    state.mem_y[slot] = mem_y
    state.mem_food[slot] = mem_food
    state.mem_tick[slot] = mem_tick
    state.genome[slot] = np.array(genome, dtype=np.float64)
    state.repro_cooldown[slot] = 0
    state.temperament[slot] = np.float32(1.0)
    state.lineage_id[slot] = aid
    state.parent_a_id[slot] = -1
    state.parent_b_id[slot] = -1
    state.generation[slot] = 0
    state.birth_tick[slot] = 0
    state.birth_x[slot] = x
    state.birth_y[slot] = y
    state.birth_biome[slot] = state.biome_id[y, x]
    state.agent_count[y, x] += 1
    state.n_alive += 1
    state.energy_ledger.cum_external_inflow += energy
    return slot


def test_b1_memory_guides_migration_across_8_cell_arid():
    """B1 test: an agent remembering a rich oasis 8 cells away across arid migrates all the way there."""
    cfg = SimConfig(
        sim_seed=5,
        map=MapConfig(width=32, height=32, preset="uniform_control"),
        population=PopulationConfig(initial_count=0, pool_capacity=16),
    )
    state = create_initial_state(cfg)
    # Build arid strip with zero food and a rich oasis cell at (18, 16), 8 cells east of (10, 16)
    state.biome_id[:, :] = BIOME_ARID
    state.k_base[:, :] = 0.0
    state.r_base[:, :] = 0.0
    state.food[:, :] = 0.0
    state.move_cost_mult[:, :] = 1.2
    state.max_density[:, :] = 3

    state.biome_id[16, 18] = BIOME_RIVER_OASIS
    state.k_base[16, 18] = 12.0
    state.r_base[16, 18] = 0.30
    state.food[16, 18] = 12.0
    state.move_cost_mult[16, 18] = 1.0
    state.max_density[16, 18] = 12

    slot = _place_single_agent(
        state,
        x=10,
        y=16,
        energy=22.0,
        genome=(0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
        mem_x=18,
        mem_y=16,
        mem_food=12.0,
        mem_tick=0,
    )

    reached = False
    for _ in range(12):
        step(state)
        assert state.alive[slot]
        if int(state.x[slot]) == 18 and int(state.y[slot]) == 16:
            reached = True
            break

    assert reached, f"Agent failed to reach remembered oasis (18,16); ended at ({state.x[slot]}, {state.y[slot]})"


def test_b3_move_never_produces_negative_energy():
    """B3 test: agent with energy < move_cost(dest) cannot MOVE and energy never goes negative."""
    cfg = SimConfig(
        sim_seed=7,
        map=MapConfig(width=16, height=16, preset="uniform_control"),
        population=PopulationConfig(initial_count=0, pool_capacity=16),
    )
    state = create_initial_state(cfg)
    state.food[:, :] = 0.0
    state.food[8, 9] = 12.0  # enticing rich neighbor right next door

    # Give agent energy = 0.75: enough to survive metabolism (~0.452) leaving ~0.298,
    # which is LESS than move_cost (~1.05). It MUST NOT choose MOVE!
    slot = _place_single_agent(
        state,
        x=8,
        y=8,
        energy=0.75,
        genome=(0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
    )

    step(state)
    assert state.alive[slot]
    assert state.energy[slot] >= 0.0
    assert int(state.x[slot]) == 8 and int(state.y[slot]) == 8


def test_explain_agent_decision_is_read_only():
    cfg = SimConfig(sim_seed=11)
    state = create_initial_state(cfg)
    run(state, 5)
    h_before = compute_state_hash(state)
    alive_slot = int(np.flatnonzero(state.alive)[0])
    info = explain_agent_decision(state, alive_slot)
    assert info["action"] in ("FORAGE", "MOVE", "REPRODUCE", "REST")
    assert compute_state_hash(state) == h_before


def test_utility_ai_non_degeneracy_and_no_jitter():
    """No single action dominates > 60% and REST < 30% on two_oases without shock."""
    cfg = SimConfig(sim_seed=3, horizon=200)
    state = create_initial_state(cfg)
    hist = run(state, 200)

    tot_forage = sum(h.act_forage for h in hist)
    tot_move = sum(h.act_move for h in hist)
    tot_repro = sum(h.act_reproduce for h in hist)
    tot_rest = sum(h.act_rest for h in hist)
    total = tot_forage + tot_move + tot_repro + tot_rest
    assert total > 0

    shares = {
        "FORAGE": tot_forage / total,
        "MOVE": tot_move / total,
        "REPRODUCE": tot_repro / total,
        "REST": tot_rest / total,
    }
    assert max(shares.values()) < 0.60, f"Action degeneration detected: {shares}"
    assert shares["REST"] < 0.30, f"REST share too high: {shares}"
    assert shares["MOVE"] > 0.05 and shares["FORAGE"] > 0.15
