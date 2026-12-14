"""ENG-07 pre-tick Utility AI logging accuracy, terminal deaths, fallback, and tracking modes."""

from __future__ import annotations

import math

import numpy as np

from genesis.config import (
    LifecycleConfig,
    MapConfig,
    PopulationConfig,
    ProceduralMapConfig,
    ReproductionConfig,
    SimConfig,
)
from genesis.core.decision import explain_agent_decision
from genesis.core.decision_log import (
    ACTION_DEAD,
    FLAG_MOVE_OK,
    FLAG_REPRO_OK,
    OUTCOME_DIED_AGE,
    OUTCOME_DIED_STARVATION,
    OUTCOME_REPRO_FALLBACK_REST,
    DecisionTracker,
)
from genesis.core.engine import run, step
from genesis.core.state import (
    ACTION_NONE,
    WorldState,
    create_initial_state,
    heap_pop_min,
    rebuild_bookkeeping,
)
from genesis.worldgen.biomes import BIOME_ARID, BIOME_RIVER_OASIS


def _place_agent(
    state: WorldState,
    x: int,
    y: int,
    energy: float,
    genome: tuple[float, float, float, float, float, float, float] = (0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
    *,
    age: int = 10,
    heading: int = 2,
    mem_x: int = -1,
    mem_y: int = -1,
    mem_food: float = 0.0,
    mem_tick: int = -1,
) -> tuple[int, int]:
    slot, state.n_free = heap_pop_min(state.free_slots, state.n_free)
    aid = state.next_agent_id
    state.next_agent_id += 1
    state.agent_id[slot] = aid
    state.alive[slot] = True
    state.x[slot] = x
    state.y[slot] = y
    state.energy[slot] = energy
    state.age[slot] = age
    state.last_action[slot] = ACTION_NONE
    state.heading[slot] = heading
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
    state.birth_tick[slot] = state.tick
    state.birth_x[slot] = x
    state.birth_y[slot] = y
    state.birth_biome[slot] = state.biome_id[y, x]
    state.agent_count[y, x] += 1
    state.n_alive += 1
    state.energy_ledger.cum_external_inflow += energy
    rebuild_bookkeeping(state)
    return slot, aid


def test_eng07_captures_true_pre_tick_state_where_post_tick_explain_diverges() -> None:
    """Two agents on the same cell (order='id'): A eats the cell's food before B's turn.

    ENG-07 must log:
      - A's pre-tick food_c0 (~1.0) & positive u_forage (action=FORAGE), whereas post-tick explain sees food=0!
      - B's pre-tick food_c0 (~0.0 after A harvested) & infeasible u_forage (NaN).
    """
    cfg = SimConfig(
        sim_seed=3,
        activation_order="id",
        map=MapConfig(width=16, height=16, preset="uniform_control"),
        population=PopulationConfig(initial_count=0, pool_capacity=16),
    )
    state = create_initial_state(cfg)
    state.k_base[:, :] = 0.0
    state.r_base[:, :] = 0.0
    state.food[:, :] = 0.0
    state.k_base[8, 8] = 1.0
    state.food[8, 8] = 1.0  # Enough for agent A (harvest_rate=2.3) to deplete completely

    slot_a, aid_a = _place_agent(state, x=8, y=8, energy=15.0)
    slot_b, aid_b = _place_agent(state, x=8, y=8, energy=15.0)

    tracker = DecisionTracker(tracked_ids=[aid_a, aid_b], mode_label="ids")
    step(state, decision_tracker=tracker)

    recs = {r["agent_id"]: r for r in tracker.last_tick_records()}
    assert set(recs.keys()) == {aid_a, aid_b}

    ra = recs[aid_a]
    rb = recs[aid_b]
    assert ra["order_index"] == 0
    assert rb["order_index"] == 1
    # Agent A saw food=1.0 and chose FORAGE
    assert ra["food_c0"] == 1.0
    assert ra["others_c0"] == 1
    assert ra["chosen_action"] == "FORAGE"
    assert ra["outcome"] == "FORAGE"
    assert math.isfinite(ra["u_forage"]) and ra["u_forage"] > 0.0

    # Agent B saw food=0.0 AFTER A ate it!
    assert rb["food_c0"] == 0.0
    assert math.isnan(rb["u_forage"])
    assert rb["chosen_action"] != "FORAGE"

    # Post-tick explain_agent_decision on A now sees food=0 and diverges from A's real decision!
    post_a = explain_agent_decision(state, slot_a)
    assert post_a["action"] != ra["chosen_action"]


def test_eng07_move_reasons_visible_memory_explore_and_b3_guard() -> None:
    """Verify visible_target, memory_target, explore_heading/random, and B3 low-energy move guard."""
    # 1. Memory target (B1 arid migration)
    cfg = SimConfig(
        sim_seed=5,
        map=MapConfig(width=32, height=32, preset="uniform_control"),
        population=PopulationConfig(initial_count=0, pool_capacity=16),
    )
    state = create_initial_state(cfg)
    state.biome_id[:, :] = BIOME_ARID
    state.k_base[:, :] = 0.0
    state.r_base[:, :] = 0.0
    state.food[:, :] = 0.0
    state.move_cost_mult[:, :] = 1.2
    state.max_density[:, :] = 3
    state.biome_id[16, 18] = BIOME_RIVER_OASIS
    state.k_base[16, 18] = 12.0
    state.food[16, 18] = 12.0
    state.move_cost_mult[16, 18] = 1.0
    state.max_density[16, 18] = 12

    _, aid = _place_agent(
        state,
        x=10,
        y=16,
        energy=22.0,
        mem_x=18,
        mem_y=16,
        mem_food=12.0,
        mem_tick=0,
    )
    tracker = DecisionTracker(tracked_ids=[aid], mode_label="ids")
    step(state, decision_tracker=tracker)
    r = tracker.last_tick_records()[0]
    assert r["chosen_action"] == "MOVE"
    assert r["move_reason"] == "memory_target"
    assert (r["target_x"], r["target_y"]) == (18, 16)
    assert (r["mem_x"], r["mem_y"]) == (18, 16)
    assert r["v_mem"] > 10.0

    # 2. Visible target (rich neighbor 2 cells away)
    state2 = create_initial_state(cfg)
    state2.k_base[:, :] = 0.0
    state2.r_base[:, :] = 0.0
    state2.food[:, :] = 0.0
    state2.k_base[10, 12] = 12.0
    state2.food[10, 12] = 12.0
    _, aid2 = _place_agent(state2, x=10, y=10, energy=18.0)
    tr2 = DecisionTracker(tracked_ids=[aid2], mode_label="ids")
    step(state2, decision_tracker=tr2)
    r2 = tr2.last_tick_records()[0]
    assert r2["chosen_action"] == "MOVE"
    assert r2["move_reason"] == "visible_target"
    assert (r2["target_x"], r2["target_y"]) == (12, 10)

    # 3. Explore heading vs explore random on empty map
    state3 = create_initial_state(cfg)
    state3.k_base[:, :] = 0.0
    state3.r_base[:, :] = 0.0
    state3.food[:, :] = 0.0
    _, aid3 = _place_agent(state3, x=10, y=10, energy=12.0, heading=2)
    _, aid4 = _place_agent(state3, x=20, y=20, energy=12.0, heading=-1)
    tr3 = DecisionTracker(tracked_ids=[aid3, aid4], mode_label="ids")
    step(state3, decision_tracker=tr3)
    by_id = {x["agent_id"]: x for x in tr3.last_tick_records()}
    assert by_id[aid3]["move_reason"] == "explore_heading"
    assert by_id[aid4]["move_reason"] == "explore_random"
    assert math.isnan(by_id[aid3]["best_target_score"]) or by_id[aid3]["best_target_score"] <= by_id[aid3]["score_c0"] + 0.01

    # 4. B3 guard: energy < move_cost -> MOVE infeasible (NaN + FLAG_MOVE_OK unset)
    state4 = create_initial_state(cfg)
    state4.k_base[:, :] = 0.0
    state4.r_base[:, :] = 0.0
    state4.food[:, :] = 0.0
    state4.food[8, 9] = 12.0
    _, aid5 = _place_agent(state4, x=8, y=8, energy=0.75)
    tr4 = DecisionTracker(tracked_ids=[aid5], mode_label="ids")
    step(state4, decision_tracker=tr4)
    r5 = tr4.last_tick_records()[0]
    assert math.isnan(r5["u_move"])
    assert (r5["flags"] & FLAG_MOVE_OK) == 0
    assert r5["chosen_action"] == "REST"


def test_eng07_terminal_deaths_and_repro_fallback() -> None:
    """Verify phase-3 DIED_STARVATION, DIED_AGE (clean NaN, flags=0), and REPRO_FALLBACK_REST."""
    cfg = SimConfig(
        sim_seed=9,
        map=MapConfig(width=16, height=16, preset="uniform_control"),
        population=PopulationConfig(initial_count=0, pool_capacity=16),
    )
    state = create_initial_state(cfg)
    state.k_base[:, :] = 0.0
    state.r_base[:, :] = 0.0
    state.food[:, :] = 0.0

    _, aid_starv = _place_agent(state, x=4, y=4, energy=0.10, age=10)
    _, aid_old = _place_agent(
        state, x=10, y=10, energy=20.0, age=cfg.lifecycle.hard_max_age - 1
    )  # age becomes hard_max_age

    tracker = DecisionTracker(tracked_ids=[aid_starv, aid_old], mode_label="ids")
    step(state, decision_tracker=tracker)

    recs = {r["agent_id"]: r for r in tracker.last_tick_records()}
    for aid, expected_oc in ((aid_starv, OUTCOME_DIED_STARVATION), (aid_old, OUTCOME_DIED_AGE)):
        r = recs[aid]
        assert r["order_index"] == -1
        assert r["chosen_action_code"] == ACTION_DEAD
        assert r["outcome_code"] == expected_oc
        assert r["flags"] == 0
        assert math.isnan(r["score_c0"])
        assert math.isnan(r["u_forage"])
        assert math.isnan(r["u_move"])
        assert math.isnan(r["u_reproduce"])
        assert math.isnan(r["u_rest"])
        assert r["energy"] > 0.0  # Energy captured immediately before zeroing

    # REPRO_FALLBACK_REST when metabolism_enabled=False (asexual single-agent scenario)
    cfg_fb = SimConfig(
        sim_seed=9,
        map=MapConfig(width=16, height=16, preset="uniform_control"),
        population=PopulationConfig(initial_count=0, pool_capacity=16),
        lifecycle=LifecycleConfig(metabolism_enabled=False),
        reproduction=ReproductionConfig(mode="asexual"),
    )
    st_fb = create_initial_state(cfg_fb)
    st_fb.k_base[:, :] = 0.0
    st_fb.r_base[:, :] = 0.0
    st_fb.food[:, :] = 0.0
    _, aid_fb = _place_agent(st_fb, x=8, y=8, energy=28.0, age=30)
    tr_fb = DecisionTracker(tracked_ids=[aid_fb], mode_label="ids")
    step(st_fb, decision_tracker=tr_fb)
    rfb = tr_fb.last_tick_records()[0]
    assert rfb["chosen_action"] == "REPRODUCE"
    assert rfb["outcome_code"] == OUTCOME_REPRO_FALLBACK_REST
    assert (rfb["flags"] & FLAG_REPRO_OK) != 0


def test_eng07_stratified_island_sample_priority_and_descendants_fairness() -> None:
    """Verify stratified sample:K covers island+mainland, priority order, and descendants tracking over 250 ticks."""
    cfg = SimConfig(
        sim_seed=4,
        horizon=250,
        map=MapConfig(
            mode="procedural",
            map_seed=42,
            width=64,
            height=64,
            procedural=ProceduralMapConfig(world_archetype="isolated_island"),
        ),
    )
    state = create_initial_state(cfg)

    # Stratified sample:12 must include at least 1 island agent (component_id > 1) and 1 mainland agent
    tr_auto = DecisionTracker.from_cli_and_config(
        config_tracked_ids=[],
        record_replay=True,
        cli_track_auto="sample:12",
        track_descendants=True,
        max_tracked=24,
    )
    assert tr_auto is not None
    tr_auto.initialize_from_state(state)
    assert len(tr_auto.active_tracked_ids) == 12

    id_to_comp = {
        int(state.agent_id[int(s)]): int(state.component_id[int(state.y[int(s)]), int(state.x[int(s)])])
        for s in state.alive_by_id[: state.n_alive]
    }
    sampled_comps = {id_to_comp[int(aid)] for aid in tr_auto.active_tracked_ids}
    assert 1 in sampled_comps
    assert any(c > 1 for c in sampled_comps), f"Island component missing from stratified sample: {sampled_comps}"

    # Run 250 ticks with --track-descendants & max_tracked=24: live tracked count stays <= 24 and never starves to 0
    run(state, 250, decision_tracker=tr_auto)
    assert len(tr_auto.active_tracked_ids) <= 24
    assert len(tr_auto.active_tracked_ids) > 0
    assert len(tr_auto.ever_tracked_ids) > 12  # Descendants were enrolled!

    # Priority order checks
    tr_none = DecisionTracker.from_cli_and_config(
        config_tracked_ids=[], record_replay=True, cli_track_auto="none"
    )
    assert tr_none is None

    tr_cfg = DecisionTracker.from_cli_and_config(
        config_tracked_ids=[3, 7], record_replay=True, cli_track_agents=[7, 11], cli_track_auto="none"
    )
    assert tr_cfg is not None
    assert list(tr_cfg.active_tracked_ids) == [3, 7, 11]

    tr_all = DecisionTracker.from_cli_and_config(
        config_tracked_ids=[3], record_replay=False, track_all=True
    )
    assert tr_all is not None and tr_all.track_all
