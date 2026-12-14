"""v0.2c acceptance tests: conservative G1 trail Laplacian, mass conservation, anti-ant-mill, road discount."""

from __future__ import annotations

import math

import numpy as np

from genesis.config import (
    AgingConfig,
    GeneticsConfig,
    GeometryConfig,
    KinAltruismConfig,
    MapConfig,
    PheromoneConfig,
    PopulationConfig,
    ProceduralMapConfig,
    ReproductionConfig,
    SimConfig,
)
from genesis.core.decision import explain_agent_decision, road_mult_from_trail
from genesis.core.engine import step
from genesis.core.environment import step_trail_kernel
from genesis.core.genetics import GENE_MOBILITY, GENE_SOCIALITY, NUM_GENES
from genesis.core.state import (
    ACTION_NONE,
    build_kernel_params,
    create_initial_state,
    heap_pop_min,
    rebuild_bookkeeping,
)
from genesis.worldgen.biomes import BIOME_PLAINS, BIOME_WATER
from genesis.worldgen.generator import generate_map


def test_trail_exact_mass_conservation_and_no_corner_diffusion_and_1cell_island() -> None:
    """Exact mass conservation (rtol=1e-12) at evap=0 on procedural coast/barriers, no corner leak, no NaN on 1-cell land."""
    # 1. Procedural map with coasts, islands, and barriers
    m = generate_map(
        MapConfig(
            width=48,
            height=48,
            mode="procedural",
            map_seed=101,
            procedural=ProceduralMapConfig(world_archetype="isolated_island"),
        ),
        initial_count=100,
        no_corner_cutting=True,
    )
    h, w = m.passable.shape
    rng = np.random.default_rng(7)
    trail = np.where(m.passable, rng.uniform(0.0, 5.0, size=(h, w)), 0.0)
    tmp = np.zeros_like(trail)
    mass0 = float(np.sum(trail))
    assert mass0 > 0.0

    for _ in range(50):
        step_trail_kernel(trail, tmp, m.passable, 0.0, 0.25, 10.0, True)
        assert not np.isnan(trail).any()
        assert np.all(trail >= 0.0) and np.all(trail <= 10.0)
        assert np.all(trail[~m.passable] == 0.0)
        assert math.isclose(float(np.sum(trail)), mass0, rel_tol=1e-12, abs_tol=1e-10)

    # 2. Diagonal corner strait (W, L / L, W) + isolated 1-cell land: zero leak, zero NaN!
    passable = np.zeros((7, 7), dtype=np.bool_)
    passable[2, 2] = True
    passable[3, 3] = True  # touches (2,2) only diagonally through water (2,3) and (3,2)!
    passable[5, 5] = True  # completely isolated 1-cell island!

    t2 = np.zeros((7, 7), dtype=np.float64)
    t2[2, 2] = 8.0
    t2[5, 5] = 4.0
    tmp2 = np.zeros_like(t2)
    for _ in range(20):
        step_trail_kernel(t2, tmp2, passable, 0.0, 0.30, 10.0, True)
    assert not np.isnan(t2).any()
    assert t2[3, 3] == 0.0, "Pheromone leaked diagonally across water corner!"
    assert math.isclose(t2[2, 2], 8.0, abs_tol=1e-12)
    assert math.isclose(t2[5, 5], 4.0, abs_tol=1e-12)


def test_anti_ant_mill_no_ping_pong_on_empty_max_trail_cells() -> None:
    """Fast agent (mobility=1.0, sociality=1.0) on two empty T=T_max cells must NOT choose directed MOVE ping-pong."""
    cfg = SimConfig(
        sim_seed=5,
        geometry=GeometryConfig(mode="octile_sqrt2", no_corner_cutting=True),
        map=MapConfig(width=8, height=8, preset="uniform_control"),
        genetics=GeneticsConfig(inbreeding_effect_mode="off"),
        pheromones=PheromoneConfig(enabled=True),
        kin_altruism=KinAltruismConfig(enabled=False),
        aging=AgingConfig(mode="gompertz_1phase"),
        reproduction=ReproductionConfig(mode="asexual"),
        population=PopulationConfig(initial_count=0, pool_capacity=16),
    )
    state = create_initial_state(cfg)
    state.biome_id[:, :] = BIOME_WATER
    state.passable[:, :] = False
    state.max_density[:, :] = 0
    state.food[:, :] = 0.0
    state.k_base[:, :] = 0.0
    state.r_base[:, :] = 0.0

    # Two adjacent empty land cells both saturated with T = T_max = 10.0
    for y, x in ((3, 3), (3, 4)):
        state.biome_id[y, x] = BIOME_PLAINS
        state.passable[y, x] = True
        state.max_density[y, x] = 6
        state.move_cost_mult[y, x] = 1.0
        state.trail[y, x] = 10.0

    slot, state.n_free = heap_pop_min(state.free_slots, state.n_free)
    state.agent_id[slot] = 0
    state.alive[slot] = True
    state.x[slot] = 3
    state.y[slot] = 3
    state.energy[slot] = 28.0  # nearly full tank -> EXPLORE utility is negative/low, only directed MOVE could ping-pong
    state.age[slot] = 30
    state.last_action[slot] = ACTION_NONE
    state.heading[slot] = 2
    state.genome[slot] = np.full(NUM_GENES, 0.5, dtype=np.float64)
    state.genome[slot, GENE_MOBILITY] = 1.0  # cheapest move_base = 0.5
    state.genome[slot, GENE_SOCIALITY] = 1.0  # max trail weight
    state.lineage_id[slot] = 0
    state.agent_count[3, 3] = 1
    state.n_alive = 1
    state.next_agent_id = 1
    rebuild_bookkeeping(state)

    info = explain_agent_decision(state, slot)
    # Because f_val == 0 -> delta_score_trail == 0 -> empty neighbor NEVER beats score_c0 + margin!
    assert info["action"] != "MOVE", f"Ant-mill ping-pong detected on empty max-trail cell: {info}"


def test_road_discount_reduces_move_burn_and_explore_does_not_deposit_trail() -> None:
    """Road discount reduces actual move_burn by 1 - road_discount * T/(T+k_road); EXPLORE leaves 0 trail."""
    cfg = SimConfig(
        sim_seed=9,
        map=MapConfig(width=16, height=16, preset="uniform_control"),
        genetics=GeneticsConfig(inbreeding_effect_mode="off"),
        pheromones=PheromoneConfig(enabled=True, evap_rate=0.0, diff_rate=0.0, road_discount=0.15, k_road=3.0),
        kin_altruism=KinAltruismConfig(enabled=False),
        aging=AgingConfig(mode="gompertz_1phase"),
        reproduction=ReproductionConfig(mode="asexual"),
        population=PopulationConfig(initial_count=0, pool_capacity=16),
    )
    p = build_kernel_params(cfg)
    assert math.isclose(road_mult_from_trail(0.0, p), 1.0, rel_tol=1e-12)
    assert math.isclose(road_mult_from_trail(3.0, p), 1.0 - 0.15 * 0.5, rel_tol=1e-12)
    assert road_mult_from_trail(10.0, p) > 1.0 - 0.15

    # Compare move_burn on trail=0 vs trail=10.0 for identical 1-step move to rich cell (9, 8)
    burns = []
    for t_init in (0.0, 10.0):
        st = create_initial_state(cfg)
        st.food[:, :] = 0.0
        st.k_base[:, :] = 0.0
        st.r_base[:, :] = 0.0
        st.k_base[8, 9] = 12.0
        st.food[8, 9] = 12.0
        st.trail[8, 9] = t_init
        slot, st.n_free = heap_pop_min(st.free_slots, st.n_free)
        st.agent_id[slot] = 0
        st.alive[slot] = True
        st.x[slot] = 8
        st.y[slot] = 8
        st.energy[slot] = 20.0
        st.age[slot] = 10  # juvenile so it does not choose REPRODUCE over MOVE
        st.heading[slot] = 2
        st.genome[slot] = np.full(NUM_GENES, 0.5, dtype=np.float64)
        st.lineage_id[slot] = 0
        st.agent_count[8, 8] = 1
        st.n_alive = 1
        st.next_agent_id = 1
        rebuild_bookkeeping(st)
        res = step(st)
        assert res.act_move == 1
        assert int(st.x[slot]) == 9 and int(st.y[slot]) == 8
        burns.append(st.energy_ledger.tick_move_burn)
        # Rich directed move DOES deposit q_move
        assert st.trail[8, 9] >= t_init

    expected_ratio = 1.0 - 0.15 * (10.0 / 13.0)
    assert math.isclose(burns[1] / burns[0], expected_ratio, rel_tol=1e-9)

    # EXPLORE on completely empty map deposits ZERO trail
    st_ex = create_initial_state(cfg)
    st_ex.food[:, :] = 0.0
    st_ex.k_base[:, :] = 0.0
    st_ex.r_base[:, :] = 0.0
    slot, st_ex.n_free = heap_pop_min(st_ex.free_slots, st_ex.n_free)
    st_ex.agent_id[slot] = 0
    st_ex.alive[slot] = True
    st_ex.x[slot] = 8
    st_ex.y[slot] = 8
    st_ex.energy[slot] = 8.0  # hungry -> chooses EXPLORE
    st_ex.age[slot] = 30
    st_ex.heading[slot] = 2
    st_ex.genome[slot] = np.full(NUM_GENES, 0.5, dtype=np.float64)
    st_ex.lineage_id[slot] = 0
    st_ex.agent_count[8, 8] = 1
    st_ex.n_alive = 1
    st_ex.next_agent_id = 1
    rebuild_bookkeeping(st_ex)
    res_ex = step(st_ex)
    assert res_ex.act_move == 1
    assert float(np.sum(st_ex.trail)) == 0.0


def test_zero_effect_pheromones_matches_disabled_bitwise() -> None:
    """Regression test (P1-2): pheromones.enabled=True with zero deposits/weights is bitwise identical to disabled."""
    from genesis.core.engine import run
    from genesis.core.state import compute_state_hash

    cfg_off = SimConfig(
        sim_seed=3,
        horizon=120,
        map=MapConfig(width=32, height=32, mode="preset", preset="uniform_control"),
        pheromones=PheromoneConfig(enabled=False),
        population=PopulationConfig(initial_count=80, pool_capacity=2000),
    )
    cfg_zero = SimConfig(
        sim_seed=3,
        horizon=120,
        map=MapConfig(width=32, height=32, mode="preset", preset="uniform_control"),
        pheromones=PheromoneConfig(
            enabled=True,
            q_forage=0.0,
            q_move=0.0,
            w_trail=0.0,
            beta_trail=0.0,
            road_discount=0.0,
        ),
        population=PopulationConfig(initial_count=80, pool_capacity=2000),
    )
    s_off = create_initial_state(cfg_off)
    s_zero = create_initial_state(cfg_zero)
    run(s_off, 120)
    run(s_zero, 120)
    assert compute_state_hash(s_off) == compute_state_hash(s_zero)
