"""v0.2c acceptance tests: ACTION_SHARE (Hamilton's rule & share_loss ledger), grandmother effect, and 3-phase aging."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from genesis.config import (
    AgingConfig,
    GeneticsConfig,
    GeometryConfig,
    KinAltruismConfig,
    LifecycleConfig,
    MapConfig,
    PheromoneConfig,
    PopulationConfig,
    ReproductionConfig,
    SimConfig,
)
from genesis.core.decision import explain_agent_decision, harvest_mult_from_age
from genesis.core.engine import run, step
from genesis.core.genetics import GENE_MOBILITY, GENE_SOCIALITY, GENE_STORAGE, NUM_GENES
from genesis.core.state import (
    ACTION_NONE,
    ACTION_SHARE,
    WorldState,
    build_kernel_params,
    create_initial_state,
    heap_pop_min,
    rebuild_bookkeeping,
)
from genesis.worldgen.biomes import BIOME_PLAINS, BIOME_WATER


def _add_agent(
    state: WorldState,
    aid: int,
    x: int,
    y: int,
    energy: float,
    age: int,
    *,
    g_storage: float = 0.375,  # E_max = 10 + 40*0.375 = 25.0
    g_sociality: float = 0.5,
    pa: int = -1,
    pb: int = -1,
) -> int:
    slot, state.n_free = heap_pop_min(state.free_slots, state.n_free)
    state.agent_id[slot] = aid
    state.alive[slot] = True
    state.x[slot] = x
    state.y[slot] = y
    state.energy[slot] = energy
    state.age[slot] = age
    state.last_action[slot] = ACTION_NONE
    state.heading[slot] = 0
    state.sex[slot] = np.uint8(aid & 1)
    state.genome[slot] = np.full(NUM_GENES, 0.5, dtype=np.float64)
    state.genome[slot, GENE_STORAGE] = g_storage
    state.genome[slot, GENE_SOCIALITY] = g_sociality
    state.repro_cooldown[slot] = 0
    state.temperament[slot] = np.float32(1.0)
    state.lineage_id[slot] = 0
    state.parent_a_id[slot] = pa
    state.parent_b_id[slot] = pb
    state.inbreeding_f[slot] = np.float32(0.0)
    state.chrom_a[slot] = np.uint64(0)
    state.chrom_b[slot] = np.uint64(0)
    state.ped_parent_a[aid] = np.int32(pa)
    state.ped_parent_b[aid] = np.int32(pb)
    state.ped_f[aid] = np.float32(0.0)
    state.agent_count[y, x] += 1
    state.n_alive += 1
    state.next_agent_id = max(state.next_agent_id, aid + 1)
    state.energy_ledger.cum_external_inflow += energy
    rebuild_bookkeeping(state)
    return slot


def test_hamilton_rule_grandmother_effect_and_corner_cutting_guard() -> None:
    """Verify calibrated Hamilton's rule: stranger=0, hungry donor=0, grandmother@55% helps grandchild r=0.25 > REST, no corner share."""
    cfg = SimConfig(
        sim_seed=11,
        activation_order="id",
        geometry=GeometryConfig(mode="octile_sqrt2", no_corner_cutting=True),
        map=MapConfig(width=12, height=12, preset="uniform_control"),
        genetics=GeneticsConfig(inbreeding_effect_mode="off"),
        aging=AgingConfig(mode="three_phase", post_repro_age=80, compensator_enabled=True),
        kin_altruism=KinAltruismConfig(enabled=True),
        pheromones=PheromoneConfig(enabled=False),
        reproduction=ReproductionConfig(mode="asexual"),
        population=PopulationConfig(initial_count=0, pool_capacity=32),
    )

    # 1. Grandmother (id=0, age=85, 55% of E_max=25 -> E=13.75) + hungry grandchild (id=4, parents 2 & 3, where 2's parents are 0 & 1 -> r=0.25, 20% of E_max=25 -> E=5.0)
    st = create_initial_state(cfg)
    st.food[:, :] = 0.0
    st.k_base[:, :] = 0.0
    st.r_base[:, :] = 0.0
    # Historical pedigree nodes: 0 (grandma), 1 (grandpa), 2 = child of (0,1), 3 = unrelated mate, 4 = grandchild of (2,3)
    st.ped_parent_a[0] = -1; st.ped_parent_b[0] = -1
    st.ped_parent_a[1] = -1; st.ped_parent_b[1] = -1
    st.ped_parent_a[2] = 0;  st.ped_parent_b[2] = 1
    st.ped_parent_a[3] = -1; st.ped_parent_b[3] = -1
    st.next_agent_id = 4

    s_gma = _add_agent(st, 0, 5, 5, energy=14.2, age=84, g_storage=0.375, g_sociality=0.5, pa=-1, pb=-1)
    s_gc = _add_agent(st, 4, 5, 5, energy=5.4, age=10, g_storage=0.375, g_sociality=0.5, pa=2, pb=3)

    prev_e = st.total_energy()
    res = step(st)
    assert res.act_share >= 1 and res.share_events >= 1
    assert res.share_loss > 0.0
    assert int(st.last_action[s_gma]) == ACTION_SHARE
    # Exact EnergyLedger closure with share_loss
    el = st.energy_ledger
    expected_de = (
        el.tick_harvested_energy
        + el.tick_external_inflow
        - el.tick_metabolism_burn
        - el.tick_move_burn
        - el.tick_repro_overhead
        - el.tick_share_loss
        - el.tick_death_loss
    )
    assert np.isclose(st.total_energy() - prev_e, expected_de, rtol=1e-10, atol=1e-8)

    # 2. Same grandmother@55% with compensator_enabled=False -> theta_donor=0.60 -> 55% < 60% -> NO SHARE!
    cfg_nocomp = SimConfig(
        sim_seed=11,
        activation_order="id",
        geometry=GeometryConfig(mode="octile_sqrt2", no_corner_cutting=True),
        map=MapConfig(width=12, height=12, preset="uniform_control"),
        genetics=GeneticsConfig(inbreeding_effect_mode="off"),
        aging=AgingConfig(mode="three_phase", post_repro_age=80, compensator_enabled=False),
        kin_altruism=KinAltruismConfig(enabled=True),
        pheromones=PheromoneConfig(enabled=False),
        reproduction=ReproductionConfig(mode="asexual"),
        population=PopulationConfig(initial_count=0, pool_capacity=32),
    )
    st2 = create_initial_state(cfg_nocomp)
    st2.food[:, :] = 0.0; st2.k_base[:, :] = 0.0; st2.r_base[:, :] = 0.0
    st2.ped_parent_a[2] = 0; st2.ped_parent_b[2] = 1
    st2.next_agent_id = 4
    _add_agent(st2, 0, 5, 5, energy=14.2, age=84, g_storage=0.375, g_sociality=0.5)
    _add_agent(st2, 4, 5, 5, energy=5.4, age=10, g_storage=0.375, g_sociality=0.5, pa=2, pb=3)
    res2 = step(st2)
    assert res2.share_events == 0

    # 3. Unrelated stranger (r = 0) -> NEVER shares even with full tank!
    st3 = create_initial_state(cfg)
    st3.food[:, :] = 0.0; st3.k_base[:, :] = 0.0; st3.r_base[:, :] = 0.0
    _add_agent(st3, 0, 5, 5, energy=24.0, age=84, g_storage=0.375, g_sociality=1.0)
    _add_agent(st3, 1, 5, 5, energy=2.0, age=10, g_storage=0.375, g_sociality=0.5)
    res3 = step(st3)
    assert res3.share_events == 0

    # 4. Corner-cutting guard: kin across diagonal water corner (5,5) <-> (6,6) must NOT share!
    st4 = create_initial_state(cfg)
    st4.biome_id[:, :] = BIOME_WATER
    st4.passable[:, :] = False
    st4.max_density[:, :] = 0
    st4.food[:, :] = 0.0; st4.k_base[:, :] = 0.0; st4.r_base[:, :] = 0.0
    for y, x in ((5, 5), (6, 6)):
        st4.biome_id[y, x] = BIOME_PLAINS
        st4.passable[y, x] = True
        st4.max_density[y, x] = 6
        st4.move_cost_mult[y, x] = 1.0
    _add_agent(st4, 0, 5, 5, energy=24.0, age=84, g_storage=0.375, g_sociality=1.0)
    _add_agent(st4, 1, 6, 6, energy=2.5, age=10, g_storage=0.375, g_sociality=0.5, pa=0, pb=-1)  # clone r=1.0 across corner!
    res4 = step(st4)
    assert res4.share_events == 0


def test_three_phase_aging_harvest_curve_and_elder_metabolism_and_experience() -> None:
    """Verify juvenile/mature/elder harvest_mult in both decision & engine, elder_met_slope, and elder memory/trail bonus."""
    cfg = SimConfig(
        sim_seed=19,
        map=MapConfig(width=12, height=12, preset="uniform_control"),
        genetics=GeneticsConfig(inbreeding_effect_mode="off", conv_eff=1.0),
        lifecycle=LifecycleConfig(maturity_age=20, senescence_age=80, hard_max_age=150),
        aging=AgingConfig(
            mode="three_phase",
            post_repro_age=80,
            juvenile_harvest_floor=0.55,
            elder_harvest_floor=0.70,
            elder_harvest_slope=0.005,
            elder_met_slope=0.003,
            compensator_enabled=True,
        ),
        pheromones=PheromoneConfig(enabled=True, evap_rate=0.0, diff_rate=0.0, q_forage=0.40),
        kin_altruism=KinAltruismConfig(enabled=False),
        reproduction=ReproductionConfig(mode="asexual"),
        population=PopulationConfig(initial_count=0, pool_capacity=16),
    )
    p = build_kernel_params(cfg)

    # Analytical curve check
    assert math.isclose(harvest_mult_from_age(0, p), 0.55, abs_tol=1e-12)
    assert math.isclose(harvest_mult_from_age(10, p), 0.775, abs_tol=1e-12)
    assert math.isclose(harvest_mult_from_age(20, p), 1.0, abs_tol=1e-12)
    assert math.isclose(harvest_mult_from_age(79, p), 1.0, abs_tol=1e-12)
    assert math.isclose(harvest_mult_from_age(100, p), 0.90, abs_tol=1e-12)
    assert math.isclose(harvest_mult_from_age(145, p), 0.70, abs_tol=1e-12)

    # Actual engine foraging harvest, metabolism, and elder +25% trail deposit check
    results = {}
    for label, start_age in (("juv", 0), ("adult", 40), ("elder", 99)):
        st = create_initial_state(cfg)
        st.food[:, :] = 0.0; st.k_base[:, :] = 0.0; st.r_base[:, :] = 0.0
        st.k_base[5, 5] = 10.0
        st.food[5, 5] = 10.0  # abundant food so harvest is strictly limited by h_eff
        s = _add_agent(st, 0, 5, 5, energy=10.0, age=start_age, g_storage=0.5, g_sociality=0.5)
        st.genome[s, GENE_MOBILITY] = 0.0  # base harvest_rate = 3.2
        res = step(st)
        assert res.act_forage == 1
        results[label] = (
            st.food_ledger.tick_harvested,
            st.energy_ledger.tick_metabolism_burn,
            float(st.trail[5, 5]),
        )

    # Ages after phase-3 increment are 1, 41, 100
    assert math.isclose(results["juv"][0], 3.2 * (0.55 + 0.45 * 1 / 20.0), rel_tol=1e-9)
    assert math.isclose(results["adult"][0], 3.2 * 1.0, rel_tol=1e-9)
    assert math.isclose(results["elder"][0], 3.2 * 0.90, rel_tol=1e-9)
    # Elder metabolism (age=100 -> 1 + 0.003 * 20 = 1.06x adult metabolism)
    assert math.isclose(results["elder"][1] / results["adult"][1], 1.06, rel_tol=1e-9)
    # Elder +25% trail deposit on foraging (0.40 * 1.25 = 0.50 vs 0.40)
    assert math.isclose(results["adult"][2], 0.40, rel_tol=1e-9)
    assert math.isclose(results["elder"][2], 0.50, rel_tol=1e-9)


def test_explain_agent_decision_works_after_snapshot_load(tmp_path: Path) -> None:
    """Regression test (P1-3): explain_agent_decision finds ACTION_SHARE even after load_snapshot (empty cell_head)."""
    from genesis.storage import load_snapshot, save_snapshot

    cfg = SimConfig(
        sim_seed=11,
        activation_order="id",
        geometry=GeometryConfig(mode="octile_sqrt2", no_corner_cutting=True),
        map=MapConfig(width=12, height=12, preset="uniform_control"),
        genetics=GeneticsConfig(inbreeding_effect_mode="off"),
        aging=AgingConfig(mode="three_phase", post_repro_age=80, compensator_enabled=True),
        kin_altruism=KinAltruismConfig(enabled=True),
        pheromones=PheromoneConfig(enabled=False),
        reproduction=ReproductionConfig(mode="asexual"),
        population=PopulationConfig(initial_count=0, pool_capacity=32),
    )
    st = create_initial_state(cfg)
    st.food[:, :] = 0.0
    st.k_base[:, :] = 0.0
    st.r_base[:, :] = 0.0
    st.ped_parent_a[2] = 0
    st.ped_parent_b[2] = 1
    s_gma = _add_agent(st, 0, 5, 5, energy=16.0, age=84, g_storage=0.375, g_sociality=0.5)
    _add_agent(st, 4, 5, 5, energy=4.0, age=10, g_storage=0.375, g_sociality=0.5, pa=2, pb=3)
    st.next_agent_id = 5
    rebuild_bookkeeping(st)

    snap = tmp_path / "share_snap"
    save_snapshot(st, snap)
    loaded = load_snapshot(snap)
    assert int(np.sum(loaded.cell_head >= 0)) == 0  # cell_head not serialized

    info = explain_agent_decision(loaded, s_gma)
    assert info["u_share"] > 0.0
    assert info["action"] == "SHARE"
    assert info["share_target_id"] == 4
    assert int(np.sum(loaded.cell_head >= 0)) == 0  # read-only: did not mutate state


def test_summarize_demographics_includes_deaths_load() -> None:
    """Regression test (P1-1): _summarize_demographics includes deaths_load in total_deaths & mean_age_at_death."""
    from genesis.experiments.stats import _summarize_demographics

    cfg = SimConfig(sim_seed=42, horizon=80)
    st = create_initial_state(cfg)
    hist = run(st, 80)
    tot_s = sum(h.deaths_starvation for h in hist)
    tot_a = sum(h.deaths_age for h in hist)
    tot_l = sum(h.deaths_load for h in hist)
    tot_da = sum(h.death_age_sum for h in hist)
    assert tot_l > 0

    dem = _summarize_demographics(hist, 80)
    assert dem["total_deaths"] == tot_s + tot_a + tot_l
    assert dem["load_death_share"] is not None and dem["load_death_share"] > 0.0
    assert math.isclose(dem["mean_age_at_death"], tot_da / (tot_s + tot_a + tot_l), abs_tol=0.02)


def test_v02_defaults_multi_winter_viability_and_cell_head_sync() -> None:
    """Regression test (P0-2 & P1-3): default v0.2 survives 400 ticks (4 winters) with exact cell_head sync."""
    for preset in ("uniform_control", "two_oases", "north_south_gradient"):
        cfg = SimConfig(
            sim_seed=0,
            horizon=400,
            map=MapConfig(width=64, height=64, mode="preset", preset=preset),
        )
        st = create_initial_state(cfg)
        hist = run(st, 400, stop_on_extinction=True)
        assert st.n_alive > 20, f"Preset {preset} collapsed under v0.2 defaults: n_alive={st.n_alive}"
        assert sum(h.births for h in hist) > 100
        # Verify incremental Phase 5 cell_head/agent_next stays 100% synchronized with live agents
        ll_cnt = 0
        for head in st.cell_head:
            cur = int(head)
            while cur >= 0:
                assert st.alive[cur]
                ll_cnt += 1
                cur = int(st.agent_next[cur])
        assert ll_cnt == st.n_alive
