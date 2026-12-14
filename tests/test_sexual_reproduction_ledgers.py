"""v0.2b acceptance tests: sexual pair EnergyLedger closure, act_reproduce==2*births, no remote mating, Allee, avoid_close_kin."""

from __future__ import annotations

import numpy as np

from genesis.config import (
    GeneticsConfig,
    MapConfig,
    PopulationConfig,
    ReproductionConfig,
    SimConfig,
)
from genesis.core.engine import run, step
from genesis.core.genetics import GENE_STORAGE, NUM_GENES
from genesis.core.state import (
    ACTION_NONE,
    WorldState,
    create_initial_state,
    heap_pop_min,
    rebuild_bookkeeping,
)


def _place_sex_agent(
    state: WorldState,
    aid: int,
    x: int,
    y: int,
    sex: int,
    energy: float,
    age: int = 30,
    g_storage: float = 0.5,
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
    state.sex[slot] = np.uint8(sex)
    state.genome[slot] = np.full(NUM_GENES, 0.5, dtype=np.float64)
    state.genome[slot, GENE_STORAGE] = g_storage
    state.repro_cooldown[slot] = 0
    state.temperament[slot] = np.float32(1.0)
    state.lineage_id[slot] = aid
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


def test_sexual_pair_energy_ledger_action_balance_and_child_cap_refund() -> None:
    """Closed EnergyLedger (1e-10) incl. E_max(child) cap refund, plus act_reproduce == 2 * births every tick."""
    cfg = SimConfig(
        sim_seed=23,
        horizon=150,
        genetics=GeneticsConfig(p_mut=0.2, sigma_mut=0.15, conv_eff=0.85),
        reproduction=ReproductionConfig(
            mode="sexual",
            alpha_m=0.60,
            e_overhead=3.0,
            e_repro_min=9.0,
            e_repro_span=10.0,
            phi_min=0.45,
            phi_span=0.15,
        ),
    )
    state = create_initial_state(cfg)
    saw_births = False

    for _ in range(150):
        prev_n = state.n_alive
        prev_e = state.total_energy()
        st = step(state)

        # Action balance: every post-phase-3 alive agent executes exactly 1 action, and act_reproduce == 2 * births!
        n_post_p3 = prev_n - (st.deaths_starvation + st.deaths_age + st.deaths_load)
        assert st.act_forage + st.act_move + st.act_reproduce + st.act_share + st.act_rest == n_post_p3
        assert st.act_reproduce == 2 * st.births
        assert st.n_alive == n_post_p3 + st.births

        el = state.energy_ledger
        expected_de = (
            el.tick_harvested_energy
            + el.tick_external_inflow
            - el.tick_metabolism_burn
            - el.tick_move_burn
            - el.tick_repro_overhead
            - el.tick_share_loss
            - el.tick_death_loss
        )
        assert np.isclose(state.total_energy() - prev_e, expected_de, rtol=1e-10, atol=1e-8)
        if st.births > 0:
            saw_births = True

    assert saw_births

    # Explicit child E_max cap refund test: two high-storage parents (E=48 each) producing a tiny-storage child
    cfg_cap = SimConfig(
        sim_seed=5,
        map=MapConfig(width=16, height=16, preset="uniform_control"),
        genetics=GeneticsConfig(p_mut=0.0, sigma_mut=0.0, inbreeding_effect_mode="off"),
        reproduction=ReproductionConfig(
            mode="sexual",
            alpha_m=0.50,
            e_overhead=3.0,
            e_repro_min=9.0,
            e_repro_span=0.0,
            phi_min=0.55,
            phi_span=0.0,
            temperament_std=0.0,
        ),
        population=PopulationConfig(initial_count=0, pool_capacity=16),
    )
    st_c = create_initial_state(cfg_cap)
    st_c.food[:, :] = 0.0
    st_c.k_base[:, :] = 0.0
    st_c.r_base[:, :] = 0.0
    # Mother has g_storage=0.0 (E_max=10) -> Wait: give mother E=9.5 (g_s=0.0 -> E_max=10),
    # father g_s=1.0 (E_max=50, E=49.0): if child inherits g_s=0.0 (E_max=10), e_raw > 10 triggers proportional refund!
    # Put 5 pairs so at least one child inherits g_s=0.0 and triggers gamma < 1.0
    for i in range(5):
        _place_sex_agent(st_c, 2 * i, 4 + i, 8, sex=0, energy=9.8, g_storage=0.0)
        _place_sex_agent(st_c, 2 * i + 1, 4 + i, 8, sex=1, energy=48.0, g_storage=1.0)
    prev_e = st_c.total_energy()
    res = step(st_c)
    assert res.births > 0
    assert res.act_reproduce == 2 * res.births
    el = st_c.energy_ledger
    expected_de = (
        el.tick_harvested_energy
        - el.tick_metabolism_burn
        - el.tick_move_burn
        - el.tick_repro_overhead
        - el.tick_death_loss
    )
    assert np.isclose(st_c.total_energy() - prev_e, expected_de, rtol=1e-10, atol=1e-8)


def test_no_remote_mating_when_first_partner_moves_or_forages() -> None:
    """If matched partner A acts first and chooses FORAGE/MOVE instead of REPRODUCE, pairing is broken immediately."""
    cfg = SimConfig(
        sim_seed=11,
        activation_order="id",
        map=MapConfig(width=16, height=16, preset="uniform_control"),
        genetics=GeneticsConfig(inbreeding_effect_mode="off"),
        reproduction=ReproductionConfig(
            mode="sexual",
            e_repro_min=9.0,
            e_repro_span=0.0,
            repro_e_max_cap_frac=1.0,
            cooldown_max=0,
            temperament_std=0.0,
        ),
        population=PopulationConfig(initial_count=0, pool_capacity=16),
    )
    state = create_initial_state(cfg)
    state.food[:, :] = 0.0
    state.k_base[:, :] = 0.0
    state.r_base[:, :] = 0.0
    state.k_base[8, 8] = 12.0
    state.food[8, 8] = 12.0  # Rich food on A's cell so A (at E=9.6, barely above E_repro=9.0) chooses FORAGE!

    # Agent 0 (F, acts first): energy=9.6 -> after metabolism ~9.26 -> u_repro tiny, u_forage huge -> chooses FORAGE!
    # Agent 1 (M, acts second): energy=28.0 -> would LOVE to reproduce if pairing weren't broken!
    _place_sex_agent(state, 0, 8, 8, sex=0, energy=9.6)
    _place_sex_agent(state, 1, 8, 8, sex=1, energy=28.0)

    res = step(state)
    assert res.mate_pairs == 1, "Pair should match in phase 4b"
    assert res.births == 0, "Partner B must NOT reproduce after Partner A chose FORAGE and broke the pairing!"
    assert res.act_reproduce == 0


def test_allee_effect_and_avoid_close_kin_mate_choice() -> None:
    """Single-sex population has 0 births; avoid_close_kin picks unrelated candidate over full sibling."""
    # 1. Single-sex Allee collapse: 20 females, 0 males -> 0 births
    cfg_allee = SimConfig(
        sim_seed=3,
        map=MapConfig(width=16, height=16, preset="uniform_control"),
        genetics=GeneticsConfig(inbreeding_effect_mode="off"),
        reproduction=ReproductionConfig(mode="sexual"),
        population=PopulationConfig(initial_count=20, pool_capacity=100),
    )
    st_allee = create_initial_state(cfg_allee)
    st_allee.sex[st_allee.alive] = np.uint8(0)  # all female
    hist = run(st_allee, 30)
    assert sum(h.births for h in hist) == 0

    # 2. avoid_close_kin selects unrelated male (r=0) over full-sibling male (r=0.5) 100% of the time
    for seed in range(1, 11):
        cfg_kin = SimConfig(
            sim_seed=seed,
            activation_order="id",
            map=MapConfig(width=16, height=16, preset="uniform_control"),
            genetics=GeneticsConfig(inbreeding_effect_mode="off"),
            reproduction=ReproductionConfig(
                mode="sexual",
                mate_choice="avoid_close_kin",
                e_repro_min=9.0,
                e_repro_span=0.0,
                repro_e_max_cap_frac=1.0,
                cooldown_max=0,
                temperament_std=0.0,
            ),
            population=PopulationConfig(initial_count=0, pool_capacity=16),
        )
        st = create_initial_state(cfg_kin)
        st.food[:, :] = 0.0
        st.k_base[:, :] = 0.0
        st.r_base[:, :] = 0.0
        # Founders 0, 1 (dead/historical in pedigree)
        st.ped_parent_a[0] = -1
        st.ped_parent_b[0] = -1
        st.ped_parent_a[1] = -1
        st.ped_parent_b[1] = -1
        st.next_agent_id = 2
        # Focal female 2 (parents 0, 1), full-brother male 3 (parents 0, 1), unrelated male 4 (parents -1, -1)
        _place_sex_agent(st, 2, 8, 8, sex=0, energy=28.0, pa=0, pb=1)
        _place_sex_agent(st, 3, 8, 8, sex=1, energy=28.0, pa=0, pb=1)
        _place_sex_agent(st, 4, 8, 8, sex=1, energy=28.0, pa=-1, pb=-1)

        res = step(st)
        assert res.births == 1
        # Child is agent_id == 5; father MUST be unrelated male 4, NEVER full brother 3!
        child_slots = np.flatnonzero(st.alive & (st.agent_id == 5))
        assert child_slots.size == 1
        c_slot = int(child_slots[0])
        assert int(st.parent_a_id[c_slot]) == 2
        assert int(st.parent_b_id[c_slot]) == 4
        assert float(st.inbreeding_f[c_slot]) == 0.0
