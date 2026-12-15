"""V1-V3 acceptance tests for virology extension (ext_id = 1) and joint genetics_ext + virology composition."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from genesis.config import EventSpec, SimConfig
from genesis.core.engine import run, step
from genesis.core.genetics import GENE_STORAGE, energy_max_from_gene
from genesis.core.state import WorldState, compute_state_hash, create_initial_state
from genesis.events import EventEngine
from genesis.extensions.registry import reconcile_extensions
from genesis.storage import load_snapshot, save_snapshot


def _assert_closed_ledgers(state: WorldState, prev_food: float, prev_energy: float) -> None:
    fl = state.food_ledger
    el = state.energy_ledger
    assert np.isclose(
        state.total_food() - prev_food,
        fl.tick_regen
        - fl.tick_harvested
        - fl.tick_cap_clip_loss
        - fl.tick_shock_loss
        + fl.tick_ext_inflow
        - fl.tick_ext_outflow,
        rtol=1e-10,
        atol=1e-8,
    )
    assert np.isclose(
        state.total_energy() - prev_energy,
        el.tick_harvested_energy
        + el.tick_external_inflow
        - el.tick_metabolism_burn
        - el.tick_move_burn
        - el.tick_repro_overhead
        - el.tick_share_loss
        - el.tick_death_loss
        - el.tick_ext_energy_drain,
        rtol=1e-10,
        atol=1e-8,
    )


def test_v1_acute_wave_recovery_memory_env_virions_and_ledgers() -> None:
    """V1: acute epidemic wave produces transmissions, real clearance (cum_recoveries > 0), env virions, closed ledgers."""
    cfg = SimConfig(
        sim_seed=42,
        horizon=120,
        extensions={
            "virology": {
                "enabled": True,
                "init_infected": 8,
                "evolution_enabled": False,
            }
        },
    )
    cfg.validate()
    st = create_initial_state(cfg)
    assert st._ext_runtime is not None
    st._ext_runtime.debug_validate = True
    ee = EventEngine(cfg.events, st.width, st.height)

    max_active = 0
    max_env = 0.0
    total_drain = 0.0
    for _ in range(100):
        pf, pe = st.total_food(), st.total_energy()
        stats = step(st, event_engine=ee)
        _assert_closed_ledgers(st, pf, pe)
        max_active = max(max_active, int(stats.ext_metrics["ext_virology_n_active"]))
        max_env = max(max_env, float(stats.ext_metrics["ext_virology_env_virion_total"]))
        total_drain += stats.ext_energy_drain

    meta = st.extensions["virology"].meta
    assert max_active > 8, f"Expected horizontal spread beyond initial 8, got max_active={max_active}"
    assert int(meta["cum_recoveries"]) > 0, "Expected real acute clearance (cum_recoveries > 0) via 2D (V_t, imm_act)"
    assert max_env > 0.0, "Expected extracellular virion shedding"
    assert total_drain > 0.0, "Expected viral replication + immune energy drain in EnergyLedger"
    assert float(stats.ext_metrics["ext_virology_mhc_eff_alleles"]) > 1.0


def test_v2_coevolution_antigenic_drift_and_superinfection() -> None:
    """V2: antigenic drift creates pairwise Hamming divergence (antigen_div > 0) and new clade strain_ids."""
    cfg = SimConfig(
        sim_seed=77,
        horizon=150,
        extensions={
            "virology": {
                "enabled": True,
                "init_infected": 15,
                "evolution_enabled": True,
                "p_v_antigen_mut": 0.35,
                "p_v_vir_mut": 0.25,
                "superinfection_enabled": True,
                "p_superinfect": 0.25,
                "strain_split_hamming": 2,
            }
        },
    )
    st = create_initial_state(cfg)
    ee = EventEngine(cfg.events, st.width, st.height)

    max_div = 0.0
    for _ in range(120):
        stats = step(st, event_engine=ee)
        max_div = max(max_div, float(stats.ext_metrics["ext_virology_antigen_div"]))

    assert max_div > 0.0, f"Expected antigenic diversity > 0 under V2 evolution, got {max_div}"
    assert int(st.extensions["virology"].meta["next_strain_id"]) > 1000


def test_v3_latency_erv_and_safe_hgt_preserves_e_max_invariant() -> None:
    """V3: latency entries, ERV integrations, and HGT across safe genes NEVER violate energy <= E_max."""
    cfg = SimConfig(
        sim_seed=19,
        horizon=150,
        extensions={
            "virology": {
                "enabled": True,
                "init_infected": 20,
                "init_latency": 0.65,
                "latency_enabled": True,
                "p_enter_lat": 0.35,
                "erv_enabled": True,
                "p_erv_integrate": 0.25,
                "hgt_enabled": True,
                "p_hgt_capture": 0.50,
                "p_hgt_apply": 0.50,
            }
        },
    )
    st = create_initial_state(cfg)
    assert st._ext_runtime is not None
    st._ext_runtime.debug_validate = True
    ee = EventEngine(cfg.events, st.width, st.height)

    saw_latent = False
    saw_erv = False
    for _ in range(120):
        pf, pe = st.total_food(), st.total_energy()
        stats = step(st, event_engine=ee)
        _assert_closed_ledgers(st, pf, pe)
        if int(stats.ext_metrics["ext_virology_n_latent"]) > 0:
            saw_latent = True
            assert float(stats.ext_metrics["ext_virology_mean_latency"]) > 0.0
        if int(stats.ext_metrics["ext_virology_n_erv"]) > 0:
            saw_erv = True
        # Strict check: HGT never mutates GENE_STORAGE so energy[s] <= E_max(g_storage) ALWAYS holds!
        for i in range(st.n_alive):
            s = int(st.alive_by_id[i])
            e_max = energy_max_from_gene(
                float(st.genome[s, GENE_STORAGE]),
                cfg.genetics.e_max_min,
                cfg.genetics.e_max_span,
            )
            assert st.energy[s] <= e_max + 1e-9

    assert saw_latent, "Expected LATENT infections under V3 latency_enabled=True"
    assert saw_erv, "Expected ERV germline integrations under V3 erv_enabled=True"


def test_v1_seed_outbreak_two_components_snapshot_and_joint_composition(tmp_path: Path) -> None:
    """Simultaneous seed_outbreak on mainland & island + joint genetics_ext + virology + snapshot/pool_grow."""
    cfg = SimConfig.from_yaml("configs/advanced_isolated_island.yaml")
    cfg.sim_seed = 205
    cfg.horizon = 80
    cfg.genetics.inbreeding_effect_mode = "off"
    cfg.population.pool_capacity = 300
    cfg.population.pool_auto_grow = True
    cfg.population.max_pool_capacity = 3000
    cfg.extensions = {
        "genetics_ext": {"enabled": True},
        "virology": {"enabled": True, "init_infected": 0},
    }
    cfg.events = [
        EventSpec(
            id="mig_t10",
            type="migration",
            start_tick=10,
            duration=1,
            region={"kind": "component", "target": "mainland"},
            params={"target_region": {"kind": "component", "target": "island"}, "count": 4, "only_healthy": True},
        ),
        EventSpec(
            id="seed_main_t15",
            type="ext:virology:seed_outbreak",
            start_tick=15,
            duration=1,
            region={"kind": "component", "target": "mainland"},
            params={"count": 5, "strain_id": 1, "virulence": 0.45},
        ),
        EventSpec(
            id="seed_isl_t15",
            type="ext:virology:seed_outbreak",
            start_tick=15,
            duration=1,
            region={"kind": "component", "target": "island"},
            params={"count": 3, "strain_id": 2, "virulence": 0.45},
        ),
    ]
    cfg.validate()

    # Continuous run
    st_cont = create_initial_state(cfg)
    assert list(st_cont._ext_runtime.entries[i][0].name for i in range(2)) == ["genetics_ext", "virology"]
    ee_cont = EventEngine(cfg.events, st_cont.width, st_cont.height)
    for _ in range(45):
        pf, pe = st_cont.total_food(), st_cont.total_energy()
        step(st_cont, event_engine=ee_cont)
        _assert_closed_ledgers(st_cont, pf, pe)

    assert "seed_main_t15" in st_cont.applied_one_shot_events
    assert "seed_isl_t15" in st_cont.applied_one_shot_events
    assert int(st_cont.extensions["virology"].meta["cum_infections"]) >= 8

    # Split run across snapshot right after tick 15 (including 2D imm_mem pool growth!)
    st_split = create_initial_state(cfg)
    ee_split = EventEngine(cfg.events, st_split.width, st_split.height)
    for _ in range(15):
        step(st_split, event_engine=ee_split)
    save_snapshot(st_split, tmp_path / "joint_t15")
    st_load = load_snapshot(tmp_path / "joint_t15")
    ee_load = EventEngine(cfg.events, st_load.width, st_load.height)
    for _ in range(30):
        step(st_load, event_engine=ee_load)
    assert compute_state_hash(st_load) == compute_state_hash(st_cont)


def test_v3_snapshot_roundtrip_with_hgt_erv_latency_bitwise_hash(tmp_path: Path) -> None:
    """Regression P0 #1: full V3 (latency + ERV + HGT) snapshot roundtrip has zero scratch leak in state hash."""
    cfg = SimConfig(
        sim_seed=19,
        horizon=110,
        extensions={
            "virology": {
                "enabled": True,
                "init_infected": 20,
                "init_latency": 0.40,
                "evolution_enabled": True,
                "latency_enabled": True,
                "p_enter_lat": 0.25,
                "erv_enabled": True,
                "p_erv_integrate": 0.25,
                "p_erv_react": 0.15,
                "hgt_enabled": True,
                "p_hgt_capture": 0.90,
                "p_hgt_apply": 0.50,
            }
        },
    )
    st_cont = create_initial_state(cfg)
    run(st_cont, 100)

    st_split = create_initial_state(cfg)
    run(st_split, 50)
    save_snapshot(st_split, tmp_path / "v3_t50")
    st_load = load_snapshot(tmp_path / "v3_t50")
    run(st_load, 50)
    assert compute_state_hash(st_load) == compute_state_hash(st_cont)


def test_v2_clade_anchor_strain_split_hamming_with_antigen_hex() -> None:
    """Regression P1 #3: clade split uses virus_clade_antigen (not random hash of sid), respecting strain_split_hamming."""
    cfg = SimConfig(
        sim_seed=77,
        horizon=60,
        extensions={
            "virology": {
                "enabled": True,
                "init_infected": 0,
                "evolution_enabled": True,
                "p_v_antigen_mut": 0.35,
                "strain_split_hamming": 10,
            }
        },
        events=[
            EventSpec(
                id="seed_hex",
                type="ext:virology:seed_outbreak",
                start_tick=1,
                duration=1,
                region={"kind": "all"},
                params={
                    "count": 15,
                    "strain_id": 1,
                    "antigen_hex": "0x0000000000000000",
                    "virulence": 0.45,
                },
            )
        ],
    )
    st = create_initial_state(cfg)
    run(st, 40)
    # With 1-bit flip prob 0.35 per transmission, 10 flips cannot accumulate in 40 ticks -> zero false clade splits!
    assert int(st.extensions["virology"].meta["next_strain_id"]) == 1000


def test_virology_validation_branch_attach_erv_reactivation_and_only_healthy(tmp_path: Path) -> None:
    """Regressions P1 #7 & P2: config/event validation, on_branch_attach init_infected, ERV strain_id, only_healthy."""
    # 1. erv_enabled=True requires latency_enabled=True
    with pytest.raises(ValueError, match="latency_enabled"):
        SimConfig(sim_seed=1, horizon=5, extensions={"virology": {"enabled": True, "erv_enabled": True}}).validate()

    # 2. NaN / inf / bool validation
    for bad in (
        {"enabled": True, "k_mort": float("nan")},
        {"enabled": True, "beta_contact": float("inf")},
        {"enabled": True, "evolution_enabled": "yes"},
    ):
        with pytest.raises(ValueError):
            SimConfig(sim_seed=1, horizon=5, extensions={"virology": bad}).validate()

    # 3. strain_id bounds in seed_outbreak
    for bad_sid in (-1, 1000, True):
        cfg_bad_ev = SimConfig(
            sim_seed=1,
            horizon=5,
            extensions={"virology": {"enabled": True}},
            events=[
                EventSpec(
                    id="bad_sid",
                    type="ext:virology:seed_outbreak",
                    start_tick=1,
                    duration=1,
                    region={"kind": "all"},
                    params={"count": 2, "strain_id": bad_sid},
                )
            ],
        )
        with pytest.raises(ValueError, match="strain_id"):
            cfg_bad_ev.validate()

    # 4. Default initial_load clamped to v_max when v_max < 0.15
    cfg_small_vmax = SimConfig(
        sim_seed=5,
        horizon=5,
        extensions={
            "virology": {
                "enabled": True,
                "v_clear": 0.02,
                "v_init": 0.10,
                "v_max": 0.12,
                "v_symp": 0.05,
                "v_mate_block": 0.10,
            }
        },
        events=[
            EventSpec(
                id="seed_small",
                type="ext:virology:seed_outbreak",
                start_tick=1,
                duration=1,
                region={"kind": "all"},
                params={"count": 5, "strain_id": 1},
            )
        ],
    )
    st_sv = create_initial_state(cfg_small_vmax)
    step(st_sv)
    assert float(np.max(st_sv.extensions["virology"].arrays["viral_load"])) <= 0.12

    # 5. on_branch_attach with init_infected > 0 seeds infections on tick T
    clean_cfg = SimConfig(sim_seed=12, horizon=20)
    st_base = create_initial_state(clean_cfg)
    run(st_base, 10)
    save_snapshot(st_base, tmp_path / "clean_v_t10")
    st_br = load_snapshot(tmp_path / "clean_v_t10")
    br_cfg = copy.deepcopy(clean_cfg)
    br_cfg.extensions = {"virology": {"enabled": True, "init_infected": 7}}
    br_cfg.validate()
    st_br.config = br_cfg
    reconcile_extensions(st_br)
    assert int(np.count_nonzero(st_br.extensions["virology"].arrays["inf_state"] == 1)) == 7

    # 6. ERV reactivation restores erv_strain_id and increments cum_infections
    cfg_erv = SimConfig(
        sim_seed=21,
        horizon=5,
        extensions={
            "virology": {
                "enabled": True,
                "init_infected": 0,
                "latency_enabled": True,
                "erv_enabled": True,
                "p_erv_react": 1.0,
                "theta_stress": 0.99,
            }
        },
    )
    st_e = create_initial_state(cfg_erv)
    s0 = int(st_e.alive_by_id[0])
    arr_e = st_e.extensions["virology"].arrays
    arr_e["erv_antigen"][s0] = np.uint64(0xCAFEBABE12345678)
    arr_e["erv_virulence"][s0] = np.float32(0.55)
    arr_e["erv_flags"][s0] = np.uint8(1)
    arr_e["erv_strain_id"][s0] = np.int32(42)
    st_e.energy[s0] = 5.0  # below theta_stress * e_max, above starvation
    step(st_e)
    assert int(arr_e["inf_state"][s0]) == 1
    assert int(arr_e["virus_strain_id"][s0]) == 42
    assert arr_e["virus_clade_antigen"][s0] == np.uint64(0xCAFEBABE12345678)
    assert int(st_e.extensions["virology"].meta["cum_infections"]) >= 1

    # 7. Migration only_healthy=True excludes both ACTIVE and LATENT via filter_healthy_agents hook
    cfg_mig = SimConfig.from_yaml("configs/advanced_isolated_island.yaml")
    cfg_mig.sim_seed = 404
    cfg_mig.horizon = 5
    cfg_mig.extensions = {"virology": {"enabled": True, "init_infected": 0, "latency_enabled": True}}
    cfg_mig.events = [
        EventSpec(
            id="mig_h",
            type="migration",
            start_tick=1,
            duration=1,
            region={"kind": "component", "target": "mainland"},
            params={"target_region": {"kind": "component", "target": "island"}, "count": 5, "only_healthy": True},
        )
    ]
    st_m = create_initial_state(cfg_mig)
    # Mark EVERY alive agent as LATENT (inf_state=2) -> 0 healthy candidates -> nobody migrates!
    arr_m = st_m.extensions["virology"].arrays
    for i in range(st_m.n_alive):
        arr_m["inf_state"][int(st_m.alive_by_id[i])] = np.uint8(2)
    before_coords = (st_m.x.copy(), st_m.y.copy())
    ee_m = EventEngine(cfg_mig.events, st_m.width, st_m.height)
    st_m.tick = 1
    ee_m.apply_for_tick(st_m)
    assert np.array_equal(st_m.x, before_coords[0]) and np.array_equal(st_m.y, before_coords[1])


def test_v1_behavioral_invariants_memory_mating_block_climate_decay_and_order_independence() -> None:
    """V1 acceptance: immune memory protection vs escape, ext_mate_eligible gating, climate_shift decay, order-independence."""
    # 1. Immune memory clears exact match much faster than 8-bit escaped antigen
    def _run_single_host(mem_ant: int, inf_ant: int) -> tuple[float, int]:
        cfg = SimConfig(
            sim_seed=31,
            horizon=40,
            extensions={
                "virology": {
                    "enabled": True,
                    "init_infected": 0,
                    "evolution_enabled": False,
                    "env_transmission_enabled": False,
                    "beta_contact": 0.0,
                }
            },
        )
        cfg.population.initial_count = 1
        st = create_initial_state(cfg)
        s0 = int(st.alive_by_id[0])
        st.energy[s0] = 20.0
        arr = st.extensions["virology"].arrays
        arr["mhc_a"][s0] = np.uint64(0)
        arr["mhc_b"][s0] = np.uint64(0)
        arr["imm_mem"][s0, 0] = np.uint64(mem_ant)
        arr["imm_mem_tick"][s0, 0] = np.int32(0)
        arr["imm_mem_ptr"][s0] = np.uint8(1)
        arr["inf_state"][s0] = np.uint8(1)
        arr["viral_load"][s0] = 0.15
        arr["virus_antigen"][s0] = np.uint64(inf_ant)
        arr["virus_clade_antigen"][s0] = np.uint64(inf_ant)
        arr["virus_virulence"][s0] = np.float32(0.45)
        peak = 0.0
        dur = 0
        for _ in range(40):
            if st.n_alive == 0:
                break
            st.energy[s0] = 20.0
            step(st)
            if int(arr["inf_state"][s0]) == 1:
                peak = max(peak, float(arr["viral_load"][s0]))
                dur += 1
            else:
                break
        return peak, dur

    exact_ant = 0xFFFFFFFF00000000  # Hamming distance 32 from mhc=0
    escaped_ant = exact_ant ^ 0xFF  # 8-bit antigenic escape
    peak_mem, dur_mem = _run_single_host(exact_ant, exact_ant)
    peak_esc, dur_esc = _run_single_host(exact_ant, escaped_ant)
    assert dur_mem < dur_esc and peak_mem < peak_esc

    # 2. ext_mate_eligible blocks mating when viral_load >= v_mate_block
    cfg_mb = SimConfig(
        sim_seed=64,
        horizon=5,
        extensions={"virology": {"enabled": True, "init_infected": 0, "v_mate_block": 0.20, "k_mort": 0.0}},
    )
    st_mb = create_initial_state(cfg_mb)
    arr_mb = st_mb.extensions["virology"].arrays
    for i in range(st_mb.n_alive):
        s = int(st_mb.alive_by_id[i])
        arr_mb["inf_state"][s] = np.uint8(1)
        arr_mb["viral_load"][s] = 0.80
        arr_mb["virus_virulence"][s] = np.float32(0.45)
        st_mb.energy[s] = 20.0
    stats_mb = step(st_mb)
    assert stats_mb.mate_pairs == 0
    assert stats_mb.births == 0

    # 3. Warmer/drier climate_shift accelerates extracellular virion decay
    def _env_after_decay(with_shift: bool) -> float:
        evs = []
        if with_shift:
            evs.append(
                EventSpec(
                    id="hot_dry",
                    type="climate_shift",
                    start_tick=1,
                    duration=10,
                    region={"kind": "all"},
                    params={"delta_t": 15.0, "delta_m": -0.5},
                )
            )
        cfg_d = SimConfig(
            sim_seed=5,
            horizon=5,
            events=evs,
            extensions={"virology": {"enabled": True, "init_infected": 0, "q_shed": 0.0, "q_necro": 0.0}},
        )
        cfg_d.population.initial_count = 0
        st_d = create_initial_state(cfg_d)
        st_d.extensions["virology"].arrays["env_virion"][st_d.passable] = 2.0
        ee_d = EventEngine(cfg_d.events, st_d.width, st_d.height)
        for _ in range(3):
            step(st_d, event_engine=ee_d)
        return float(np.sum(st_d.extensions["virology"].arrays["env_virion"]))

    assert _env_after_decay(with_shift=True) < _env_after_decay(with_shift=False)

    # 4. Order-independence of horizontal contact transmission when cell_head linked-list order is reversed
    def _contact_step(reverse_linked_list: bool) -> tuple[np.ndarray, np.ndarray]:
        cfg_c = SimConfig(
            sim_seed=88,
            horizon=5,
            extensions={
                "virology": {
                    "enabled": True,
                    "init_infected": 0,
                    "evolution_enabled": False,
                    "env_transmission_enabled": False,
                    "beta_contact": 2.5,
                }
            },
        )
        cfg_c.population.initial_count = 12
        st_c = create_initial_state(cfg_c)
        # Place all 12 agents in the same passable cell
        ys, xs = np.nonzero(st_c.passable)
        cy, cx = int(ys[0]), int(xs[0])
        st_c.agent_count.fill(0)
        st_c.cell_head.fill(-1)
        st_c.agent_next.fill(-1)
        arr_c = st_c.extensions["virology"].arrays
        slots = [int(st_c.alive_by_id[i]) for i in range(st_c.n_alive)]
        for idx, s in enumerate(slots):
            st_c.x[s] = np.int16(cx)
            st_c.y[s] = np.int16(cy)
            st_c.agent_count[cy, cx] += 1
            if idx < 4:
                arr_c["inf_state"][s] = np.uint8(1)
                arr_c["viral_load"][s] = 0.6
                arr_c["virus_antigen"][s] = np.uint64(0x1000 + idx)
                arr_c["virus_clade_antigen"][s] = np.uint64(0x1000 + idx)
                arr_c["virus_virulence"][s] = np.float32(0.45)
                arr_c["virus_strain_id"][s] = np.int32(idx + 1)
        # Build cell_head linked list in forward vs reversed order
        cidx = cy * st_c.width + cx
        seq = list(reversed(slots)) if reverse_linked_list else slots
        for s in seq:
            st_c.agent_next[s] = st_c.cell_head[cidx]
            st_c.cell_head[cidx] = np.int32(s)
        st_c.tick = 1
        assert st_c._ext_runtime is not None
        st_c._ext_runtime.run_post_actions(st_c, born_count=0)
        return arr_c["inf_state"][slots].copy(), arr_c["virus_antigen"][slots].copy()

    inf_a, ant_a = _contact_step(False)
    inf_b, ant_b = _contact_step(True)
    assert np.array_equal(inf_a, inf_b)
    assert np.array_equal(ant_a, ant_b)
    assert int(np.count_nonzero(inf_a == 1)) > 4
