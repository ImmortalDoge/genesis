"""V0 acceptance tests covering ADR-0003 v1.1 gates C1-ext .. C4-ext, region: component, and migration."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from genesis.analytics import has_polars
from genesis.config import EventSpec, SimConfig
from genesis.core.decision_log import OUTCOME_DIED_EXT, DecisionTracker
from genesis.core.engine import run, step
from genesis.core.rng import agent_u64, ext_global_u64, ext_purpose_base
from genesis.core.state import (
    WorldState,
    compute_state_hash,
    create_initial_state,
)
from genesis.events import EventEngine, resolve_component_mask
from genesis.experiments.runner import (
    SeriesRunner,
    execute_single_run,
    verify_paired_manifests_extensions,
)
from genesis.experiments.stats import _summarize_demographics, compare_active_extensions
from genesis.extensions.base import (
    ExtensionRuntime,
    ExtensionState,
    SimulationExtension,
    compose_hazard_prob,
)
from genesis.extensions.registry import REGISTRY, build_extension_runtime, reconcile_extensions
from genesis.storage import (
    IncompatibleSnapshotError,
    extract_metrics_row,
    load_snapshot,
    save_snapshot,
    write_metrics_csv,
)


def _assert_closed_ledgers(state: WorldState, prev_food: float, prev_energy: float) -> None:
    cur_food = state.total_food()
    fl = state.food_ledger
    expected_df = (
        fl.tick_regen
        - fl.tick_harvested
        - fl.tick_cap_clip_loss
        - fl.tick_shock_loss
        + fl.tick_ext_inflow
        - fl.tick_ext_outflow
    )
    assert np.isclose(cur_food - prev_food, expected_df, rtol=1e-10, atol=1e-8), (
        f"FoodLedger mismatch at tick {state.tick}: actual={cur_food - prev_food}, expected={expected_df}"
    )

    cur_energy = state.total_energy()
    el = state.energy_ledger
    expected_de = (
        el.tick_harvested_energy
        + el.tick_external_inflow
        - el.tick_metabolism_burn
        - el.tick_move_burn
        - el.tick_repro_overhead
        - el.tick_share_loss
        - el.tick_death_loss
        - el.tick_ext_energy_drain
    )
    assert np.isclose(cur_energy - prev_energy, expected_de, rtol=1e-10, atol=1e-8), (
        f"EnergyLedger mismatch at tick {state.tick}: actual={cur_energy - prev_energy}, expected={expected_de}"
    )


class ObserverProbeExtension(SimulationExtension):
    """Test-only observer extension: exercises SplitMix64 & ext_global_u64 without mutating CouplingPorts."""

    name = "probe_observer"
    ext_id = 701
    priority = 510
    version = "1.0.0"
    state_schema_version = "1.0"

    def create_state(self, state: WorldState, ext_cfg: Any) -> ExtensionState:
        return ExtensionState(
            name=self.name,
            ext_id=self.ext_id,
            version=self.version,
            state_schema_version=self.state_schema_version,
            arrays={"probe_tag": np.zeros((state.cap, 2), dtype=np.uint64)},
            agent_array_defaults={"probe_tag": 0},
            meta={"events_seen": 0},
        )

    def on_init(self, state: WorldState, ext_state: ExtensionState, ext_cfg: Any) -> None:
        base = ext_purpose_base(np.uint64(self.ext_id))
        seed = np.uint64(state.config.sim_seed)
        arr = ext_state.arrays["probe_tag"]
        for i in range(state.n_alive):
            s = int(state.alive_by_id[i])
            aid = np.uint64(int(state.agent_id[s]))
            arr[s, 0] = agent_u64(seed, np.uint64(0), aid, base + np.uint64(1))
            arr[s, 1] = ext_global_u64(seed, np.uint64(0), np.uint64(self.ext_id), np.uint64(i))

    def on_branch_attach(self, state: WorldState, ext_state: ExtensionState, ext_cfg: Any) -> None:
        base = ext_purpose_base(np.uint64(self.ext_id))
        seed = np.uint64(state.config.sim_seed)
        arr = ext_state.arrays["probe_tag"]
        for i in range(state.n_alive):
            s = int(state.alive_by_id[i])
            aid = np.uint64(int(state.agent_id[s]))
            arr[s, 0] = agent_u64(seed, np.uint64(state.tick), aid, base + np.uint64(2))

    def supported_event_kinds(self) -> tuple[str, ...]:
        return ("ping",)

    def on_pre_environment(self, state, ext_state, ports, ext_events, climate_ctx, ext_cfg) -> None:
        assert not climate_ctx.delta_t_map.flags.writeable
        assert not climate_ctx.delta_m_map.flags.writeable
        for _ev_idx, ev, _mask in ext_events:
            if ev.id not in state.applied_one_shot_events:
                ext_state.meta["events_seen"] = int(ext_state.meta["events_seen"]) + 1
                state.applied_one_shot_events.append(ev.id)

    def on_post_metabolism(self, state, ext_state, lifecycle, ports, ext_cfg) -> None:
        arr = ext_state.arrays["probe_tag"]
        for i in range(lifecycle.died_count):
            s = int(lifecycle.bufs.died_slot[i])
            arr[s, 0] = np.uint64(0)
            arr[s, 1] = np.uint64(0)

    def on_post_actions(self, state, ext_state, lifecycle, ports, ext_cfg) -> None:
        base = ext_purpose_base(np.uint64(self.ext_id))
        seed = np.uint64(state.config.sim_seed)
        arr = ext_state.arrays["probe_tag"]
        for i in range(lifecycle.born_count):
            c = int(lifecycle.bufs.born_slot[i])
            cid = np.uint64(int(lifecycle.bufs.born_agent_id[i]))
            arr[c, 0] = agent_u64(seed, np.uint64(state.tick), cid, base + np.uint64(3))

    def metric_columns(self) -> tuple[str, ...]:
        return ("events_seen", "n_tagged")

    def collect_metrics(self, state, ext_state, ext_cfg) -> dict[str, float | int]:
        arr = ext_state.arrays["probe_tag"]
        tagged = int(np.count_nonzero(arr[state.alive, 0])) if state.n_alive > 0 else 0
        return {"events_seen": int(ext_state.meta["events_seen"]), "n_tagged": tagged}


class StressPortsExtension(SimulationExtension):
    """Test-only extension exercising every ADR-0003 CouplingPort and ledger term."""

    name = "stress_ports"
    ext_id = 702
    priority = 310
    version = "1.0.0"
    state_schema_version = "1.0"

    def parse_config(self, raw: dict[str, Any]) -> dict[str, Any]:
        allowed = {
            "r_mult",
            "k_mult",
            "met_mult",
            "energy_drain",
            "mort_hazard",
            "block_mating",
            "harvest_mult",
            "move_cost_mult",
            "food_inflow_tick",
            "food_outflow_post_action",
        }
        unknown = set(raw.keys()) - allowed
        if unknown:
            raise ValueError(f"Unknown keys: {sorted(unknown)}")
        return {
            "r_mult": float(raw.get("r_mult", 1.0)),
            "k_mult": float(raw.get("k_mult", 1.0)),
            "met_mult": float(raw.get("met_mult", 1.0)),
            "energy_drain": float(raw.get("energy_drain", 0.0)),
            "mort_hazard": float(raw.get("mort_hazard", 0.0)),
            "block_mating": bool(raw.get("block_mating", False)),
            "harvest_mult": float(raw.get("harvest_mult", 1.0)),
            "move_cost_mult": float(raw.get("move_cost_mult", 1.0)),
            "food_inflow_tick": float(raw.get("food_inflow_tick", 0.0)),
            "food_outflow_post_action": float(raw.get("food_outflow_post_action", 0.0)),
        }

    def create_state(self, state: WorldState, ext_cfg: Any) -> ExtensionState:
        return ExtensionState(
            name=self.name,
            ext_id=self.ext_id,
            version=self.version,
            state_schema_version=self.state_schema_version,
            arrays={"death_log_cnt": np.zeros(1, dtype=np.int64)},
            meta={"born_mother_sex_ok": True},
        )

    def on_pre_environment(self, state, ext_state, ports, ext_events, climate_ctx, ext_cfg) -> None:
        ports.ext_r_mult *= ext_cfg["r_mult"]
        ports.ext_k_mult *= ext_cfg["k_mult"]
        if ext_cfg["food_inflow_tick"] > 0.0:
            ys, xs = np.nonzero(state.passable)
            if ys.size > 0:
                y0, x0 = int(ys[0]), int(xs[0])
                state.food[y0, x0] += ext_cfg["food_inflow_tick"]
                ports.food_inflow += ext_cfg["food_inflow_tick"]

    def on_pre_metabolism(self, state, ext_state, ports, ext_cfg) -> None:
        for i in range(state.n_alive):
            s = int(state.alive_by_id[i])
            ports.ext_met_mult[s] *= ext_cfg["met_mult"]
            ports.ext_energy_drain[s] += ext_cfg["energy_drain"]
            ports.ext_mort_hazard[s] = compose_hazard_prob(ports.ext_mort_hazard[s], ext_cfg["mort_hazard"])

    def on_post_metabolism(self, state, ext_state, lifecycle, ports, ext_cfg) -> None:
        ext_state.arrays["death_log_cnt"][0] += lifecycle.died_count
        if ext_cfg["block_mating"]:
            ports.ext_mate_eligible[:] = False
        if ext_cfg["food_inflow_tick"] > 0.0 and lifecycle.died_count > 0:
            # Nutrient return on death at (died_x, died_y)
            for i in range(lifecycle.died_count):
                dx = int(lifecycle.bufs.died_x[i])
                dy = int(lifecycle.bufs.died_y[i])
                if state.passable[dy, dx]:
                    state.food[dy, dx] += 0.25
                    ports.food_inflow += 0.25

    def on_pre_actions(self, state, ext_state, ports, ext_cfg) -> None:
        for i in range(state.n_alive):
            s = int(state.alive_by_id[i])
            ports.ext_harvest_mult[s] *= ext_cfg["harvest_mult"]
            ports.ext_move_cost_mult[s] *= ext_cfg["move_cost_mult"]

    def on_post_actions(self, state, ext_state, lifecycle, ports, ext_cfg) -> None:
        if state.config.reproduction.mode == "sexual":
            for i in range(lifecycle.born_count):
                pa = int(lifecycle.bufs.born_parent_a_slot[i])
                pb = int(lifecycle.bufs.born_parent_b_slot[i])
                if int(state.sex[pa]) != 0 or int(state.sex[pb]) != 1:
                    ext_state.meta["born_mother_sex_ok"] = False
        if ext_cfg["food_outflow_post_action"] > 0.0:
            ys, xs = np.nonzero(state.passable & (state.food > 0.0))
            if ys.size > 0:
                y0, x0 = int(ys[0]), int(xs[0])
                take = min(float(state.food[y0, x0]), ext_cfg["food_outflow_post_action"])
                state.food[y0, x0] -= take
                ports.food_outflow += take
                # Also test Hook 5 food_inflow on same tick
                state.food[y0, x0] += 0.1
                ports.food_inflow += 0.1

    def metric_columns(self) -> tuple[str, ...]:
        return ("death_log_cnt",)

    def collect_metrics(self, state, ext_state, ext_cfg) -> dict[str, float | int]:
        return {"death_log_cnt": int(ext_state.arrays["death_log_cnt"][0])}


REGISTRY.register(ObserverProbeExtension())
REGISTRY.register(StressPortsExtension())


def _forkserver_noop_worker(seed: int) -> tuple[int, str]:
    cfg = SimConfig(sim_seed=seed, horizon=15, extensions={"noop": {"enabled": True}})
    st = create_initial_state(cfg)
    run(st, 15)
    return seed, compute_state_hash(st)


def test_c1_ext_clean_config_hash_and_noop_compatibility(tmp_path: Path) -> None:
    """C1-ext: empty extensions omit key in to_dict(); disabled extensions run clean v0.2 bitwise."""
    cfg_clean = SimConfig(sim_seed=17, horizon=40)
    assert "extensions" not in cfg_clean.to_dict()
    h_clean_cfg = cfg_clean.config_hash_sha256()

    cfg_disabled = SimConfig(sim_seed=17, horizon=40, extensions={"noop": {"enabled": False}})
    assert not cfg_disabled.has_active_extensions()

    st_a = create_initial_state(cfg_clean)
    st_b = create_initial_state(cfg_disabled)
    run(st_a, 40)
    run(st_b, 40)
    assert compute_state_hash(st_a) == compute_state_hash(st_b)

    # Clean snapshot must NOT contain 'extensions' or ext_* ledger keys
    _, json_path, _ = save_snapshot(st_a, tmp_path / "clean_snap")
    meta = json.loads(json_path.read_text(encoding="utf-8"))
    assert "extensions" not in meta
    assert "active_extensions" not in meta
    assert "tick_ext_inflow" not in meta["food_ledger"]
    assert "tick_ext_energy_drain" not in meta["energy_ledger"]
    assert cfg_clean.config_hash_sha256() == h_clean_cfg


def test_c3_ext_all_ports_ledgers_eng07_and_parent_invariant(tmp_path: Path) -> None:
    """C3-ext: closed FoodLedger/EnergyLedger under all ports, OUTCOME_DIED_EXT cleanup, mother=parent_a."""
    cfg = SimConfig(
        sim_seed=42,
        horizon=40,
        extensions={
            "stress_ports": {
                "enabled": True,
                "r_mult": 0.9,
                "k_mult": 0.95,
                "met_mult": 1.05,
                "energy_drain": 0.15,
                "mort_hazard": 0.02,
                "harvest_mult": 0.85,
                "move_cost_mult": 1.10,
                "food_inflow_tick": 1.5,
            }
        },
    )
    st = create_initial_state(cfg)
    assert st._ext_runtime is not None
    st._ext_runtime.debug_validate = True

    tracker = DecisionTracker(tracked_ids=[0, 1, 2, 3, 4], max_tracked=16)
    tracker.initialize_from_state(st)
    ee = EventEngine(cfg.events, st.width, st.height)

    total_deaths_ext = 0
    for _ in range(30):
        pf = st.total_food()
        pe = st.total_energy()
        stats = step(st, event_engine=ee, decision_tracker=tracker)
        _assert_closed_ledgers(st, pf, pe)
        total_deaths_ext += stats.deaths_ext
    assert total_deaths_ext > 0
    assert st.extensions["stress_ports"].meta["born_mother_sex_ok"] is True

    # Verify deterministic lethal hazard (1.0) kills all agents, records OUTCOME_DIED_EXT,
    # removes tracked ids from _active_set, and resets cell_head on extinction!
    cfg_kill = SimConfig(
        sim_seed=9,
        horizon=5,
        extensions={"stress_ports": {"enabled": True, "mort_hazard": 1.0}},
    )
    st_k = create_initial_state(cfg_kill)
    tr_k = DecisionTracker(tracked_ids=[0, 1, 2], max_tracked=10)
    tr_k.initialize_from_state(st_k)
    pf = st_k.total_food()
    pe = st_k.total_energy()
    stats_k = step(st_k, decision_tracker=tr_k)
    _assert_closed_ledgers(st_k, pf, pe)
    assert st_k.n_alive == 0
    assert stats_k.deaths_ext == 200
    assert np.all(st_k.cell_head == -1)
    assert len(tr_k._active_set) == 0
    recs = tr_k.last_tick_records()
    assert len(recs) == 3
    assert all(r["outcome"] == "DIED_EXT" for r in recs)
    soa = tr_k.collect_soa()
    assert np.all(soa["outcome_code"] == OUTCOME_DIED_EXT)

    # Verify ext_mate_eligible=False blocks all sexual pairing
    cfg_nomate = SimConfig(
        sim_seed=11,
        horizon=10,
        extensions={"stress_ports": {"enabled": True, "block_mating": True}},
    )
    st_nm = create_initial_state(cfg_nomate)
    for _ in range(10):
        s_nm = step(st_nm)
        assert s_nm.mate_pairs == 0
        assert s_nm.births == 0


def test_c3_ext_snapshot_pool_grow_one_shot_and_branch_attach(tmp_path: Path) -> None:
    """C3-ext: snapshot roundtrip across 2D array pool_grow, ext:* one-shot event, and on_branch_attach."""
    cfg = SimConfig(
        sim_seed=55,
        horizon=60,
        events=[
            EventSpec(
                id="ping_t15",
                type="ext:probe_observer:ping",
                start_tick=15,
                duration=1,
                region={"kind": "all"},
                params={},
            )
        ],
        extensions={"probe_observer": {"enabled": True}},
    )
    cfg.population.pool_capacity = 260
    cfg.population.pool_auto_grow = True
    cfg.population.max_pool_capacity = 2000

    # Continuous run
    st_cont = create_initial_state(cfg)
    ee_cont = EventEngine(cfg.events, st_cont.width, st_cont.height)
    for _ in range(40):
        step(st_cont, event_engine=ee_cont)
    assert st_cont.extensions["probe_observer"].meta["events_seen"] == 1
    assert st_cont.extensions["probe_observer"].arrays["probe_tag"].shape == (st_cont.cap, 2)

    # Split run with snapshot right at tick 15 (after one-shot event)
    st_split = create_initial_state(cfg)
    ee_split = EventEngine(cfg.events, st_split.width, st_split.height)
    for _ in range(15):
        step(st_split, event_engine=ee_split)
    save_snapshot(st_split, tmp_path / "ext_t15")
    st_loaded = load_snapshot(tmp_path / "ext_t15")
    ee_loaded = EventEngine(cfg.events, st_loaded.width, st_loaded.height)
    for _ in range(25):
        step(st_loaded, event_engine=ee_loaded)
    assert compute_state_hash(st_loaded) == compute_state_hash(st_cont)
    assert st_loaded.extensions["probe_observer"].meta["events_seen"] == 1

    # IncompatibleSnapshotError on unauthorized detach
    st_detach = load_snapshot(tmp_path / "ext_t15")
    st_detach.config = SimConfig(sim_seed=55, horizon=60)
    with pytest.raises(IncompatibleSnapshotError):
        reconcile_extensions(st_detach)

    # Counterfactual A/B branch attach from clean v0.2 snapshot + execute_single_run CSV columns
    clean_cfg = SimConfig(sim_seed=77, horizon=20)
    st_base = create_initial_state(clean_cfg)
    run(st_base, 10)
    save_snapshot(st_base, tmp_path / "clean_t10")

    branch_cfg = copy.deepcopy(clean_cfg)
    branch_cfg.horizon = 25
    branch_cfg.extensions = {"probe_observer": {"enabled": True}}
    branch_cfg.validate()
    st_br, rows, manifest = execute_single_run(
        branch_cfg,
        tmp_path / "branch_b",
        experiment_id="v0_branch_test",
        branch_name="B",
        parent_snapshot_prefix=tmp_path / "clean_t10",
        output_format="csv",
    )
    assert "active_extensions" in manifest
    assert "probe_observer" in st_br.extensions
    assert "ext_probe_observer_n_tagged" in rows[0]
    csv_header = (tmp_path / "branch_b" / "metrics.csv").read_text(encoding="utf-8").splitlines()[0]
    assert "ext_probe_observer_n_tagged" in csv_header
    assert "deaths_ext" in csv_header


def test_c4_ext_prng_isolation_domain_separation_composition_and_forkserver(tmp_path: Path) -> None:
    """C4-ext: observer extension leaves core state & rng_states bitwise untouched; domain sep; composition; forkserver."""
    # 1. Domain separation
    for seed in (0, 42, 999):
        for tick in (0, 1, 50):
            assert ext_global_u64(np.uint64(seed), np.uint64(tick), np.uint64(1), np.uint64(1)) != agent_u64(
                np.uint64(seed), np.uint64(tick), np.uint64(1), np.uint64(1)
            )

    # 2. Observer PRNG isolation
    cfg_a = SimConfig(sim_seed=88, horizon=30)
    cfg_b = SimConfig(sim_seed=88, horizon=30, extensions={"probe_observer": {"enabled": True}})
    st_a = create_initial_state(cfg_a)
    st_b = create_initial_state(cfg_b)
    run(st_a, 30)
    run(st_b, 30)
    assert np.array_equal(st_a.rng_states, st_b.rng_states)
    assert np.array_equal(st_a.energy, st_b.energy)
    assert np.array_equal(st_a.food, st_b.food)
    assert np.array_equal(st_a.genome, st_b.genome)
    assert st_a.n_alive == st_b.n_alive

    # 3. Numerically stable commutative hazard composition (including tiny 1e-15 hazard)
    h1, h2, h3 = 1e-15, 0.2, 0.35
    c_123 = compose_hazard_prob(compose_hazard_prob(h1, h2), h3)
    c_321 = compose_hazard_prob(compose_hazard_prob(h3, h2), h1)
    assert np.isclose(c_123, c_321, rtol=1e-12, atol=0.0)
    assert compose_hazard_prob(0.0, 1e-15) == 1e-15
    assert compose_hazard_prob(1e-15, 1e-15) > 1.999e-15

    # 4. Forkserver multiprocessing via SeriesRunner
    runner = SeriesRunner(tmp_path / "series", n_workers=2, table_format="csv")
    results, _ = runner.map(_forkserver_noop_worker, [1, 2, 3, 4])
    assert len(results) == 4
    assert len({h for _, h in results}) == 4


def test_v0_component_region_and_migration_event() -> None:
    """V0 base EventEngine additions: region.kind='component' and one-shot migration preserving ledgers."""
    cfg = SimConfig.from_yaml("configs/advanced_isolated_island.yaml")
    cfg.sim_seed = 303
    cfg.horizon = 30
    cfg.events = [
        EventSpec(
            id="mig_t10",
            type="migration",
            start_tick=10,
            duration=1,
            region={"kind": "component", "target": "mainland"},
            params={
                "target_region": {"kind": "component", "target": "island"},
                "count": 4,
                "only_healthy": False,
            },
        )
    ]
    cfg.validate()
    st = create_initial_state(cfg)
    main_mask = resolve_component_mask("mainland", st.component_id, st.passable)
    isl_mask = resolve_component_mask("island", st.component_id, st.passable)
    assert np.any(main_mask) and np.any(isl_mask) and not np.any(main_mask & isl_mask)

    ee = EventEngine(cfg.events, st.width, st.height)
    for _ in range(9):
        pf, pe = st.total_food(), st.total_energy()
        step(st, event_engine=ee)
        _assert_closed_ledgers(st, pf, pe)

    def _count_in(mask: np.ndarray) -> int:
        return int(np.sum(st.agent_count[mask]))

    main_before = _count_in(main_mask)
    isl_before = _count_in(isl_mask)
    assert main_before >= 4

    pf, pe = st.total_food(), st.total_energy()
    step(st, event_engine=ee)
    _assert_closed_ledgers(st, pf, pe)
    assert "mig_t10" in st.applied_one_shot_events
    # Exact agent_count consistency with x, y
    recomputed = np.zeros_like(st.agent_count)
    for i in range(st.n_alive):
        s = int(st.alive_by_id[i])
        recomputed[int(st.y[s]), int(st.x[s])] += 1
    assert np.array_equal(st.agent_count, recomputed)
    # Island gained migrants (accounting for any same-tick births/deaths on tick 10)
    assert _count_in(isl_mask) >= isl_before + 1 or isl_before == 0


def test_c3_ext_two_step_drain_boundary_hook5_food_and_debug_conservation(tmp_path: Path) -> None:
    """C3-ext: exact two-step e <= cost + drain boundary (DIED_EXT, not STARV), Hook 5 food_in/outflow, debug guards."""
    cfg = SimConfig(
        sim_seed=13,
        horizon=5,
        extensions={
            "stress_ports": {
                "enabled": True,
                "energy_drain": 2.0,
                "food_outflow_post_action": 0.5,
            }
        },
    )
    st = create_initial_state(cfg)
    assert st._ext_runtime is not None
    st._ext_runtime.debug_validate = True
    # Set all alive agents so e > base_cost (~0.4) but e - base_cost <= 2.0 (exact Step 2 drain death!)
    for i in range(st.n_alive):
        s = int(st.alive_by_id[i])
        st.energy[s] = 1.5
    tracker = DecisionTracker(tracked_ids=[0, 1], max_tracked=8)
    tracker.initialize_from_state(st)

    pf, pe = st.total_food(), st.total_energy()
    stats = step(st, decision_tracker=tracker)
    _assert_closed_ledgers(st, pf, pe)
    assert st.n_alive == 0
    assert stats.deaths_starvation == 0
    assert stats.deaths_ext == 200
    assert st.energy_ledger.tick_death_loss == 0.0
    assert st.energy_ledger.tick_ext_energy_drain > 0.0
    assert st.food_ledger.tick_ext_inflow > 0.0
    assert st.food_ledger.tick_ext_outflow > 0.0
    recs = tracker.last_tick_records()
    assert len(recs) == 2
    assert all(r["outcome"] == "DIED_EXT" for r in recs)

    # _summarize_demographics must include deaths_ext in total_deaths and mean_age_at_death
    dem = _summarize_demographics([stats], horizon=1)
    assert dem["total_deaths"] == 200
    assert dem["ext_death_share"] == 1.0
    assert dem["mean_age_at_death"] == round(stats.death_age_sum / 200.0, 2)

    # write_metrics_csv must accept rows with extension columns without crashing
    row = extract_metrics_row(st, stats)
    write_metrics_csv([row], tmp_path / "metrics_compat.csv")
    assert (tmp_path / "metrics_compat.csv").is_file()

    # Optional Parquet check when Polars is installed (including extinction tick)
    if has_polars():
        _, _, _ = execute_single_run(
            cfg,
            tmp_path / "parquet_extinct",
            experiment_id="pq_ext",
            branch_name="A",
            output_format="parquet",
        )
        assert (tmp_path / "parquet_extinct" / "metrics.parquet").is_file()


def test_regressions_explicit_ext_runtime_pool_grow_snapshot_errors_and_validation(tmp_path: Path) -> None:
    """Regressions: P0 explicit ext_runtime + pool_auto_grow; P1 IncompatibleSnapshotError; strict bool enabled."""
    # 1. Explicit ext_runtime with state._ext_runtime=None across pool_auto_grow
    cfg_g = SimConfig(sim_seed=42, horizon=40, extensions={"genetics_ext": {"enabled": True}})
    cfg_g.genetics.inbreeding_effect_mode = "off"
    cfg_g.population.pool_capacity = 220
    cfg_g.population.pool_auto_grow = True
    cfg_g.population.max_pool_capacity = 2000
    st_g = create_initial_state(cfg_g)
    rt_g = build_extension_runtime(st_g, debug_validate=True)
    st_g._ext_runtime = None
    for _ in range(30):
        pf, pe = st_g.total_food(), st_g.total_energy()
        step(st_g, ext_runtime=rt_g)
        _assert_closed_ledgers(st_g, pf, pe)
    assert st_g.cap > 220
    assert rt_g.ports.cap == st_g.cap

    # 2. IncompatibleSnapshotError for unregistered extension, ext_id mismatch, and state_schema_version mismatch
    cfg_snap = SimConfig(sim_seed=3, horizon=5, extensions={"noop": {"enabled": True}})
    st_s = create_initial_state(cfg_snap)
    save_snapshot(st_s, tmp_path / "base_noop")
    orig_meta = json.loads((tmp_path / "base_noop.json").read_text(encoding="utf-8"))

    # 2a. Unregistered extension
    bad_unreg = copy.deepcopy(orig_meta)
    bad_unreg["config"]["extensions"] = {"unregistered_ext": {"enabled": True}}
    bad_unreg["extensions"] = {"unregistered_ext": bad_unreg["extensions"]["noop"]}
    bad_unreg["extensions"]["unregistered_ext"]["name"] = "unregistered_ext"
    (tmp_path / "bad_unreg.json").write_text(json.dumps(bad_unreg), encoding="utf-8")
    (tmp_path / "bad_unreg.npz").write_bytes((tmp_path / "base_noop.npz").read_bytes())
    with pytest.raises(IncompatibleSnapshotError):
        load_snapshot(tmp_path / "bad_unreg")

    # 2b. ext_id mismatch
    bad_id = copy.deepcopy(orig_meta)
    bad_id["extensions"]["noop"]["ext_id"] = 12345
    (tmp_path / "bad_id.json").write_text(json.dumps(bad_id), encoding="utf-8")
    (tmp_path / "bad_id.npz").write_bytes((tmp_path / "base_noop.npz").read_bytes())
    with pytest.raises(IncompatibleSnapshotError, match="ext_id"):
        load_snapshot(tmp_path / "bad_id")

    # 2c. state_schema_version mismatch
    bad_ver = copy.deepcopy(orig_meta)
    bad_ver["extensions"]["noop"]["state_schema_version"] = "9.9"
    (tmp_path / "bad_ver.json").write_text(json.dumps(bad_ver), encoding="utf-8")
    (tmp_path / "bad_ver.npz").write_bytes((tmp_path / "base_noop.npz").read_bytes())
    with pytest.raises(IncompatibleSnapshotError, match="state_schema_version"):
        load_snapshot(tmp_path / "bad_ver")

    # 3. enabled must be strict bool ("false" string must NOT silently enable!)
    cfg_str_en = SimConfig(sim_seed=1, horizon=5, extensions={"noop": {"enabled": "false"}})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="must be a bool"):
        cfg_str_en.validate()


def test_c4_ext_runtime_multi_extension_composition_and_manifest_check() -> None:
    """C4-ext: runtime composition of 2 & 3 extensions is order-invariant + active_extensions manifest guard."""

    class _CompExt(SimulationExtension):
        def __init__(self, name: str, ext_id: int, priority: int, met: float, drain: float, haz: float) -> None:
            self.name = name
            self.ext_id = ext_id
            self.priority = priority
            self._met = met
            self._drain = drain
            self._haz = haz

        def on_pre_metabolism(self, state, ext_state, ports, ext_cfg) -> None:
            for i in range(state.n_alive):
                s = int(state.alive_by_id[i])
                ports.ext_met_mult[s] *= self._met
                ports.ext_energy_drain[s] += self._drain
                ports.ext_mort_hazard[s] = compose_hazard_prob(ports.ext_mort_hazard[s], self._haz)

    e1 = _CompExt("comp_a", 711, 210, 1.10, 0.05, 1e-15)
    e2 = _CompExt("comp_b", 712, 220, 1.25, 0.12, 0.15)
    e3 = _CompExt("comp_c", 713, 230, 0.95, 0.03, 0.25)

    cfg = SimConfig(sim_seed=99, horizon=5)
    st_fwd = create_initial_state(cfg)
    st_rev = create_initial_state(cfg)
    for st in (st_fwd, st_rev):
        for ex in (e1, e2, e3):
            st.extensions[ex.name] = ex.create_state(st, {})

    rt_fwd = ExtensionRuntime([(e1, {}), (e2, {}), (e3, {})], st_fwd.height, st_fwd.width, st_fwd.cap, debug_validate=True)
    # Reverse priorities to test opposite execution order
    e1_r = _CompExt("comp_a", 711, 230, 1.10, 0.05, 1e-15)
    e2_r = _CompExt("comp_b", 712, 220, 1.25, 0.12, 0.15)
    e3_r = _CompExt("comp_c", 713, 210, 0.95, 0.03, 0.25)
    rt_rev = ExtensionRuntime([(e1_r, {}), (e2_r, {}), (e3_r, {})], st_rev.height, st_rev.width, st_rev.cap, debug_validate=True)

    rt_fwd.run_pre_metabolism(st_fwd)
    rt_rev.run_pre_metabolism(st_rev)
    slots = st_fwd.alive_by_id[: st_fwd.n_alive]
    assert np.allclose(rt_fwd.ports.ext_met_mult[slots], rt_rev.ports.ext_met_mult[slots], rtol=1e-12, atol=0.0)
    assert np.allclose(rt_fwd.ports.ext_energy_drain[slots], rt_rev.ports.ext_energy_drain[slots], rtol=1e-12, atol=0.0)
    assert np.allclose(rt_fwd.ports.ext_mort_hazard[slots], rt_rev.ports.ext_mort_hazard[slots], rtol=1e-12, atol=0.0)

    # Active extensions manifest comparison (ADR-0003 §3.7)
    m_a = {"active_extensions": [{"name": "virology", "ext_id": 1, "version": "1.0.0", "state_schema_version": "1.0", "config_sha256": "aaa"}]}
    m_b = {"active_extensions": [{"name": "virology", "ext_id": 1, "version": "1.0.0", "state_schema_version": "1.0", "config_sha256": "aaa"}]}
    m_c = {"active_extensions": [{"name": "virology", "ext_id": 1, "version": "1.0.0", "state_schema_version": "1.0", "config_sha256": "bbb"}]}
    assert verify_paired_manifests_extensions(m_a, m_b)["matched"] is True
    assert compare_active_extensions(m_a, m_c, raise_on_mismatch=False)["matched"] is False
    with pytest.raises(ValueError, match="Active extensions mismatch"):
        verify_paired_manifests_extensions(m_a, m_c)


def test_c1_ext_clean_multiseed_with_drought_and_climate_shift() -> None:
    """C1-ext: multi-seed bitwise match (extensions={} vs disabled noop) under drought + climate_shift."""
    for seed in (101, 202, 303):
        events = [
            EventSpec(
                id="dr_t10",
                type="drought",
                start_tick=10,
                duration=15,
                region={"kind": "all"},
                params={"m_r": 0.4, "m_K": 0.7},
            ),
            EventSpec(
                id="cs_t20",
                type="climate_shift",
                start_tick=20,
                duration=20,
                region={"kind": "all"},
                params={"delta_t": 4.0, "delta_m": -0.2},
            ),
        ]
        cfg_clean = SimConfig(sim_seed=seed, horizon=50, events=copy.deepcopy(events))
        cfg_dis = SimConfig(
            sim_seed=seed,
            horizon=50,
            events=copy.deepcopy(events),
            extensions={"noop": {"enabled": False}},
        )
        st1 = create_initial_state(cfg_clean)
        st2 = create_initial_state(cfg_dis)
        run(st1, 50)
        run(st2, 50)
        assert compute_state_hash(st1) == compute_state_hash(st2)
