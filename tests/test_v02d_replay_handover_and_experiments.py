"""v0.2d acceptance tests: replay v2.0 (GNS2/GNR2/GNF2/GND2), Handover 1->2 CSR export, SeriesRunner auto, E8-E11 smoke."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import sparse

from genesis import MODEL_ID, REPLAY_FORMAT_VERSION, SCHEMA_VERSION, SEMANTICS_VERSION
from genesis.config import SimConfig
from genesis.core.decision_log import (
    DECISIONS_BIN_VERSION,
    DECISIONS_MAGIC,
    OUTCOME_REPRODUCE_PARTNER,
    load_decision_log,
)
from genesis.core.engine import run
from genesis.core.pedigree import IBD_BUF_CAP, compute_coancestry_njit
from genesis.core.state import create_initial_state
from genesis.experiments import (
    SeriesRunner,
    execute_single_run,
    run_e8_inbreeding,
    run_e9_repro_strategy,
    run_e10_pheromones,
    run_e11_aging_grandmother,
)
from genesis.handover import HANDOVER_VERSION, export_handover_1_to_2
from genesis.replay import (
    FRAME_FLAG_HAS_TRAIL,
    FRAMES_MAGIC,
    ROSTER_MAGIC,
    STATIC_MAGIC,
    ReplayReader,
)


def test_replay_v2_binary_and_jsonl_roundtrip_with_trail_and_v2_roster(tmp_path: Path) -> None:
    """Verify GNS2/GNR2/GNF2/GND2 encoding/decoding for both bin and jsonl, uint16 genome[0..6], F, sex, load, trail."""
    assert SCHEMA_VERSION == "2.0"
    assert SEMANTICS_VERSION == "2.0"
    assert REPLAY_FORMAT_VERSION == "2.0"
    assert MODEL_ID == "genesis-epoch1-v0.2"
    assert STATIC_MAGIC == b"GNS2"
    assert ROSTER_MAGIC == b"GNR2"
    assert FRAMES_MAGIC == b"GNF2"
    assert DECISIONS_MAGIC == b"GND2" and DECISIONS_BIN_VERSION == 2

    cfg = SimConfig(sim_seed=17, horizon=40)
    run_bin = tmp_path / "run_bin"
    run_jsonl = tmp_path / "run_jsonl"

    execute_single_run(
        cfg,
        run_dir=run_bin,
        experiment_id="v2_bin",
        record_replay=True,
        replay_stride=1,
        decisions_format="bin",
        track_all=True,
    )
    execute_single_run(
        cfg,
        run_dir=run_jsonl,
        experiment_id="v2_jsonl",
        record_replay=True,
        replay_stride=1,
        decisions_format="jsonl",
        track_all=True,
    )

    rdr_bin = ReplayReader(run_bin)
    rdr_jsonl = ReplayReader(run_jsonl)
    meta = rdr_bin.meta
    assert meta["replay_format_version"] == "2.0"
    assert meta["trail_scale"] == cfg.pheromones.trail_max
    assert meta["pheromones_enabled"] is True

    # GNR2 roster checks: 7 genes, 2 parents, inbreeding_f_q, sex, n_hom, n_het
    roster = rdr_bin.read_roster()
    for k in range(7):
        assert f"genome_q_{k}" in roster
    for col in ("parent_a_id", "parent_b_id", "inbreeding_f_q", "sex", "n_hom", "n_het"):
        assert col in roster
    assert roster["agent_id"].size > cfg.population.initial_count

    # GNF2 frames checks: trail_q layer present and quantized in [0, 65535]
    frames = rdr_bin.read_frames()["frames"]
    assert len(frames) == 41  # tick 0..40
    assert frames[-1]["frame_flags"] & FRAME_FLAG_HAS_TRAIL
    assert frames[-1]["trail_q"] is not None
    assert int(np.max(frames[-1]["trail_q"])) > 0

    # GND2 bin vs jsonl exact column equivalence including u_share and share_target_id
    d_bin = rdr_bin.read_decisions()
    d_js = rdr_jsonl.read_decisions()
    assert "u_share" in d_bin and "share_target_id" in d_bin
    assert d_bin["tick"].shape == d_js["tick"].shape
    assert np.array_equal(d_bin["share_target_id"], d_js["share_target_id"])
    assert np.allclose(d_bin["u_share"], d_js["u_share"], equal_nan=True, rtol=1e-5, atol=1e-6)
    # Sexual births must log OUTCOME_REPRODUCE_PARTNER (8) for the second parent
    assert int(np.sum(d_bin["outcome_code"] == OUTCOME_REPRODUCE_PARTNER)) > 0


def test_handover_1_to_2_export_and_kinship_csr_accuracy(tmp_path: Path) -> None:
    """Export Handover 1->2 bundle and verify world_state.npz, pedigree_dag_csr, and exact alive_kinship_csr."""
    cfg = SimConfig(sim_seed=29, horizon=120)
    state = create_initial_state(cfg)
    run(state, 120)
    assert state.n_alive > 0

    out_dir = tmp_path / "handover_bundle"
    meta = export_handover_1_to_2(state, out_dir, r_min=0.125)
    assert meta["handover_version"] == HANDOVER_VERSION
    assert meta["n_alive"] == state.n_alive
    assert meta["next_agent_id"] == state.next_agent_id

    meta_disk = json.loads((out_dir / "handover_meta.json").read_text(encoding="utf-8"))
    assert meta_disk == meta

    with np.load(out_dir / "world_state.npz") as ws:
        assert ws["trail"].shape == (state.height, state.width)
        assert ws["genome"].shape == (state.n_alive, 7)
        assert ws["sex"].shape == (state.n_alive,)
        assert ws["n_hom"].shape == (state.n_alive,)
        assert ws["n_het"].shape == (state.n_alive,)
        alive_ids = ws["agent_id"]

    dag = sparse.load_npz(out_dir / "pedigree_dag_csr.npz")
    assert dag.shape == (state.next_agent_id, state.next_agent_id)
    dag_coo = dag.tocoo()
    assert np.all(dag_coo.row < dag_coo.col)

    kin = sparse.load_npz(out_dir / "alive_kinship_csr.npz")
    assert kin.shape == (state.n_alive, state.n_alive)
    assert kin.nnz > 0
    # Strict symmetry & zero diagonal & all entries >= r_min
    diff = (kin - kin.T).tocoo()
    assert diff.nnz == 0
    assert np.all(kin.diagonal() == 0.0)
    assert np.all(kin.data >= 0.125 - 1e-6)

    # Spot-check 20 stored kinship edges against direct compute_coancestry_njit
    kin_coo = kin.tocoo()
    nodes = np.empty(IBD_BUF_CAP, dtype=np.int32)
    phi = np.empty((IBD_BUF_CAP, IBD_BUF_CAP), dtype=np.float64)
    for k in range(min(20, kin_coo.nnz)):
        i, j, val = int(kin_coo.row[k]), int(kin_coo.col[k]), float(kin_coo.data[k])
        _, r_exact = compute_coancestry_njit(
            int(alive_ids[i]),
            int(alive_ids[j]),
            state.ped_parent_a,
            state.ped_parent_b,
            state.ped_f,
            cfg.genetics.ibd_max_depth,
            nodes,
            phi,
        )
        assert math.isclose(val, r_exact, rel_tol=1e-5, abs_tol=1e-5)


def test_series_runner_auto_default_and_e8_e9_e10_e11_smoke(tmp_path: Path) -> None:
    """Verify SeriesRunner inherits lab_settings table_format and end-to-end smoke execution of E8..E11."""
    from genesis.settings import load_lab_settings

    sr = SeriesRunner(tmp_path / "sr_check", n_workers=1)
    assert sr.table_format == load_lab_settings().tools.table_format

    rep_e8 = run_e8_inbreeding(
        tmp_path / "e8",
        seeds=[1, 2],
        horizon=60,
        arms=("off", "recessive_load", "avoid_close_kin"),
        n_workers=1,
    )
    assert rep_e8["experiment"] == "E8_inbreeding_and_purging"
    assert (tmp_path / "e8" / "runs.csv").is_file()

    rep_e9 = run_e9_repro_strategy(
        tmp_path / "e9",
        seeds=[1, 2],
        horizon=60,
        presets=("north_south_gradient", "uniform_control"),
        n_workers=1,
    )
    assert rep_e9["experiment"] == "E9_repro_strategy_r_vs_K"
    assert (tmp_path / "e9" / "runs.csv").is_file()

    rep_e10 = run_e10_pheromones(
        tmp_path / "e10",
        seeds=[1, 2],
        fork_tick=20,
        drought_dur=15,
        post_ticks=20,
        n_workers=1,
    )
    assert rep_e10["experiment"] == "E10_pheromone_proto_roads"
    assert (tmp_path / "e10" / "runs.csv").is_file()

    rep_e11 = run_e11_aging_grandmother(
        tmp_path / "e11",
        seeds=[1, 2],
        horizon=60,
        n_workers=1,
    )
    assert rep_e11["experiment"] == "E11_aging_grandmother"
    assert (tmp_path / "e11" / "runs.csv").is_file()
    assert "juvenile_survival_rate" in rep_e11["slices"]["pheromones_off"]


def test_cli_handover_subcommand_end_to_end(tmp_path: Path) -> None:
    """Regression test (P0-1): `genesis handover --snapshot ... --out ...` works via CLI without NameError."""
    from genesis.cli import main as cli_main
    from genesis.storage import save_snapshot

    cfg = SimConfig(sim_seed=19, horizon=30)
    st = create_initial_state(cfg)
    run(st, 30)
    snap_prefix = tmp_path / "snap30"
    save_snapshot(st, snap_prefix)

    out_dir = tmp_path / "cli_handover"
    cli_main(["handover", "--snapshot", str(snap_prefix), "--out", str(out_dir), "--r-min", "0.125"])
    assert (out_dir / "handover_meta.json").is_file()
    assert (out_dir / "world_state.npz").is_file()
    assert (out_dir / "pedigree_dag_csr.npz").is_file()
    assert (out_dir / "alive_kinship_csr.npz").is_file()
