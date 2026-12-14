"""v0.2b acceptance tests: PedigreeTable, exact @njit tabular IBD (F and r), snapshot round-trip, and CSR export."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from genesis.config import SimConfig
from genesis.core.engine import run
from genesis.core.pedigree import IBD_BUF_CAP, compute_coancestry_njit, export_pedigree_dag_csr
from genesis.core.state import compute_state_hash, create_initial_state
from genesis.storage import load_snapshot, save_snapshot


def _make_ped(cap: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pa = np.full(cap, -1, dtype=np.int32)
    pb = np.full(cap, -1, dtype=np.int32)
    pf = np.zeros(cap, dtype=np.float32)
    nodes = np.empty(IBD_BUF_CAP, dtype=np.int32)
    phi = np.empty((IBD_BUF_CAP, IBD_BUF_CAP), dtype=np.float64)
    return pa, pb, pf, nodes, phi


def _add_sexual(
    cid: int,
    a: int,
    b: int,
    pa: np.ndarray,
    pb: np.ndarray,
    pf: np.ndarray,
    nodes: np.ndarray,
    phi: np.ndarray,
    depth: int = 5,
) -> float:
    f_c, _ = compute_coancestry_njit(a, b, pa, pb, pf, depth, nodes, phi)
    pa[cid] = a
    pb[cid] = b
    pf[cid] = np.float32(f_c)
    return float(f_c)


def _add_clone(cid: int, parent: int, pa: np.ndarray, pb: np.ndarray, pf: np.ndarray) -> None:
    pa[cid] = parent
    pb[cid] = -1
    pf[cid] = pf[parent]


def test_pedigree_ibd_analytical_identities() -> None:
    """Verify exact F_child and Wright relatedness r against textbook analytical formulas."""
    pa, pb, pf, nodes, phi = _make_ped()

    # Founders 0, 1, 2, 3 (unrelated)
    f01, r01 = compute_coancestry_njit(0, 1, pa, pb, pf, 5, nodes, phi)
    assert f01 == 0.0 and r01 == 0.0

    # Full siblings 4 and 5 (parents 0, 1)
    assert _add_sexual(4, 0, 1, pa, pb, pf, nodes, phi) == 0.0
    assert _add_sexual(5, 0, 1, pa, pb, pf, nodes, phi) == 0.0
    f_fs, r_fs = compute_coancestry_njit(4, 5, pa, pb, pf, 5, nodes, phi)
    assert math.isclose(f_fs, 0.25, abs_tol=1e-12)
    assert math.isclose(r_fs, 0.50, abs_tol=1e-12)

    # Parent-offspring (0 and 4)
    f_po, r_po = compute_coancestry_njit(0, 4, pa, pb, pf, 5, nodes, phi)
    assert math.isclose(f_po, 0.25, abs_tol=1e-12)
    assert math.isclose(r_po, 0.50, abs_tol=1e-12)

    # Half siblings: 6 has parents (0, 2); compare 4 (0, 1) and 6 (0, 2)
    assert _add_sexual(6, 0, 2, pa, pb, pf, nodes, phi) == 0.0
    f_hs, r_hs = compute_coancestry_njit(4, 6, pa, pb, pf, 5, nodes, phi)
    assert math.isclose(f_hs, 0.125, abs_tol=1e-12)
    assert math.isclose(r_hs, 0.25, abs_tol=1e-12)

    # First cousins: 7 = (4, 2), 8 = (5, 3) -> share grandparents (0, 1)
    assert _add_sexual(7, 4, 2, pa, pb, pf, nodes, phi) == 0.0
    assert _add_sexual(8, 5, 3, pa, pb, pf, nodes, phi) == 0.0
    f_fc, r_fc = compute_coancestry_njit(7, 8, pa, pb, pf, 5, nodes, phi)
    assert math.isclose(f_fc, 0.0625, abs_tol=1e-12)
    assert math.isclose(r_fc, 0.125, abs_tol=1e-12)

    # Double first cousins:
    # Two full-sib pairs: (4, 5) from (0,1) and (9, 10) from (2,3).
    # 11 = (4, 9), 12 = (5, 10) -> share all 4 grandparents!
    assert _add_sexual(9, 2, 3, pa, pb, pf, nodes, phi) == 0.0
    assert _add_sexual(10, 2, 3, pa, pb, pf, nodes, phi) == 0.0
    assert _add_sexual(11, 4, 9, pa, pb, pf, nodes, phi) == 0.0
    assert _add_sexual(12, 5, 10, pa, pb, pf, nodes, phi) == 0.0
    f_dfc, r_dfc = compute_coancestry_njit(11, 12, pa, pb, pf, 5, nodes, phi)
    assert math.isclose(f_dfc, 0.125, abs_tol=1e-12)
    assert math.isclose(r_dfc, 0.25, abs_tol=1e-12)


def test_pedigree_ibd_asexual_clones_and_inbred_loops() -> None:
    """Verify asexual clone r = 1.0 and 3-generation inbred loop without double-counting paths."""
    pa, pb, pf, nodes, phi = _make_ped()

    # Asexual clones from founder 0: 1 and 2 are clones of 0, 3 is clone of 1
    _add_clone(1, 0, pa, pb, pf)
    _add_clone(2, 0, pa, pb, pf)
    _add_clone(3, 1, pa, pb, pf)
    _, r01 = compute_coancestry_njit(0, 1, pa, pb, pf, 5, nodes, phi)
    _, r12 = compute_coancestry_njit(1, 2, pa, pb, pf, 5, nodes, phi)
    _, r23 = compute_coancestry_njit(2, 3, pa, pb, pf, 5, nodes, phi)
    assert math.isclose(r01, 1.0, abs_tol=1e-12)
    assert math.isclose(r12, 1.0, abs_tol=1e-12)
    assert math.isclose(r23, 1.0, abs_tol=1e-12)

    # 3-generation repeated full-sib inbreeding loop:
    # Gen 0 founders: 10, 11 (F=0)
    # Gen 1 full sibs: 12=(10,11), 13=(10,11) -> F=0
    # Gen 2 full sibs: 14=(12,13), 15=(12,13) -> F_14 = F_15 = 0.25
    # Gen 3 child: 16=(14,15) -> exact tabular F_16 = phi(14,15) = 0.5*(phi(12,12)+phi(12,13)) = 0.5*(0.5+0.25) = 0.375!
    # Gen 4 child: 17=(14,16) -> phi(14,16) = 0.5*(phi(14,14)+phi(14,15)) = 0.5*(0.625+0.375) = 0.50!
    assert math.isclose(_add_sexual(12, 10, 11, pa, pb, pf, nodes, phi), 0.0, abs_tol=1e-12)
    assert math.isclose(_add_sexual(13, 10, 11, pa, pb, pf, nodes, phi), 0.0, abs_tol=1e-12)
    assert math.isclose(_add_sexual(14, 12, 13, pa, pb, pf, nodes, phi), 0.25, abs_tol=1e-12)
    assert math.isclose(_add_sexual(15, 12, 13, pa, pb, pf, nodes, phi), 0.25, abs_tol=1e-12)
    f_16, r_14_15 = compute_coancestry_njit(14, 15, pa, pb, pf, 5, nodes, phi)
    assert math.isclose(f_16, 0.375, abs_tol=1e-12)
    assert math.isclose(r_14_15, 2.0 * 0.375 / 1.25, abs_tol=1e-12)  # 0.60
    assert math.isclose(_add_sexual(16, 14, 15, pa, pb, pf, nodes, phi), 0.375, abs_tol=1e-12)
    f_17, _ = compute_coancestry_njit(14, 16, pa, pb, pf, 5, nodes, phi)
    assert math.isclose(f_17, 0.50, abs_tol=1e-12)


def test_pedigree_6gen_full_binary_tree_no_buffer_overflow() -> None:
    """Two full 5-deep binary ancestor trees (63 + 63 = 126 <= 128) with shared root at depth 5: zero overflow."""
    pa, pb, pf, nodes, phi = _make_ped(cap=256)
    # Build complete binary tree for A (63 nodes) and B (63 nodes) sharing 1 ancestor at depth 5
    # Level 5 (founders): 0..63 (64 founders; share node 0 between A and B)
    next_id = 64

    def _build_tree(leaves: list[int]) -> int:
        nonlocal next_id
        cur = leaves
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 2):
                cid = next_id
                next_id += 1
                pa[cid] = cur[i]
                pb[cid] = cur[i + 1]
                pf[cid] = np.float32(0.0)
                nxt.append(cid)
            cur = nxt
        return cur[0]

    root_a = _build_tree(list(range(0, 32)))  # 32 leaves -> 63 nodes
    leaves_b = [0] + list(range(32, 63))      # shares founder 0 at depth 5 -> 63 nodes (total 125 unique)
    root_b = _build_tree(leaves_b)

    f_val, r_val = compute_coancestry_njit(root_a, root_b, pa, pb, pf, 5, nodes, phi)
    # Single common founder at depth 5 on both sides: phi = (1/2)^(5+5+1) = 2^-11 = 1/2048
    expected_phi = 0.5**11
    assert math.isclose(f_val, expected_phi, rel_tol=1e-9)
    assert math.isclose(r_val, 2.0 * expected_phi, rel_tol=1e-9)


def test_pedigree_snapshot_roundtrip_and_csr_export(tmp_path: Path) -> None:
    """PedigreeTable round-trips through save/load snapshot and exports clean parent->child CSR DAG."""
    cfg = SimConfig(sim_seed=31, horizon=120)
    state = create_initial_state(cfg)
    run(state, 120)
    assert state.next_agent_id > cfg.population.initial_count

    snap = tmp_path / "ped_snap"
    _, _, h_saved = save_snapshot(state, snap)
    loaded = load_snapshot(snap)
    assert compute_state_hash(loaded) == h_saved
    n = state.next_agent_id
    assert np.array_equal(loaded.ped_parent_a[:n], state.ped_parent_a[:n])
    assert np.array_equal(loaded.ped_parent_b[:n], state.ped_parent_b[:n])
    assert np.array_equal(loaded.ped_f[:n], state.ped_f[:n])

    csr = export_pedigree_dag_csr(state.ped_parent_a, state.ped_parent_b, n)
    assert csr.shape == (n, n)
    # Every edge (parent -> child) must satisfy parent < child (strict topological DAG)
    coo = csr.tocoo()
    assert coo.nnz > 0
    assert np.all(coo.row < coo.col)
    # Each sexual child has 2 incoming edges; founders have 0
    in_deg = np.asarray(csr.sum(axis=0)).ravel()
    assert np.all(in_deg[: cfg.population.initial_count] == 0)
    assert np.all(in_deg[cfg.population.initial_count :] == 2)


def test_pedigree_ibd_preserves_cached_ped_f_on_depth_truncation_and_pruning() -> None:
    """Regression test (P0-3): cached ped_f must not be overwritten when ancestors of (pa, pb) are truncated/pruned."""
    pa, pb, pf, nodes, phi = _make_ped(cap=64)

    # Founders 0, 1 -> full sibs 2=(0,1), 3=(0,1) -> inbred common ancestor C=4=(2,3) with F_4 = 0.25
    assert _add_sexual(2, 0, 1, pa, pb, pf, nodes, phi) == 0.0
    assert _add_sexual(3, 0, 1, pa, pb, pf, nodes, phi) == 0.0
    assert math.isclose(_add_sexual(4, 2, 3, pa, pb, pf, nodes, phi), 0.25, abs_tol=1e-12)

    # Children of C=4 with unrelated founders 5, 6 -> half-sibs 9=(4,5), 10=(4,6)
    _add_sexual(9, 4, 5, pa, pb, pf, nodes, phi)
    _add_sexual(10, 4, 6, pa, pb, pf, nodes, phi)
    # Grandchildren of C=4 (first cousins via inbred grandparent 4): 11=(9,7), 12=(10,8)
    _add_sexual(11, 9, 7, pa, pb, pf, nodes, phi)
    _add_sexual(12, 10, 8, pa, pb, pf, nodes, phi)

    # Exact phi(11, 12) = (1/4)^2 * phi(4, 4) = (1/16) * 0.5 * (1 + 0.25) = 0.0390625
    # At depth=3 (used by ACTION_SHARE), parents 2,3 of C=4 are at depth 3 while founders 0,1 are at depth 4!
    f_d3, r_d3 = compute_coancestry_njit(11, 12, pa, pb, pf, 3, nodes, phi)
    assert math.isclose(f_d3, 0.0390625, abs_tol=1e-12)
    assert math.isclose(r_d3, 0.078125, abs_tol=1e-12)

    # At depth=5: great-great-grandchildren (depth 4 from C=4 -> parents 2,3 at depth 5, founders 0,1 at depth 6)
    _add_sexual(13, 11, 20, pa, pb, pf, nodes, phi)
    _add_sexual(14, 12, 21, pa, pb, pf, nodes, phi)
    _add_sexual(15, 13, 22, pa, pb, pf, nodes, phi)
    _add_sexual(16, 14, 23, pa, pb, pf, nodes, phi)
    f_d5, _ = compute_coancestry_njit(15, 16, pa, pb, pf, 5, nodes, phi)
    expected_deep = (0.5**4) * (0.5**4) * 0.5 * (1.0 + 0.25)
    assert math.isclose(f_d5, expected_deep, rel_tol=1e-9, abs_tol=1e-12)

    # Wright r denominator must preserve cached F_a when id_a is inbred via a non-shared branch
    # 30 = child of inbred C=4 and unrelated 25 -> F_30 = 0
    # 31 = child of full-sibs (2, 3) -> F_31 = 0.25; compare 31 with 32=(2, 26) -> share 2 (and 0,1 at depth 2)
    # Build id_a=40 inbred via (35,36) who share founder 34 (NOT shared with id_b=41) AND also share 2 via 41
    _add_sexual(35, 2, 34, pa, pb, pf, nodes, phi)
    _add_sexual(36, 2, 34, pa, pb, pf, nodes, phi)
    f_40 = _add_sexual(40, 35, 36, pa, pb, pf, nodes, phi)  # F_40 = 0.25 (via both 2 and 34)
    assert math.isclose(f_40, 0.25, abs_tol=1e-12)
    _add_sexual(41, 2, 39, pa, pb, pf, nodes, phi)  # shares ONLY 2 (and 0,1) with 40, NOT 34!
    phi_40_41, r_40_41 = compute_coancestry_njit(40, 41, pa, pb, pf, 5, nodes, phi)
    expected_r = 2.0 * phi_40_41 / math.sqrt((1.0 + 0.25) * 1.0)
    assert math.isclose(r_40_41, expected_r, rel_tol=1e-9, abs_tol=1e-12)
