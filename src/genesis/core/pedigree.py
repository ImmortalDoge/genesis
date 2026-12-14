"""Flat PedigreeTable, exact tabular @njit IBD coancestry (F and r, depth D<=5), and scipy.sparse CSR export."""

from __future__ import annotations

import math

import numba as nb
import numpy as np
from scipy import sparse

PEDIGREE_MAX_ID = (1 << 31) - 1  # int32 guard
IBD_BUF_CAP = 128  # Max nodes for depth D=5: 2 * (2^6 - 1) = 126 < 128


@nb.njit(fastmath=False, parallel=False, cache=True)
def _bsearch_i32(arr: np.ndarray, n: int, key: int) -> int:
    lo = 0
    hi = n - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = int(arr[mid])
        if v == key:
            return mid
        if v < key:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@nb.njit(fastmath=False, parallel=False, cache=True)
def _collect_ancestors_bfs(
    root_id: int,
    ped_parent_a: np.ndarray,
    ped_parent_b: np.ndarray,
    max_depth: int,
    out_ids: np.ndarray,
    out_depths: np.ndarray,
) -> int:
    """BFS upward from `root_id` up to `max_depth` (<=5), collecting unique ancestor IDs (max 63)."""
    out_ids[0] = np.int32(root_id)
    out_depths[0] = np.int8(0)
    n = 1
    head = 0
    while head < n:
        nid = int(out_ids[head])
        dep = int(out_depths[head])
        head += 1
        if dep >= max_depth:
            continue
        pa = int(ped_parent_a[nid])
        if pa >= 0:
            found = False
            for k in range(n):
                if int(out_ids[k]) == pa:
                    found = True
                    break
            if not found and n < 64:
                out_ids[n] = np.int32(pa)
                out_depths[n] = np.int8(dep + 1)
                n += 1
        pb = int(ped_parent_b[nid])
        if pb >= 0:
            found = False
            for k in range(n):
                if int(out_ids[k]) == pb:
                    found = True
                    break
            if not found and n < 64:
                out_ids[n] = np.int32(pb)
                out_depths[n] = np.int8(dep + 1)
                n += 1
    return n


@nb.njit(fastmath=False, parallel=False, cache=True)
def _insertion_sort_i32(arr: np.ndarray, n: int) -> None:
    for i in range(1, n):
        key = arr[i]
        j = i - 1
        while j >= 0 and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key


@nb.njit(fastmath=False, parallel=False, cache=True)
def compute_coancestry_njit(
    id_a: int,
    id_b: int,
    ped_parent_a: np.ndarray,
    ped_parent_b: np.ndarray,
    ped_f: np.ndarray,
    max_depth: int,
    ibd_nodes: np.ndarray,
    ibd_phi: np.ndarray,
) -> tuple[float, float]:
    """Exact tabular coancestry (F_child = phi(a,b)) and Wright relatedness r(a,b) in @njit.

    Features:
      - Zero heap allocation (reuses `ibd_nodes[128]` and `ibd_phi[128, 128]`).
      - Fast O(1) rejection when ancestor sets up to `max_depth` do not intersect.
      - Common-ancestor subgraph pruning (retains only id_a, id_b, common ancestors, and paths to them).
      - Exact handling of both sexual diploid parents and asexual clones (`pb == -1`, r = 1.0).

    Returns `(f_child, relatedness_r)`.
    """
    if id_a < 0 or id_b < 0:
        return 0.0, 0.0
    if id_a == id_b:
        fa = float(ped_f[id_a])
        return 0.5 * (1.0 + fa), 1.0

    # Local fixed-size stack arrays (<= 64 elements for D <= 5)
    anc_a = np.empty(64, dtype=np.int32)
    dep_a = np.empty(64, dtype=np.int8)
    anc_b = np.empty(64, dtype=np.int32)
    dep_b = np.empty(64, dtype=np.int8)

    n_a = _collect_ancestors_bfs(id_a, ped_parent_a, ped_parent_b, max_depth, anc_a, dep_a)
    n_b = _collect_ancestors_bfs(id_b, ped_parent_a, ped_parent_b, max_depth, anc_b, dep_b)

    # Sort both ancestor lists ascending so topological propagation & intersection are O(n)
    _insertion_sort_i32(anc_a, n_a)
    _insertion_sort_i32(anc_b, n_b)

    keep_a = np.zeros(n_a, dtype=np.bool_)
    keep_b = np.zeros(n_b, dtype=np.bool_)

    # Two-pointer intersection of sorted anc_a and anc_b
    ia = 0
    ib = 0
    has_common = False
    while ia < n_a and ib < n_b:
        va = int(anc_a[ia])
        vb = int(anc_b[ib])
        if va == vb:
            keep_a[ia] = True
            keep_b[ib] = True
            has_common = True
            ia += 1
            ib += 1
        elif va < vb:
            ia += 1
        else:
            ib += 1

    if not has_common:
        return 0.0, 0.0

    # Propagate reachability downward in topological order (ascending ID => parents precede children):
    # a node is kept if it is a common ancestor OR has a kept parent.
    for i in range(n_a):
        if keep_a[i]:
            continue
        nid = int(anc_a[i])
        pa = int(ped_parent_a[nid])
        if pa >= 0:
            p_idx = _bsearch_i32(anc_a, n_a, pa)
            if p_idx >= 0 and keep_a[p_idx]:
                keep_a[i] = True
                continue
        pb = int(ped_parent_b[nid])
        if pb >= 0:
            p_idx = _bsearch_i32(anc_a, n_a, pb)
            if p_idx >= 0 and keep_a[p_idx]:
                keep_a[i] = True

    for i in range(n_b):
        if keep_b[i]:
            continue
        nid = int(anc_b[i])
        pa = int(ped_parent_a[nid])
        if pa >= 0:
            p_idx = _bsearch_i32(anc_b, n_b, pa)
            if p_idx >= 0 and keep_b[p_idx]:
                keep_b[i] = True
                continue
        pb = int(ped_parent_b[nid])
        if pb >= 0:
            p_idx = _bsearch_i32(anc_b, n_b, pb)
            if p_idx >= 0 and keep_b[p_idx]:
                keep_b[i] = True

    # Always keep id_a and id_b (they are guaranteed kept when has_common is True, but enforce explicitly)
    idx_ra = _bsearch_i32(anc_a, n_a, id_a)
    if idx_ra >= 0:
        keep_a[idx_ra] = True
    idx_rb = _bsearch_i32(anc_b, n_b, id_b)
    if idx_rb >= 0:
        keep_b[idx_rb] = True

    # Two-pointer sorted merge of kept nodes into ibd_nodes[:K] (already topologically sorted!)
    k_cnt = 0
    ia = 0
    ib = 0
    while ia < n_a or ib < n_b:
        while ia < n_a and not keep_a[ia]:
            ia += 1
        while ib < n_b and not keep_b[ib]:
            ib += 1
        if ia >= n_a and ib >= n_b:
            break
        if ib >= n_b:
            val = anc_a[ia]
            ia += 1
        elif ia >= n_a:
            val = anc_b[ib]
            ib += 1
        else:
            va = int(anc_a[ia])
            vb = int(anc_b[ib])
            if va < vb:
                val = anc_a[ia]
                ia += 1
            elif vb < va:
                val = anc_b[ib]
                ib += 1
            else:
                val = anc_a[ia]
                ia += 1
                ib += 1
        ibd_nodes[k_cnt] = val
        k_cnt += 1

    # Map parents into [0, k_cnt) indices once
    pa_idx = np.empty(k_cnt, dtype=np.int16)
    pb_idx = np.empty(k_cnt, dtype=np.int16)
    is_clone = np.empty(k_cnt, dtype=np.bool_)

    for i in range(k_cnt):
        nid = int(ibd_nodes[i])
        pa = int(ped_parent_a[nid])
        pb = int(ped_parent_b[nid])
        is_clone[i] = pa >= 0 and pb == -1
        pa_idx[i] = np.int16(_bsearch_i32(ibd_nodes, k_cnt, pa)) if pa >= 0 else np.int16(-1)
        pb_idx[i] = np.int16(_bsearch_i32(ibd_nodes, k_cnt, pb)) if pb >= 0 else np.int16(-1)

    # Tabular coancestry DP in ascending topological order
    for i in range(k_cnt):
        nid = int(ibd_nodes[i])
        pai = int(pa_idx[i])
        pbi = int(pb_idx[i])
        cached_f = float(ped_f[nid])
        if is_clone[i]:
            if pai >= 0:
                self_phi = ibd_phi[pai, pai]
                cached_phi = 0.5 * (1.0 + cached_f)
                ibd_phi[i, i] = cached_phi if cached_phi > self_phi else self_phi
            else:
                ibd_phi[i, i] = 0.5 * (1.0 + cached_f)
        elif pai >= 0 and pbi >= 0:
            # Never lose cached ped_f when an ancestor of (pa, pb) was pruned or beyond max_depth
            f_dp = ibd_phi[pai, pbi]
            f_eff = cached_f if cached_f > f_dp else f_dp
            ibd_phi[i, i] = 0.5 * (1.0 + f_eff)
        else:
            ibd_phi[i, i] = 0.5 * (1.0 + cached_f)

        for j in range(i + 1, k_cnt):
            paj = int(pa_idx[j])
            pbj = int(pb_idx[j])
            if is_clone[j]:
                val_phi = ibd_phi[i, paj] if paj >= 0 else 0.0
            else:
                va_phi = ibd_phi[i, paj] if paj >= 0 else 0.0
                vb_phi = ibd_phi[i, pbj] if pbj >= 0 else 0.0
                val_phi = 0.5 * (va_phi + vb_phi)
            ibd_phi[i, j] = val_phi
            ibd_phi[j, i] = val_phi

    pos_a = _bsearch_i32(ibd_nodes, k_cnt, id_a)
    pos_b = _bsearch_i32(ibd_nodes, k_cnt, id_b)
    phi_ab = ibd_phi[pos_a, pos_b]
    f_a_dp = 2.0 * ibd_phi[pos_a, pos_a] - 1.0
    f_b_dp = 2.0 * ibd_phi[pos_b, pos_b] - 1.0
    f_a_cached = float(ped_f[id_a])
    f_b_cached = float(ped_f[id_b])
    f_a = f_a_cached if f_a_cached > f_a_dp else f_a_dp
    f_b = f_b_cached if f_b_cached > f_b_dp else f_b_dp
    if f_a < 0.0:
        f_a = 0.0
    if f_b < 0.0:
        f_b = 0.0
    denom = math.sqrt((1.0 + f_a) * (1.0 + f_b))
    r_ab = (2.0 * phi_ab / denom) if denom > 0.0 else 0.0
    if r_ab > 1.0:
        r_ab = 1.0
    return phi_ab, r_ab


def export_pedigree_dag_csr(
    ped_parent_a: np.ndarray,
    ped_parent_b: np.ndarray,
    next_agent_id: int,
) -> sparse.csr_matrix:
    """Export directed pedigree DAG (parent -> child) as scipy.sparse.csr_matrix of shape (N, N)."""
    n = int(next_agent_id)
    if n <= 0:
        return sparse.csr_matrix((0, 0), dtype=np.float32)
    pa = ped_parent_a[:n]
    pb = ped_parent_b[:n]
    cids = np.arange(n, dtype=np.int32)

    ma = pa >= 0
    mb = pb >= 0
    rows = np.concatenate([pa[ma], pb[mb]])
    cols = np.concatenate([cids[ma], cids[mb]])
    data = np.ones(rows.shape[0], dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
