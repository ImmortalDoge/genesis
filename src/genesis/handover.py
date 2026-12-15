"""Epoch 1 -> Epoch 2 Handover contract (v0.2d): world_state.npz + pedigree_dag_csr.npz + alive_kinship_csr.npz."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from genesis import MODEL_ID, SCHEMA_VERSION, SEMANTICS_VERSION
from genesis.core.pedigree import (
    IBD_BUF_CAP,
    _collect_ancestors_bfs,
    compute_coancestry_njit,
    export_pedigree_dag_csr,
)
from genesis.core.recessive_load import count_hom_het
from genesis.core.state import WorldState, rebuild_bookkeeping

HANDOVER_VERSION = "1.0"


def build_alive_kinship_csr(
    state: WorldState,
    *,
    r_min: float | None = None,
    max_depth: int | None = None,
) -> sparse.csr_matrix:
    """Build symmetric sparse pairwise Wright relatedness matrix r(i, j) >= r_min among alive agents.

    Uses an inverted index `ancestor -> alive indices` so complexity is O(N * k_bar) rather than O(N^2).
    Rows/columns correspond strictly to `state.alive_by_id[:state.n_alive]` (ascending agent_id).
    """
    if (
        state._bookkeeping_n_alive != state.n_alive
        or state._bookkeeping_next_agent_id != state.next_agent_id
    ):
        rebuild_bookkeeping(state)

    n = int(state.n_alive)
    if n == 0:
        return sparse.csr_matrix((0, 0), dtype=np.float32)

    r_thr = float(state.config.kin_altruism.r_min if r_min is None else r_min)
    depth = int(state.config.genetics.ibd_max_depth if max_depth is None else max_depth)

    alive_slots = state.alive_by_id[:n]
    alive_ids = state.agent_id[alive_slots].astype(np.int32)

    # Step 1: inverted index ancestor_id -> list of alive indices [0..n)
    anc_to_alive: dict[int, list[int]] = {}
    anc_buf = np.empty(64, dtype=np.int32)
    dep_buf = np.empty(64, dtype=np.int8)
    for i in range(n):
        aid = int(alive_ids[i])
        cnt = int(
            _collect_ancestors_bfs(
                aid,
                state.ped_parent_a,
                state.ped_parent_b,
                depth,
                anc_buf,
                dep_buf,
            )
        )
        for k in range(cnt):
            anc_id = int(anc_buf[k])
            lst = anc_to_alive.get(anc_id)
            if lst is None:
                anc_to_alive[anc_id] = [i]
            else:
                lst.append(i)

    # Step 2: collect unique candidate pairs (i < j) sharing at least one ancestor
    cand_pairs: set[tuple[int, int]] = set()
    for members in anc_to_alive.values():
        m = len(members)
        if m < 2:
            continue
        for a_pos in range(m):
            ia = members[a_pos]
            for b_pos in range(a_pos + 1, m):
                ib = members[b_pos]
                if ia < ib:
                    cand_pairs.add((ia, ib))
                elif ib < ia:
                    cand_pairs.add((ib, ia))

    # Step 3: compute exact Wright relatedness r(i, j) via @njit compute_coancestry_njit
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    ibd_nodes = np.empty(IBD_BUF_CAP, dtype=np.int32)
    ibd_phi = np.empty((IBD_BUF_CAP, IBD_BUF_CAP), dtype=np.float64)

    for ia, ib in sorted(cand_pairs):
        _, r_val = compute_coancestry_njit(
            int(alive_ids[ia]),
            int(alive_ids[ib]),
            state.ped_parent_a,
            state.ped_parent_b,
            state.ped_f,
            depth,
            ibd_nodes,
            ibd_phi,
        )
        if r_val >= r_thr:
            rows.append(ia)
            cols.append(ib)
            vals.append(float(r_val))
            rows.append(ib)
            cols.append(ia)
            vals.append(float(r_val))

    if not vals:
        return sparse.csr_matrix((n, n), dtype=np.float32)

    return sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(n, n),
    )


def export_handover_1_to_2(
    state: WorldState,
    out_dir: str | Path,
    *,
    r_min: float | None = None,
    max_depth: int | None = None,
) -> dict[str, Any]:
    """Export versioned Epoch 1 -> Epoch 2 Handover bundle (§5.4).

    Writes:
      - `handover_meta.json`
      - `world_state.npz` (static map layers + trail + alive population SoA)
      - `pedigree_dag_csr.npz` (directed parent->child DAG over all born agents)
      - `alive_kinship_csr.npz` (symmetric sparse kinship network r >= r_min among alive agents)
    """
    if (
        state._bookkeeping_n_alive != state.n_alive
        or state._bookkeeping_next_agent_id != state.next_agent_id
    ):
        rebuild_bookkeeping(state)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    n = int(state.n_alive)
    slots = state.alive_by_id[:n]
    r_thr = float(state.config.kin_altruism.r_min if r_min is None else r_min)
    depth = int(state.config.genetics.ibd_max_depth if max_depth is None else max_depth)

    n_hom = np.empty(n, dtype=np.uint8)
    n_het = np.empty(n, dtype=np.uint8)
    for i in range(n):
        s = int(slots[i])
        nh, nht = count_hom_het(state.chrom_a[s], state.chrom_b[s])
        n_hom[i] = np.uint8(nh)
        n_het[i] = np.uint8(nht)

    world_npz = out_path / "world_state.npz"
    np.savez_compressed(
        world_npz,
        # Static map layers + proto-roads
        biome_id=state.biome_id,
        k_base=state.k_base,
        r_base=state.r_base,
        max_density=state.max_density,
        move_cost_mult=state.move_cost_mult,
        passable=state.passable,
        elevation=state.elevation,
        temperature_base=state.temperature_base,
        moisture=state.moisture,
        river_mask=state.river_mask,
        component_id=state.component_id,
        food=state.food,
        trail=state.trail,
        # Alive population (ordered strictly by ascending agent_id)
        agent_id=state.agent_id[slots],
        x=state.x[slots],
        y=state.y[slots],
        energy=state.energy[slots],
        age=state.age[slots],
        sex=state.sex[slots],
        genome=state.genome[slots],
        temperament=state.temperament[slots],
        lineage_id=state.lineage_id[slots],
        parent_a_id=state.parent_a_id[slots],
        parent_b_id=state.parent_b_id[slots],
        generation=state.generation[slots],
        inbreeding_f=state.inbreeding_f[slots],
        chrom_a=state.chrom_a[slots],
        chrom_b=state.chrom_b[slots],
        n_hom=n_hom,
        n_het=n_het,
    )

    dag_csr = export_pedigree_dag_csr(state.ped_parent_a, state.ped_parent_b, state.next_agent_id)
    dag_npz = out_path / "pedigree_dag_csr.npz"
    sparse.save_npz(dag_npz, dag_csr, compressed=True)

    kin_csr = build_alive_kinship_csr(state, r_min=r_thr, max_depth=depth)
    kin_npz = out_path / "alive_kinship_csr.npz"
    sparse.save_npz(kin_npz, kin_csr, compressed=True)

    meta: dict[str, Any] = {
        "handover_version": HANDOVER_VERSION,
        "schema_version": SCHEMA_VERSION,
        "semantics_version": SEMANTICS_VERSION,
        "model_id": MODEL_ID,
        "tick": int(state.tick),
        "width": int(state.width),
        "height": int(state.height),
        "n_alive": n,
        "next_agent_id": int(state.next_agent_id),
        "r_min": r_thr,
        "ibd_max_depth": depth,
        "pedigree_dag_nnz": int(dag_csr.nnz),
        "alive_kinship_nnz": int(kin_csr.nnz),
        "mean_trail": float(np.mean(state.trail[state.passable])) if np.any(state.passable) else 0.0,
        "files": {
            "world_state": "world_state.npz",
            "pedigree_dag_csr": "pedigree_dag_csr.npz",
            "alive_kinship_csr": "alive_kinship_csr.npz",
        },
    }
    if state._ext_runtime is not None and state._ext_runtime.active:
        meta["active_extensions"] = state._ext_runtime.active_extensions_manifest()
        ext_handover_arrays: dict[str, np.ndarray] = {}
        for ext, ext_cfg in state._ext_runtime.entries:
            ext_state = state.extensions[ext.name]
            exported = ext.export_handover(state, ext_state, ext_cfg)
            for k, arr in exported.items():
                ext_handover_arrays[f"ext__{ext.name}__{k}"] = arr
        if ext_handover_arrays:
            ext_npz = out_path / "extensions_handover.npz"
            np.savez_compressed(ext_npz, **ext_handover_arrays)
            meta["files"]["extensions_handover"] = "extensions_handover.npz"
    meta_path = out_path / "handover_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta
