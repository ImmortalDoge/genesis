"""O(N) cell linked-list spatial index and Phase 4b explicit sexual pair matching (@njit)."""

from __future__ import annotations

import numba as nb
import numpy as np

from genesis.core.decision import is_step_allowed
from genesis.core.genetics import (
    GENE_REPRO_STRATEGY,
    GENE_STORAGE,
    energy_max_from_gene,
    repro_threshold_from_gene,
)
from genesis.core.pedigree import compute_coancestry_njit
from genesis.core.rng import PURPOSE_MATE_CHOICE, agent_u64
from genesis.core.state import DX_8, DY_8, KernelParams


@nb.njit(fastmath=False, parallel=False, cache=True)
def build_cell_linked_list(
    alive_by_id: np.ndarray,
    n_alive: int,
    x: np.ndarray,
    y: np.ndarray,
    width: int,
    cell_head: np.ndarray,
    agent_next: np.ndarray,
) -> None:
    """Build O(N) per-cell singly-linked list of alive agent slots deterministically."""
    n_cells = cell_head.shape[0]
    for c in range(n_cells):
        cell_head[c] = np.int32(-1)
    for i in range(n_alive):
        slot = int(alive_by_id[i])
        cidx = int(y[slot]) * width + int(x[slot])
        agent_next[slot] = cell_head[cidx]
        cell_head[cidx] = np.int32(slot)


@nb.njit(fastmath=False, parallel=False, cache=True)
def sexual_matching_phase_kernel(
    order: np.ndarray,
    n_order: int,
    tick: int,
    width: int,
    height: int,
    passable: np.ndarray,
    agent_count: np.ndarray,
    max_density: np.ndarray,
    cell_head: np.ndarray,
    agent_next: np.ndarray,
    agent_id: np.ndarray,
    alive: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    energy: np.ndarray,
    age: np.ndarray,
    sex: np.ndarray,
    genome: np.ndarray,
    repro_cooldown: np.ndarray,
    temperament: np.ndarray,
    mate_ready: np.ndarray,
    mate_slot: np.ndarray,
    repro_paired_done: np.ndarray,
    ped_parent_a: np.ndarray,
    ped_parent_b: np.ndarray,
    ped_f: np.ndarray,
    ibd_nodes: np.ndarray,
    ibd_phi: np.ndarray,
    p: KernelParams,
    ports_active: bool,
    ext_mate_eligible: np.ndarray,
) -> int:
    """Phase 4b: O(N) 1-ring sexual pair matching with G1 no-corner-cutting and optional avoid_close_kin.

    Returns number of matched pairs (`mate_pairs`).
    """
    u_tick = np.uint64(tick)

    # 1. Precompute mate_ready and clear previous tick's pairing buffers
    for idx in range(n_order):
        slot = int(order[idx])
        mate_slot[slot] = np.int32(-1)
        repro_paired_done[slot] = False
        if not alive[slot]:
            mate_ready[slot] = False
            continue
        if ports_active and not ext_mate_eligible[slot]:
            mate_ready[slot] = False
            continue
        a = int(age[slot])
        if (
            a < p.maturity_age
            or a >= p.post_repro_age_eff
            or int(repro_cooldown[slot]) > 0
        ):
            mate_ready[slot] = False
            continue
        e_max = energy_max_from_gene(genome[slot, GENE_STORAGE], p.e_max_min, p.e_max_span)
        e_rep = repro_threshold_from_gene(
            genome[slot, GENE_REPRO_STRATEGY],
            e_max,
            float(temperament[slot]),
            p.e_repro_min,
            p.e_repro_span,
            p.repro_e_max_cap_frac,
        )
        if energy[slot] < e_rep:
            mate_ready[slot] = False
            continue
        ax = int(x[slot])
        ay = int(y[slot])
        has_space = agent_count[ay, ax] < max_density[ay, ax]
        if not has_space:
            for d in range(8):
                if is_step_allowed(ax, ay, d, width, height, passable, p.no_corner_cutting):
                    nx = ax + int(DX_8[d])
                    ny = ay + int(DY_8[d])
                    if agent_count[ny, nx] < max_density[ny, nx]:
                        has_space = True
                        break
        mate_ready[slot] = has_space

    # 2. Greedy symmetric pair matching in activation order
    cands = np.empty(256, dtype=np.int32)
    mate_pairs = 0

    for idx in range(n_order):
        slot_a = int(order[idx])
        if not mate_ready[slot_a] or int(mate_slot[slot_a]) >= 0:
            continue

        ax = int(x[slot_a])
        ay = int(y[slot_a])
        sex_a = int(sex[slot_a])
        aid_a = int(agent_id[slot_a])

        n_cands = 0
        best_r = 1e300

        # Check current cell (dir = -1) + 8 G1-allowed neighbor cells
        for step_idx in range(-1, 8):
            if step_idx == -1:
                nx = ax
                ny = ay
            else:
                if not is_step_allowed(ax, ay, step_idx, width, height, passable, p.no_corner_cutting):
                    continue
                nx = ax + int(DX_8[step_idx])
                ny = ay + int(DY_8[step_idx])

            slot_b = int(cell_head[ny * width + nx])
            while slot_b >= 0:
                if (
                    slot_b != slot_a
                    and mate_ready[slot_b]
                    and int(mate_slot[slot_b]) < 0
                    and int(sex[slot_b]) != sex_a
                ):
                    if p.mate_choice_avoid_kin:
                        _, r_val = compute_coancestry_njit(
                            aid_a,
                            int(agent_id[slot_b]),
                            ped_parent_a,
                            ped_parent_b,
                            ped_f,
                            p.ibd_max_depth,
                            ibd_nodes,
                            ibd_phi,
                        )
                        if n_cands == 0 or r_val < best_r - 1e-12:
                            best_r = r_val
                            cands[0] = np.int32(slot_b)
                            n_cands = 1
                        elif abs(r_val - best_r) <= 1e-12 and n_cands < 256:
                            cands[n_cands] = np.int32(slot_b)
                            n_cands += 1
                    else:
                        if n_cands < 256:
                            cands[n_cands] = np.int32(slot_b)
                            n_cands += 1
                slot_b = int(agent_next[slot_b])

        if n_cands > 0:
            if n_cands == 1:
                chosen_b = int(cands[0])
            else:
                pick = int(
                    agent_u64(p.sim_seed_u64, u_tick, np.uint64(aid_a), PURPOSE_MATE_CHOICE)
                    % np.uint64(n_cands)
                )
                chosen_b = int(cands[pick])
            mate_slot[slot_a] = np.int32(chosen_b)
            mate_slot[chosen_b] = np.int32(slot_a)
            mate_pairs += 1

    return mate_pairs
