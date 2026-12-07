"""Variant A1: Evolved Own Core (Optimized SoA + Numba @njit) addressing audited v0.1a.2 bottlenecks.

Architectural improvements over v0.1a.2 (without changing domain physics or adding dependencies):
1. Maintains `alive_by_id[:n_alive]` strictly sorted by `agent_id` in O(N) without Python `flatnonzero` or `argsort`.
2. Tracks `lineage_counts` incrementally in O(1) instead of per-tick `np.unique` sorting.
3. Precomputes 8 neighbor feasibility & move costs once per agent instead of 8x per visible cell in `first_step_toward`,
   and performs reservoir tie-breaking RNG draws ONLY when selecting among tied optimal steps to the chosen target.
4. Packs scalar parameters into a `NamedTuple` (`SimParams`) instead of 56 positional arguments.
5. Computes optional per-tick statistics (energy/age/generation/gene means & stds) inside `@njit` in a single pass.
6. Supports dynamic pool expansion (`2x`) and compact active-only `.npz` checkpoints (`O(n_alive)` disk size).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numba as nb
import numpy as np

from genesis.config import SimConfig
from genesis.core.environment import step_environment_kernel
from genesis.core.genetics import (
    GENE_MOBILITY,
    GENE_STORAGE,
    GENE_VISION,
    NUM_GENES,
    energy_max_from_gene,
    harvest_rate_from_gene,
    metabolism_from_genes,
    move_base_from_gene,
    mutate_genome_into,
    reflect_01,
    vision_radius_cont,
)
from genesis.core.rng import (
    RNG_AGENTS,
    RNG_ORDER,
    init_rng_streams,
    rng_normal,
    rng_randint,
    rng_shuffle_int32,
    rng_states_from_json_strings,
    rng_states_to_json_strings,
    rng_uniform,
)
from genesis.core.state import (
    ACTION_FORAGE,
    ACTION_MOVE,
    ACTION_NONE,
    ACTION_REPRODUCE,
    ACTION_REST,
    DX_8,
    DY_8,
    EnergyLedger,
    FoodLedger,
    heap_pop_min,
    heap_push,
)
from genesis.worldgen.presets import generate_preset_map
from research.prototypes.common import ScenarioSpec, SimulationPrototype, TickReport


class KernelParams(NamedTuple):
    m0: float
    c_v: float
    c_s: float
    r_min: float
    r_span: float
    e_max_min: float
    e_max_span: float
    move_base_max: float
    move_base_span: float
    harvest_max: float
    harvest_span: float
    conv_eff: float
    rest_discount: float
    p_mut: float
    sigma_mut: float
    maturity_age: int
    senescence_age: int
    hard_max_age: int
    gompertz_b: float
    gompertz_gamma: float
    e_repro_threshold: float
    phi_child: float
    e_overhead: float
    metabolism_enabled: bool
    h_plan: int
    k_patch: float
    e_ref: float
    w_f: float
    w_m: float
    w_r: float
    w_rest: float
    w_crowd: float
    w_dist: float
    margin: float
    u_explore_max: float
    p_straight: float
    lambda_mem: float
    f_mem_min: float


def build_kernel_params(cfg: SimConfig) -> KernelParams:
    g = cfg.genetics
    lc = cfg.lifecycle
    d = cfg.decision
    return KernelParams(
        m0=g.m0,
        c_v=g.c_v,
        c_s=g.c_s,
        r_min=g.r_min,
        r_span=g.r_span,
        e_max_min=g.e_max_min,
        e_max_span=g.e_max_span,
        move_base_max=g.move_base_max,
        move_base_span=g.move_base_span,
        harvest_max=g.harvest_max,
        harvest_span=g.harvest_span,
        conv_eff=g.conv_eff,
        rest_discount=g.rest_discount,
        p_mut=g.p_mut,
        sigma_mut=g.sigma_mut,
        maturity_age=lc.maturity_age,
        senescence_age=lc.senescence_age,
        hard_max_age=lc.hard_max_age,
        gompertz_b=lc.gompertz_b,
        gompertz_gamma=lc.gompertz_gamma,
        e_repro_threshold=lc.e_repro_threshold,
        phi_child=lc.phi_child,
        e_overhead=lc.e_overhead,
        metabolism_enabled=lc.metabolism_enabled,
        h_plan=d.h_plan,
        k_patch=d.k_patch,
        e_ref=d.e_ref,
        w_f=d.w_f,
        w_m=d.w_m,
        w_r=d.w_r,
        w_rest=d.w_rest,
        w_crowd=d.w_crowd,
        w_dist=d.w_dist,
        margin=d.margin,
        u_explore_max=d.u_explore_max,
        p_straight=d.p_straight,
        lambda_mem=d.lambda_mem,
        f_mem_min=d.f_mem_min,
    )


@nb.njit(fastmath=False, parallel=False)
def _cheb(dx: int, dy: int) -> int:
    ax = -dx if dx < 0 else dx
    ay = -dy if dy < 0 else dy
    return ax if ax > ay else ay


@nb.njit(fastmath=False, parallel=False)
def _min_first_step_cost(
    dx: int,
    dy: int,
    cur_dist: int,
    nb_feasible: np.ndarray,
    nb_cost: np.ndarray,
) -> float:
    """Return minimal feasible first-step cost strictly reducing Chebyshev distance, or -1.0 if unreachable."""
    best_cost = 1e300
    found = False
    for d in range(8):
        if not nb_feasible[d]:
            continue
        rx = dx - int(DX_8[d])
        ry = dy - int(DY_8[d])
        if _cheb(rx, ry) < cur_dist:
            c = nb_cost[d]
            if c < best_cost:
                best_cost = c
                found = True
    if not found:
        return -1.0
    return best_cost


@nb.njit(fastmath=False, parallel=False)
def _pick_first_step_dir(
    dx: int,
    dy: int,
    cur_dist: int,
    nb_feasible: np.ndarray,
    nb_cost: np.ndarray,
    rng_states: np.ndarray,
) -> int:
    """Pick uniform random direction among minimal-cost distance-reducing feasible steps (called ONCE for chosen target)."""
    best_cost = 1e300
    best_dir = -1
    ties = 0
    for d in range(8):
        if not nb_feasible[d]:
            continue
        rx = dx - int(DX_8[d])
        ry = dy - int(DY_8[d])
        if _cheb(rx, ry) >= cur_dist:
            continue
        c = nb_cost[d]
        if c < best_cost - 1e-12:
            best_cost = c
            best_dir = d
            ties = 1
        elif abs(c - best_cost) <= 1e-12:
            ties += 1
            if rng_uniform(rng_states, RNG_AGENTS) < (1.0 / ties):
                best_dir = d
                best_cost = c
    return best_dir


@nb.njit(fastmath=False, parallel=False)
def _cell_score(
    f_val: float,
    dist: int,
    h_plan: int,
    k_patch: float,
    harvest_rate: float,
    conv_eff: float,
    e_room: float,
    e_max: float,
    e_ref: float,
    first_step_cost: float,
    dest_step_cost: float,
    w_dist: float,
    count_others: int,
    max_dens: int,
    w_crowd: float,
) -> float:
    if dist == 0:
        travel = 0.0
    else:
        travel = first_step_cost + w_dist * (dist - 1) * dest_step_cost

    e_room_arrival = e_room + travel
    if e_room_arrival > e_max:
        e_room_arrival = e_max

    t_eat = h_plan - dist
    if t_eat <= 0 or f_val <= 0.0 or e_room_arrival <= 0.0:
        gain = 0.0
    else:
        f_est = f_val * (1.0 + k_patch * (t_eat - 1))
        cap_harvest = t_eat * harvest_rate
        cap_room = e_room_arrival / conv_eff
        amt = f_est
        if cap_harvest < amt:
            amt = cap_harvest
        if cap_room < amt:
            amt = cap_room
        gain = conv_eff * amt

    crowd = 0.0
    if max_dens > 0 and count_others > 0:
        crowd = w_crowd * (count_others / max_dens)
    return (gain - travel) / e_ref - crowd


@nb.njit(fastmath=False, parallel=False)
def step_aging_opt_kernel(
    alive_by_id: np.ndarray,
    n_alive: int,
    alive: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    energy: np.ndarray,
    age: np.ndarray,
    last_action: np.ndarray,
    genome: np.ndarray,
    lineage_id: np.ndarray,
    lineage_counts: np.ndarray,
    active_lineages: int,
    agent_count: np.ndarray,
    free_slots: np.ndarray,
    n_free: int,
    rng_states: np.ndarray,
    p: KernelParams,
) -> tuple[int, int, int, int, int, float, float]:
    """Age, burn metabolism, apply Gompertz mortality, and compact `alive_by_id` in O(N) preserving ID sort."""
    deaths_starv = 0
    deaths_age = 0
    write_idx = 0
    metabolism_burn = 0.0
    death_loss = 0.0

    for read_idx in range(n_alive):
        slot = int(alive_by_id[read_idx])
        a = int(age[slot]) + 1
        age[slot] = np.int32(a)

        if p.metabolism_enabled:
            cost = metabolism_from_genes(
                genome[slot, GENE_VISION],
                genome[slot, GENE_STORAGE],
                p.m0,
                p.c_v,
                p.c_s,
                p.r_min,
                p.r_span,
                p.e_max_min,
                p.e_max_span,
            )
            if last_action[slot] == ACTION_REST:
                cost *= p.rest_discount

            e = energy[slot]
            if e <= cost:
                metabolism_burn += e
                energy[slot] = 0.0
                alive[slot] = False
                agent_count[y[slot], x[slot]] -= 1
                lid = int(lineage_id[slot])
                lineage_counts[lid] -= 1
                if lineage_counts[lid] == 0:
                    active_lineages -= 1
                n_free = heap_push(free_slots, n_free, slot)
                deaths_starv += 1
                continue
            else:
                energy[slot] = e - cost
                metabolism_burn += cost

            dies_age = False
            if a >= p.hard_max_age:
                dies_age = True
            elif a >= p.senescence_age:
                p_death = p.gompertz_b * math.exp(p.gompertz_gamma * (a - p.senescence_age))
                if p_death >= 1.0 or rng_uniform(rng_states, RNG_AGENTS) < p_death:
                    dies_age = True

            if dies_age:
                death_loss += energy[slot]
                energy[slot] = 0.0
                alive[slot] = False
                agent_count[y[slot], x[slot]] -= 1
                lid = int(lineage_id[slot])
                lineage_counts[lid] -= 1
                if lineage_counts[lid] == 0:
                    active_lineages -= 1
                n_free = heap_push(free_slots, n_free, slot)
                deaths_age += 1
                continue

        alive_by_id[write_idx] = np.int32(slot)
        write_idx += 1

    return n_free, write_idx, active_lineages, deaths_starv, deaths_age, metabolism_burn, death_loss


@nb.njit(fastmath=False, parallel=False)
def step_agents_opt_kernel(
    order: np.ndarray,
    n_order: int,
    alive_by_id: np.ndarray,
    tick: int,
    width: int,
    height: int,
    biome_id: np.ndarray,
    food: np.ndarray,
    passable: np.ndarray,
    agent_count: np.ndarray,
    max_density: np.ndarray,
    move_cost_mult: np.ndarray,
    agent_id: np.ndarray,
    alive: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    energy: np.ndarray,
    age: np.ndarray,
    last_action: np.ndarray,
    heading: np.ndarray,
    mem_x: np.ndarray,
    mem_y: np.ndarray,
    mem_food: np.ndarray,
    mem_tick: np.ndarray,
    genome: np.ndarray,
    lineage_id: np.ndarray,
    lineage_counts: np.ndarray,
    parent_id: np.ndarray,
    generation: np.ndarray,
    birth_tick: np.ndarray,
    birth_x: np.ndarray,
    birth_y: np.ndarray,
    birth_biome: np.ndarray,
    free_slots: np.ndarray,
    n_free: int,
    n_alive: int,
    next_agent_id: int,
    rng_states: np.ndarray,
    p: KernelParams,
) -> tuple[int, int, int, int, int, int, int, int, float, float, float, float, float]:
    cap = alive.shape[0]
    births = 0
    act_forage = 0
    act_move = 0
    act_reproduce = 0
    act_rest = 0
    harvested_food = 0.0
    harvested_energy = 0.0
    assimilation_loss = 0.0
    move_burn = 0.0
    repro_overhead_total = 0.0

    nb_feasible = np.empty(8, dtype=np.bool_)
    nb_cost = np.empty(8, dtype=np.float64)
    feasible_dirs = np.empty(8, dtype=np.int8)
    free_nb_x = np.empty(8, dtype=np.int16)
    free_nb_y = np.empty(8, dtype=np.int16)

    for idx in range(n_order):
        slot = int(order[idx])
        if not alive[slot]:
            continue

        ax = int(x[slot])
        ay = int(y[slot])
        e = energy[slot]
        ag = int(age[slot])

        g_v = genome[slot, GENE_VISION]
        g_s = genome[slot, GENE_STORAGE]
        g_m = genome[slot, GENE_MOBILITY]

        r_cont = vision_radius_cont(g_v, p.r_min, p.r_span)
        r_sq = r_cont * r_cont
        r_int = int(math.floor(r_cont))
        e_max = energy_max_from_gene(g_s, p.e_max_min, p.e_max_span)
        e_room = e_max - e
        if e_room < 0.0:
            e_room = 0.0
        move_base = move_base_from_gene(g_m, p.move_base_max, p.move_base_span)
        h_rate = harvest_rate_from_gene(g_m, p.harvest_max, p.harvest_span)

        # Precompute 8 neighbor feasibility and step costs ONCE per agent
        n_feasible = 0
        for d in range(8):
            nx = ax + int(DX_8[d])
            ny = ay + int(DY_8[d])
            if 0 <= nx < width and 0 <= ny < height and passable[ny, nx]:
                c = move_base * move_cost_mult[ny, nx]
                nb_cost[d] = c
                if agent_count[ny, nx] < max_density[ny, nx] and e >= c:
                    nb_feasible[d] = True
                    feasible_dirs[n_feasible] = np.int8(d)
                    n_feasible += 1
                else:
                    nb_feasible[d] = False
            else:
                nb_feasible[d] = False
                nb_cost[d] = 1e300

        f_c0 = food[ay, ax]

        # 1. Memory decay / reset
        mx = int(mem_x[slot])
        my = int(mem_y[slot])
        mfood = mem_food[slot]
        mtick = int(mem_tick[slot])
        v_mem = 0.0
        if mx >= 0:
            dt = tick - mtick
            if dt < 0:
                dt = 0
            v_mem = mfood * math.exp(-p.lambda_mem * dt)
            if v_mem < p.f_mem_min or (ax == mx and ay == my and f_c0 < p.f_mem_min):
                mx = -1
                my = -1
                mfood = 0.0
                mtick = -1
                v_mem = 0.0

        # 2. Current cell score & Euclidean circle scan
        count_c0_others = int(agent_count[ay, ax]) - 1
        if count_c0_others < 0:
            count_c0_others = 0
        score_c0 = _cell_score(
            f_c0, 0, p.h_plan, p.k_patch, h_rate, p.conv_eff, e_room, e_max, p.e_ref,
            0.0, 0.0, p.w_dist, count_c0_others, int(max_density[ay, ax]), p.w_crowd,
        )

        y0 = 0 if ay - r_int < 0 else ay - r_int
        y1 = height - 1 if ay + r_int >= height else ay + r_int
        x0 = 0 if ax - r_int < 0 else ax - r_int
        x1 = width - 1 if ax + r_int >= width else ax + r_int

        best_vis_food = -1.0
        best_vis_fx = -1
        best_vis_fy = -1

        best_target_score = -1e300
        best_tx = -1
        best_ty = -1
        best_ties = 0

        for cy in range(y0, y1 + 1):
            dy = cy - ay
            dy2 = dy * dy
            for cx in range(x0, x1 + 1):
                dx = cx - ax
                if dx * dx + dy2 > r_sq:
                    continue
                if not passable[cy, cx]:
                    continue
                fc = food[cy, cx]
                if fc >= p.f_mem_min and fc > best_vis_food:
                    best_vis_food = fc
                    best_vis_fx = cx
                    best_vis_fy = cy

                if n_feasible == 0 or (cx == ax and cy == ay):
                    continue
                if agent_count[cy, cx] >= max_density[cy, cx]:
                    continue

                dist = _cheb(dx, dy)
                scost = _min_first_step_cost(dx, dy, dist, nb_feasible, nb_cost)
                if scost < 0.0:
                    continue
                dcost = move_base * move_cost_mult[cy, cx]
                sc = _cell_score(
                    fc, dist, p.h_plan, p.k_patch, h_rate, p.conv_eff, e_room, e_max, p.e_ref,
                    scost, dcost, p.w_dist, int(agent_count[cy, cx]), int(max_density[cy, cx]), p.w_crowd,
                )
                if sc > best_target_score + 1e-12:
                    best_target_score = sc
                    best_tx = cx
                    best_ty = cy
                    best_ties = 1
                elif abs(sc - best_target_score) <= 1e-12:
                    best_ties += 1
                    if rng_uniform(rng_states, RNG_AGENTS) < (1.0 / best_ties):
                        best_tx = cx
                        best_ty = cy

        if best_vis_food >= p.f_mem_min and best_vis_food > v_mem:
            mx = best_vis_fx
            my = best_vis_fy
            mfood = best_vis_food
            mtick = tick
            v_mem = best_vis_food

        mem_x[slot] = np.int16(mx)
        mem_y[slot] = np.int16(my)
        mem_food[slot] = mfood
        mem_tick[slot] = np.int32(mtick)

        # 3. Evaluate remembered cell outside vision circle
        if n_feasible > 0 and mx >= 0 and v_mem >= p.f_mem_min:
            dmx = mx - ax
            dmy = my - ay
            if dmx * dmx + dmy * dmy > r_sq:
                dist_m = _cheb(dmx, dmy)
                scost_m = _min_first_step_cost(dmx, dmy, dist_m, nb_feasible, nb_cost)
                if scost_m >= 0.0:
                    dcost_m = move_base * move_cost_mult[my, mx]
                    sc_m = _cell_score(
                        v_mem, dist_m, p.h_plan, p.k_patch, h_rate, p.conv_eff, e_room, e_max, p.e_ref,
                        scost_m, dcost_m, p.w_dist, 0, int(max_density[my, mx]), p.w_crowd,
                    )
                    if sc_m > best_target_score + 1e-12:
                        best_target_score = sc_m
                        best_tx = mx
                        best_ty = my
                        best_ties = 1
                    elif abs(sc_m - best_target_score) <= 1e-12:
                        best_ties += 1
                        if rng_uniform(rng_states, RNG_AGENTS) < (1.0 / best_ties):
                            best_tx = mx
                            best_ty = my

        # 4. Compute 4 action utilities
        neg_inf = -1e300
        u_forage = p.w_f * score_c0 if (f_c0 > 0.0 and e_room > 0.0) else neg_inf

        u_move = neg_inf
        chosen_move_dir = -1
        if n_feasible > 0:
            if best_tx >= 0 and best_target_score > score_c0 + p.margin:
                dx = best_tx - ax
                dy = best_ty - ay
                chosen_move_dir = _pick_first_step_dir(dx, dy, _cheb(dx, dy), nb_feasible, nb_cost, rng_states)
                if chosen_move_dir >= 0:
                    u_move = p.w_m * best_target_score
            elif f_c0 < p.f_mem_min:
                cur_h = int(heading[slot])
                cand_dir = -1
                if cur_h >= 0:
                    roll = rng_uniform(rng_states, RNG_AGENTS)
                    if roll < p.p_straight:
                        pref = cur_h
                    elif roll < p.p_straight + 0.5 * (1.0 - p.p_straight):
                        pref = (cur_h + 1) & 7
                    else:
                        pref = (cur_h + 7) & 7
                    if nb_feasible[pref]:
                        cand_dir = pref
                if cand_dir < 0:
                    pick = rng_randint(rng_states, RNG_AGENTS, 0, n_feasible)
                    cand_dir = int(feasible_dirs[pick])
                u_move = p.w_m * (p.u_explore_max * (1.0 - e / e_max) - nb_cost[cand_dir] / p.e_ref)
                chosen_move_dir = cand_dir

        u_repro = neg_inf
        if ag >= p.maturity_age and e >= p.e_repro_threshold and e > p.e_overhead and n_alive < cap:
            has_space = agent_count[ay, ax] < max_density[ay, ax]
            if not has_space:
                for d in range(8):
                    nx = ax + int(DX_8[d])
                    ny = ay + int(DY_8[d])
                    if 0 <= nx < width and 0 <= ny < height:
                        if passable[ny, nx] and agent_count[ny, nx] < max_density[ny, nx]:
                            has_space = True
                            break
            if has_space:
                u_repro = p.w_r * (e - p.e_repro_threshold) / p.e_ref

        u_rest = p.w_rest * (e / e_max)

        best_action = ACTION_FORAGE
        best_u = u_forage
        if u_repro > best_u:
            best_u = u_repro
            best_action = ACTION_REPRODUCE
        if u_move > best_u:
            best_u = u_move
            best_action = ACTION_MOVE
        if u_rest > best_u:
            best_u = u_rest
            best_action = ACTION_REST

        if not p.metabolism_enabled and best_action == ACTION_REPRODUCE:
            best_action = ACTION_REST

        # 5. Apply chosen action
        if best_action == ACTION_FORAGE:
            room_food = e_room / p.conv_eff
            amt = food[ay, ax]
            if h_rate < amt:
                amt = h_rate
            if room_food < amt:
                amt = room_food
            if amt > 0.0:
                food[ay, ax] -= amt
                if food[ay, ax] < 0.0:
                    food[ay, ax] = 0.0
                gain = p.conv_eff * amt
                energy[slot] += gain
                if energy[slot] > e_max:
                    energy[slot] = e_max
                harvested_food += amt
                harvested_energy += gain
                assimilation_loss += (1.0 - p.conv_eff) * amt
            last_action[slot] = ACTION_FORAGE
            act_forage += 1

        elif best_action == ACTION_MOVE:
            nx = ax + int(DX_8[chosen_move_dir])
            ny = ay + int(DY_8[chosen_move_dir])
            cost = nb_cost[chosen_move_dir]
            if p.metabolism_enabled:
                energy[slot] -= cost
                move_burn += cost
            agent_count[ay, ax] -= 1
            agent_count[ny, nx] += 1
            x[slot] = np.int16(nx)
            y[slot] = np.int16(ny)
            heading[slot] = np.int8(chosen_move_dir)
            last_action[slot] = ACTION_MOVE
            act_move += 1

        elif best_action == ACTION_REPRODUCE:
            bx = -1
            by = -1
            if agent_count[ay, ax] < max_density[ay, ax]:
                bx = ax
                by = ay
            else:
                n_nb = 0
                for d in range(8):
                    nx = ax + int(DX_8[d])
                    ny = ay + int(DY_8[d])
                    if 0 <= nx < width and 0 <= ny < height:
                        if passable[ny, nx] and agent_count[ny, nx] < max_density[ny, nx]:
                            free_nb_x[n_nb] = np.int16(nx)
                            free_nb_y[n_nb] = np.int16(ny)
                            n_nb += 1
                if n_nb > 0:
                    pick = rng_randint(rng_states, RNG_AGENTS, 0, n_nb)
                    bx = int(free_nb_x[pick])
                    by = int(free_nb_y[pick])

            if bx >= 0 and n_free > 0:
                c_slot, n_free = heap_pop_min(free_slots, n_free)
                cid = next_agent_id
                next_agent_id += 1

                mutate_genome_into(genome[slot], genome[c_slot], rng_states, RNG_AGENTS, p.p_mut, p.sigma_mut)
                c_e_max = energy_max_from_gene(genome[c_slot, GENE_STORAGE], p.e_max_min, p.e_max_span)
                avail = energy[slot] - p.e_overhead
                e_child = p.phi_child * avail
                if e_child > c_e_max:
                    e_child = c_e_max
                energy[slot] = avail - e_child
                repro_overhead_total += p.e_overhead

                lid = int(lineage_id[slot])
                lineage_counts[lid] += 1

                agent_id[c_slot] = np.int64(cid)
                alive[c_slot] = True
                x[c_slot] = np.int16(bx)
                y[c_slot] = np.int16(by)
                energy[c_slot] = e_child
                age[c_slot] = np.int32(0)
                last_action[c_slot] = ACTION_NONE
                heading[c_slot] = np.int8(rng_randint(rng_states, RNG_AGENTS, 0, 8))
                mem_x[c_slot] = np.int16(-1)
                mem_y[c_slot] = np.int16(-1)
                mem_food[c_slot] = 0.0
                mem_tick[c_slot] = np.int32(-1)
                lineage_id[c_slot] = np.int64(lid)
                parent_id[c_slot] = agent_id[slot]
                generation[c_slot] = generation[slot] + np.int32(1)
                birth_tick[c_slot] = np.int32(tick)
                birth_x[c_slot] = np.int16(bx)
                birth_y[c_slot] = np.int16(by)
                birth_biome[c_slot] = biome_id[by, bx]

                agent_count[by, bx] += 1
                # Append to alive_by_id: cid is strictly maximal, maintaining exact ID sort in O(1)!
                alive_by_id[n_alive] = np.int32(c_slot)
                n_alive += 1
                births += 1
                last_action[slot] = ACTION_REPRODUCE
                act_reproduce += 1
            else:
                last_action[slot] = ACTION_REST
                act_rest += 1
        else:
            last_action[slot] = ACTION_REST
            act_rest += 1

    return (
        n_free,
        n_alive,
        next_agent_id,
        births,
        act_forage,
        act_move,
        act_reproduce,
        act_rest,
        harvested_food,
        harvested_energy,
        assimilation_loss,
        move_burn,
        repro_overhead_total,
    )


@nb.njit(fastmath=False, parallel=False)
def compute_stats_kernel(
    alive_by_id: np.ndarray,
    n_alive: int,
    energy: np.ndarray,
    age: np.ndarray,
    generation: np.ndarray,
    genome: np.ndarray,
    full_stats: bool,
    gene_means_out: np.ndarray,
    gene_stds_out: np.ndarray,
) -> tuple[float, float, float]:
    """Single-pass O(N) summary inside @njit with zero temporary array allocations."""
    if n_alive == 0:
        for k in range(NUM_GENES):
            gene_means_out[k] = 0.0
            gene_stds_out[k] = 0.0
        return 0.0, 0.0, 0.0

    tot_e = 0.0
    tot_age = 0
    tot_gen = 0
    if full_stats:
        for k in range(NUM_GENES):
            gene_means_out[k] = 0.0
            gene_stds_out[k] = 0.0

    for i in range(n_alive):
        slot = int(alive_by_id[i])
        tot_e += energy[slot]
        if full_stats:
            tot_age += int(age[slot])
            tot_gen += int(generation[slot])
            for k in range(NUM_GENES):
                v = genome[slot, k]
                gene_means_out[k] += v
                gene_stds_out[k] += v * v

    if full_stats:
        inv_n = 1.0 / n_alive
        for k in range(NUM_GENES):
            m = gene_means_out[k] * inv_n
            var = gene_stds_out[k] * inv_n - m * m
            if var < 0.0:
                var = 0.0
            gene_means_out[k] = m
            gene_stds_out[k] = math.sqrt(var)
        return tot_e, tot_age * inv_n, tot_gen * inv_n
    return tot_e, 0.0, 0.0


@nb.njit(fastmath=False, parallel=False)
def sum_2d_kernel(arr: np.ndarray) -> float:
    h, w = arr.shape
    s = 0.0
    for y in range(h):
        for x in range(w):
            s += arr[y, x]
    return s


@dataclass
class OptWorldState:
    config: SimConfig
    params: KernelParams
    tick: int
    width: int
    height: int
    biome_id: np.ndarray
    k_base: np.ndarray
    r_base: np.ndarray
    max_density: np.ndarray
    move_cost_mult: np.ndarray
    passable: np.ndarray
    food: np.ndarray
    k_eff: np.ndarray
    r_eff: np.ndarray
    m_ones: np.ndarray
    agent_count: np.ndarray
    # SoA pool
    agent_id: np.ndarray
    alive: np.ndarray
    x: np.ndarray
    y: np.ndarray
    energy: np.ndarray
    age: np.ndarray
    last_action: np.ndarray
    heading: np.ndarray
    mem_x: np.ndarray
    mem_y: np.ndarray
    mem_food: np.ndarray
    mem_tick: np.ndarray
    genome: np.ndarray
    lineage_id: np.ndarray
    parent_id: np.ndarray
    generation: np.ndarray
    birth_tick: np.ndarray
    birth_x: np.ndarray
    birth_y: np.ndarray
    birth_biome: np.ndarray
    # Compact O(N) scheduling & O(1) lineage tracking
    alive_by_id: np.ndarray
    order_buf: np.ndarray
    lineage_counts: np.ndarray
    active_lineages: int
    free_slots: np.ndarray
    n_free: int
    n_alive: int
    next_agent_id: int
    rng_states: np.ndarray
    food_ledger: FoodLedger = field(default_factory=FoodLedger)
    energy_ledger: EnergyLedger = field(default_factory=EnergyLedger)
    initial_food_total: float = 0.0

    def grow_pool_if_needed(self, min_free: int) -> None:
        """Dynamically double pool capacity when approaching ceiling so large populations never hit artificial cap."""
        if self.n_free >= min_free:
            return
        old_cap = int(self.alive.shape[0])
        new_cap = old_cap * 2
        def _grow_1d(a: np.ndarray, fill: Any) -> np.ndarray:
            out = np.full(new_cap, fill, dtype=a.dtype)
            out[:old_cap] = a
            return out

        self.agent_id = _grow_1d(self.agent_id, -1)
        self.alive = _grow_1d(self.alive, False)
        self.x = _grow_1d(self.x, 0)
        self.y = _grow_1d(self.y, 0)
        self.energy = _grow_1d(self.energy, 0.0)
        self.age = _grow_1d(self.age, 0)
        self.last_action = _grow_1d(self.last_action, ACTION_NONE)
        self.heading = _grow_1d(self.heading, -1)
        self.mem_x = _grow_1d(self.mem_x, -1)
        self.mem_y = _grow_1d(self.mem_y, -1)
        self.mem_food = _grow_1d(self.mem_food, 0.0)
        self.mem_tick = _grow_1d(self.mem_tick, -1)
        new_genome = np.zeros((new_cap, NUM_GENES), dtype=np.float64)
        new_genome[:old_cap] = self.genome
        self.genome = new_genome
        self.lineage_id = _grow_1d(self.lineage_id, -1)
        self.parent_id = _grow_1d(self.parent_id, -1)
        self.generation = _grow_1d(self.generation, 0)
        self.birth_tick = _grow_1d(self.birth_tick, 0)
        self.birth_x = _grow_1d(self.birth_x, 0)
        self.birth_y = _grow_1d(self.birth_y, 0)
        self.birth_biome = _grow_1d(self.birth_biome, 0)
        self.alive_by_id = _grow_1d(self.alive_by_id, 0)
        self.order_buf = _grow_1d(self.order_buf, 0)

        new_free = np.empty(new_cap, dtype=np.int32)
        new_free[: self.n_free] = self.free_slots[: self.n_free]
        # Push newly created higher-index slots onto heap
        self.free_slots = new_free
        for s in range(old_cap, new_cap):
            self.n_free = int(heap_push(self.free_slots, self.n_free, s))


def create_opt_state(cfg: SimConfig) -> OptWorldState:
    cfg.validate()
    map_data = generate_preset_map(cfg.map, r_multiplier=cfg.r_multiplier)
    cap = cfg.population.pool_capacity
    n0 = cfg.population.initial_count
    h, w = map_data.height, map_data.width

    free_slots = np.arange(cap, dtype=np.int32)
    rng_states = init_rng_streams(cfg.sim_seed)
    food = map_data.k_base.copy()
    max_lin = max(1, n0 + 1)

    st = OptWorldState(
        config=cfg,
        params=build_kernel_params(cfg),
        tick=0,
        width=w,
        height=h,
        biome_id=map_data.biome_id,
        k_base=map_data.k_base,
        r_base=map_data.r_base,
        max_density=map_data.max_density,
        move_cost_mult=map_data.move_cost_mult,
        passable=map_data.passable,
        food=food,
        k_eff=map_data.k_base.copy(),
        r_eff=map_data.r_base.copy(),
        m_ones=np.ones((h, w), dtype=np.float64),
        agent_count=np.zeros((h, w), dtype=np.int32),
        agent_id=np.full(cap, -1, dtype=np.int64),
        alive=np.zeros(cap, dtype=np.bool_),
        x=np.zeros(cap, dtype=np.int16),
        y=np.zeros(cap, dtype=np.int16),
        energy=np.zeros(cap, dtype=np.float64),
        age=np.zeros(cap, dtype=np.int32),
        last_action=np.full(cap, ACTION_NONE, dtype=np.uint8),
        heading=np.full(cap, -1, dtype=np.int8),
        mem_x=np.full(cap, -1, dtype=np.int16),
        mem_y=np.full(cap, -1, dtype=np.int16),
        mem_food=np.zeros(cap, dtype=np.float64),
        mem_tick=np.full(cap, -1, dtype=np.int32),
        genome=np.zeros((cap, NUM_GENES), dtype=np.float64),
        lineage_id=np.full(cap, -1, dtype=np.int64),
        parent_id=np.full(cap, -1, dtype=np.int64),
        generation=np.zeros(cap, dtype=np.int32),
        birth_tick=np.zeros(cap, dtype=np.int32),
        birth_x=np.zeros(cap, dtype=np.int16),
        birth_y=np.zeros(cap, dtype=np.int16),
        birth_biome=np.zeros(cap, dtype=np.uint8),
        alive_by_id=np.zeros(cap, dtype=np.int32),
        order_buf=np.zeros(cap, dtype=np.int32),
        lineage_counts=np.zeros(max_lin, dtype=np.int32),
        active_lineages=0,
        free_slots=free_slots,
        n_free=cap,
        n_alive=0,
        next_agent_id=0,
        rng_states=rng_states,
        initial_food_total=float(np.sum(food)),
    )

    groups = map_data.spawn_groups
    n_groups = len(groups)
    g_cfg = cfg.genetics
    total_e0 = 0.0

    for idx in range(n0):
        group_coords = groups[idx % n_groups]
        m = group_coords.shape[0]
        chosen_y = -1
        chosen_x = -1
        for _ in range(256):
            pick = int(rng_randint(st.rng_states, RNG_AGENTS, 0, m))
            cy = int(group_coords[pick, 0])
            cx = int(group_coords[pick, 1])
            if st.agent_count[cy, cx] < st.max_density[cy, cx]:
                chosen_y, chosen_x = cy, cx
                break
        if chosen_y < 0:
            for pick in range(m):
                cy = int(group_coords[pick, 0])
                cx = int(group_coords[pick, 1])
                if st.agent_count[cy, cx] < st.max_density[cy, cx]:
                    chosen_y, chosen_x = cy, cx
                    break
        if chosen_y < 0:
            for cy in range(st.height):
                for cx in range(st.width):
                    if st.passable[cy, cx] and st.agent_count[cy, cx] < st.max_density[cy, cx]:
                        chosen_y, chosen_x = cy, cx
                        break
                if chosen_y >= 0:
                    break
        if chosen_y < 0:
            raise RuntimeError(f"Cannot spawn initial agent {idx}/{n0}")

        slot, st.n_free = heap_pop_min(st.free_slots, st.n_free)
        aid = st.next_agent_id
        st.next_agent_id += 1

        for k in range(NUM_GENES):
            val = g_cfg.init_mean + g_cfg.init_std * float(rng_normal(st.rng_states, RNG_AGENTS))
            st.genome[slot, k] = float(reflect_01(val))

        e_max = float(energy_max_from_gene(st.genome[slot, GENE_STORAGE], g_cfg.e_max_min, g_cfg.e_max_span))
        e0 = cfg.population.init_energy_frac * e_max
        age0 = int(rng_randint(st.rng_states, RNG_AGENTS, 0, cfg.population.init_max_age + 1))
        heading0 = int(rng_randint(st.rng_states, RNG_AGENTS, 0, 8))

        st.agent_id[slot] = aid
        st.alive[slot] = True
        st.x[slot] = chosen_x
        st.y[slot] = chosen_y
        st.energy[slot] = e0
        st.age[slot] = age0
        st.last_action[slot] = ACTION_NONE
        st.heading[slot] = heading0
        st.mem_x[slot] = -1
        st.mem_y[slot] = -1
        st.mem_food[slot] = 0.0
        st.mem_tick[slot] = -1
        st.lineage_id[slot] = aid
        st.parent_id[slot] = -1
        st.generation[slot] = 0
        st.birth_tick[slot] = 0
        st.birth_x[slot] = chosen_x
        st.birth_y[slot] = chosen_y
        st.birth_biome[slot] = st.biome_id[chosen_y, chosen_x]

        st.lineage_counts[aid] = 1
        st.active_lineages += 1
        st.alive_by_id[st.n_alive] = np.int32(slot)
        st.agent_count[chosen_y, chosen_x] += 1
        st.n_alive += 1
        total_e0 += e0

    st.energy_ledger.record_tick(0.0, 0.0, total_e0, 0.0, 0.0, 0.0, 0.0)
    return st


def compute_opt_digest(st: OptWorldState) -> str:
    """Canonical SHA-256 over live agents (ordered by agent_id), dynamic map fields, RNG, and ledgers."""
    h = hashlib.sha256()
    h.update(np.int64(st.tick).tobytes())
    h.update(np.int32(st.n_alive).tobytes())
    h.update(np.int64(st.next_agent_id).tobytes())

    idx = st.alive_by_id[: st.n_alive]
    for arr in (
        st.biome_id,
        st.food,
        st.k_eff,
        st.r_eff,
        st.agent_count,
        st.agent_id[idx],
        st.x[idx],
        st.y[idx],
        st.energy[idx],
        st.age[idx],
        st.last_action[idx],
        st.heading[idx],
        st.mem_x[idx],
        st.mem_y[idx],
        st.mem_food[idx],
        st.mem_tick[idx],
        st.genome[idx],
        st.lineage_id[idx],
        st.parent_id[idx],
        st.generation[idx],
        st.birth_tick[idx],
        st.birth_x[idx],
        st.birth_y[idx],
        st.birth_biome[idx],
        st.rng_states,
        st.food_ledger.to_array(),
        st.energy_ledger.to_array(),
    ):
        a = np.ascontiguousarray(arr)
        if np.issubdtype(a.dtype, np.floating):
            a = a.copy()
            a[a == 0.0] = 0.0
        h.update(a.tobytes())
    return h.hexdigest()


class GenesisOptNumbaPrototype(SimulationPrototype):
    """Variant A1: Evolved Genesis SoA + Numba @njit engine."""

    name = "Genesis Evolved Core (Opt SoA + Numba)"
    variant_code = "A1"

    def __init__(self) -> None:
        self.spec: ScenarioSpec | None = None
        self.state: OptWorldState | None = None
        self._gene_means = np.zeros(NUM_GENES, dtype=np.float64)
        self._gene_stds = np.zeros(NUM_GENES, dtype=np.float64)

    def setup(self, spec: ScenarioSpec) -> None:
        self.spec = spec
        self.state = create_opt_state(spec.to_sim_config())

    def step(self) -> TickReport:
        assert self.state is not None and self.spec is not None
        st = self.state
        cfg = st.config
        st.tick += 1

        # Ensure pool can accommodate even 100% reproduction burst
        st.grow_pool_if_needed(st.n_alive + 64)

        regen_total, cap_clip_loss = step_environment_kernel(
            st.food,
            st.k_base,
            st.r_base,
            st.passable,
            st.m_ones,
            st.m_ones,
            st.k_eff,
            st.r_eff,
            st.tick,
            cfg.season.amplitude,
            cfg.season.period,
            cfg.season.s_min,
            cfg.season.epsilon,
        )

        (
            st.n_free,
            st.n_alive,
            st.active_lineages,
            deaths_starv,
            deaths_age,
            metabolism_burn,
            death_loss,
        ) = step_aging_opt_kernel(
            st.alive_by_id,
            st.n_alive,
            st.alive,
            st.x,
            st.y,
            st.energy,
            st.age,
            st.last_action,
            st.genome,
            st.lineage_id,
            st.lineage_counts,
            st.active_lineages,
            st.agent_count,
            st.free_slots,
            st.n_free,
            st.rng_states,
            st.params,
        )

        n_order = st.n_alive
        st.order_buf[:n_order] = st.alive_by_id[:n_order]
        if cfg.activation_order == "random" and n_order > 1:
            rng_shuffle_int32(st.rng_states, RNG_ORDER, st.order_buf, n_order)

        (
            st.n_free,
            st.n_alive,
            st.next_agent_id,
            births,
            act_forage,
            act_move,
            act_reproduce,
            act_rest,
            harvested_food,
            harvested_energy,
            assimilation_loss,
            move_burn,
            repro_overhead,
        ) = step_agents_opt_kernel(
            st.order_buf,
            n_order,
            st.alive_by_id,
            st.tick,
            st.width,
            st.height,
            st.biome_id,
            st.food,
            st.passable,
            st.agent_count,
            st.max_density,
            st.move_cost_mult,
            st.agent_id,
            st.alive,
            st.x,
            st.y,
            st.energy,
            st.age,
            st.last_action,
            st.heading,
            st.mem_x,
            st.mem_y,
            st.mem_food,
            st.mem_tick,
            st.genome,
            st.lineage_id,
            st.lineage_counts,
            st.parent_id,
            st.generation,
            st.birth_tick,
            st.birth_x,
            st.birth_y,
            st.birth_biome,
            st.free_slots,
            st.n_free,
            st.n_alive,
            st.next_agent_id,
            st.rng_states,
            st.params,
        )

        st.food_ledger.record_tick(regen_total, harvested_food, cap_clip_loss, 0.0)
        st.energy_ledger.record_tick(
            harvested_energy, assimilation_loss, 0.0, metabolism_burn, move_burn, repro_overhead, death_loss
        )

        total_food = float(sum_2d_kernel(st.food))
        tot_e, mean_age, mean_gen = compute_stats_kernel(
            st.alive_by_id,
            st.n_alive,
            st.energy,
            st.age,
            st.generation,
            st.genome,
            self.spec.collect_stats,
            self._gene_means,
            self._gene_stds,
        )

        mean_genes = tuple(float(v) for v in self._gene_means) if (self.spec.collect_stats and st.n_alive > 0) else ()
        std_genes = tuple(float(v) for v in self._gene_stds) if (self.spec.collect_stats and st.n_alive > 0) else ()

        return TickReport(
            tick=st.tick,
            n_alive=st.n_alive,
            births=births,
            deaths_starvation=deaths_starv,
            deaths_age=deaths_age,
            act_forage=act_forage,
            act_move=act_move,
            act_reproduce=act_reproduce,
            act_rest=act_rest,
            total_food=total_food,
            total_energy=tot_e,
            regen=regen_total,
            harvested=harvested_food,
            cap_clip_loss=cap_clip_loss,
            shock_loss=0.0,
            harvested_energy=harvested_energy,
            assimilation_loss=assimilation_loss,
            metabolism_burn=metabolism_burn,
            move_burn=move_burn,
            repro_overhead=repro_overhead,
            death_loss=death_loss,
            mean_age=mean_age,
            mean_generation=mean_gen,
            active_lineages=st.active_lineages,
            mean_genes=mean_genes,
            std_genes=std_genes,
        )

    def save_checkpoint(self, directory: Path) -> int:
        assert self.state is not None
        st = self.state
        directory.mkdir(parents=True, exist_ok=True)
        npz_path = directory / "checkpoint.npz"
        json_path = directory / "checkpoint.json"
        idx = st.alive_by_id[: st.n_alive]

        # Compact active-only checkpoint (scales as O(n_alive), preserving exact slot positions for bitwise replay)
        np.savez_compressed(
            npz_path,
            biome_id=st.biome_id,
            k_base=st.k_base,
            r_base=st.r_base,
            max_density=st.max_density,
            move_cost_mult=st.move_cost_mult,
            passable=st.passable,
            food=st.food,
            k_eff=st.k_eff,
            r_eff=st.r_eff,
            agent_count=st.agent_count,
            alive_by_id=idx,
            free_slots=st.free_slots[: st.n_free],
            lineage_counts=st.lineage_counts,
            agent_id=st.agent_id[idx],
            x=st.x[idx],
            y=st.y[idx],
            energy=st.energy[idx],
            age=st.age[idx],
            last_action=st.last_action[idx],
            heading=st.heading[idx],
            mem_x=st.mem_x[idx],
            mem_y=st.mem_y[idx],
            mem_food=st.mem_food[idx],
            mem_tick=st.mem_tick[idx],
            genome=st.genome[idx],
            lineage_id=st.lineage_id[idx],
            parent_id=st.parent_id[idx],
            generation=st.generation[idx],
            birth_tick=st.birth_tick[idx],
            birth_x=st.birth_x[idx],
            birth_y=st.birth_y[idx],
            birth_biome=st.birth_biome[idx],
            rng_states=st.rng_states,
        )
        meta = {
            "tick": int(st.tick),
            "cap": int(st.alive.shape[0]),
            "n_free": int(st.n_free),
            "n_alive": int(st.n_alive),
            "active_lineages": int(st.active_lineages),
            "next_agent_id": int(st.next_agent_id),
            "initial_food_total": float(st.initial_food_total),
            "config": st.config.to_dict(),
            "rng_states": rng_states_to_json_strings(st.rng_states),
            "food_ledger": st.food_ledger.__dict__,
            "energy_ledger": st.energy_ledger.__dict__,
            "digest": compute_opt_digest(st),
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return int(npz_path.stat().st_size + json_path.stat().st_size)

    def load_checkpoint(self, directory: Path) -> None:
        npz_path = directory / "checkpoint.npz"
        json_path = directory / "checkpoint.json"
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        cfg = SimConfig.from_dict(meta["config"])
        cap = int(meta["cap"])
        n_alive = int(meta["n_alive"])
        n_free = int(meta["n_free"])

        with np.load(npz_path) as data:
            h, w = data["food"].shape
            idx = data["alive_by_id"].astype(np.int32)

            alive = np.zeros(cap, dtype=np.bool_)
            alive[idx] = True
            alive_by_id = np.zeros(cap, dtype=np.int32)
            alive_by_id[:n_alive] = idx
            free_slots = np.zeros(cap, dtype=np.int32)
            free_slots[:n_free] = data["free_slots"]

            def _restore_1d(name: str, fill: Any, dtype: Any) -> np.ndarray:
                arr = np.full(cap, fill, dtype=dtype)
                arr[idx] = data[name]
                return arr

            genome = np.zeros((cap, NUM_GENES), dtype=np.float64)
            genome[idx] = data["genome"]

            rng_npz = data["rng_states"].astype(np.uint64).copy()
            rng_json = rng_states_from_json_strings(meta["rng_states"])
            if not np.array_equal(rng_npz, rng_json):
                raise ValueError("RNG state mismatch in OptWorldState checkpoint")

            st = OptWorldState(
                config=cfg,
                params=build_kernel_params(cfg),
                tick=int(meta["tick"]),
                width=w,
                height=h,
                biome_id=data["biome_id"].copy(),
                k_base=data["k_base"].copy(),
                r_base=data["r_base"].copy(),
                max_density=data["max_density"].copy(),
                move_cost_mult=data["move_cost_mult"].copy(),
                passable=data["passable"].copy(),
                food=data["food"].copy(),
                k_eff=data["k_eff"].copy(),
                r_eff=data["r_eff"].copy(),
                m_ones=np.ones((h, w), dtype=np.float64),
                agent_count=data["agent_count"].copy(),
                agent_id=_restore_1d("agent_id", -1, np.int64),
                alive=alive,
                x=_restore_1d("x", 0, np.int16),
                y=_restore_1d("y", 0, np.int16),
                energy=_restore_1d("energy", 0.0, np.float64),
                age=_restore_1d("age", 0, np.int32),
                last_action=_restore_1d("last_action", ACTION_NONE, np.uint8),
                heading=_restore_1d("heading", -1, np.int8),
                mem_x=_restore_1d("mem_x", -1, np.int16),
                mem_y=_restore_1d("mem_y", -1, np.int16),
                mem_food=_restore_1d("mem_food", 0.0, np.float64),
                mem_tick=_restore_1d("mem_tick", -1, np.int32),
                genome=genome,
                lineage_id=_restore_1d("lineage_id", -1, np.int64),
                parent_id=_restore_1d("parent_id", -1, np.int64),
                generation=_restore_1d("generation", 0, np.int32),
                birth_tick=_restore_1d("birth_tick", 0, np.int32),
                birth_x=_restore_1d("birth_x", 0, np.int16),
                birth_y=_restore_1d("birth_y", 0, np.int16),
                birth_biome=_restore_1d("birth_biome", 0, np.uint8),
                alive_by_id=alive_by_id,
                order_buf=np.zeros(cap, dtype=np.int32),
                lineage_counts=data["lineage_counts"].copy(),
                active_lineages=int(meta["active_lineages"]),
                free_slots=free_slots,
                n_free=n_free,
                n_alive=n_alive,
                next_agent_id=int(meta["next_agent_id"]),
                rng_states=rng_npz,
                food_ledger=FoodLedger(**meta["food_ledger"]),
                energy_ledger=EnergyLedger(**meta["energy_ledger"]),
                initial_food_total=float(meta["initial_food_total"]),
            )
        if compute_opt_digest(st) != meta["digest"]:
            raise ValueError("Checkpoint digest mismatch after load!")
        self.state = st

    def state_digest(self) -> str:
        assert self.state is not None
        return compute_opt_digest(self.state)

    def total_food_and_energy(self) -> tuple[float, float]:
        assert self.state is not None
        st = self.state
        idx = st.alive_by_id[: st.n_alive]
        return float(sum_2d_kernel(st.food)), float(np.sum(st.energy[idx]))

    def check_domain_invariants(self) -> dict[str, Any]:
        assert self.state is not None
        st = self.state
        g = st.config.genetics
        idx = st.alive_by_id[: st.n_alive]
        # Also verify alive_by_id strict sort invariant!
        id_sorted_ok = bool(st.n_alive <= 1 or np.all(np.diff(st.agent_id[idx]) > 0))
        food_ok = bool(not np.isnan(st.food).any() and np.all(st.food >= 0.0) and np.all(st.food <= st.k_eff + 1e-12))
        dens_ok = bool(
            np.all(st.agent_count >= 0)
            and np.all(st.agent_count <= st.max_density)
            and int(np.sum(st.agent_count)) == st.n_alive
            and int(np.sum(st.alive)) == st.n_alive
        )
        energy_ok = True
        genes_ok = True
        if st.n_alive > 0:
            emax = g.e_max_min + g.e_max_span * st.genome[idx, GENE_STORAGE]
            energy_ok = bool(
                not np.isnan(st.energy[idx]).any()
                and np.all(st.energy[idx] >= 0.0)
                and np.all(st.energy[idx] <= emax + 1e-12)
            )
            genes_ok = bool(np.all((st.genome[idx] >= 0.0) & (st.genome[idx] <= 1.0)))
        all_ok = id_sorted_ok and food_ok and dens_ok and energy_ok and genes_ok
        return {
            "id_sorted_invariant": id_sorted_ok,
            "food_bounds": food_ok,
            "density_bounds": dens_ok,
            "energy_bounds": energy_ok,
            "genome_bounds": genes_ok,
            "all_ok": all_ok,
        }
