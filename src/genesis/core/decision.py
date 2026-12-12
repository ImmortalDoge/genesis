"""Explainable Utility AI (unified H_plan=20 scale), local memory, and P1a+ 8-neighbor precomputation."""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from genesis.core.decision_log import (
    MOVE_REASON_EXPLORE_HEADING,
    MOVE_REASON_EXPLORE_RANDOM,
    MOVE_REASON_MEMORY_TARGET,
    MOVE_REASON_NONE,
    MOVE_REASON_VISIBLE_TARGET,
)
from genesis.core.genetics import (
    GENE_MOBILITY,
    GENE_STORAGE,
    GENE_VISION,
    energy_max_from_gene,
    harvest_rate_from_gene,
    move_base_from_gene,
    vision_radius_cont,
)
from genesis.core.rng import RNG_AGENTS, rng_randint, rng_uniform
from genesis.core.state import (
    ACTION_FORAGE,
    ACTION_MOVE,
    ACTION_REPRODUCE,
    ACTION_REST,
    DX_8,
    DY_8,
    KernelParams,
    WorldState,
    build_kernel_params,
)


@nb.njit(fastmath=False, parallel=False, cache=True)
def chebyshev_dist(x1: int, y1: int, x2: int, y2: int) -> int:
    dx = x1 - x2
    if dx < 0:
        dx = -dx
    dy = y1 - y2
    if dy < 0:
        dy = -dy
    return dx if dx > dy else dy


@nb.njit(fastmath=False, parallel=False, cache=True)
def _cheb_delta(dx: int, dy: int) -> int:
    ax = -dx if dx < 0 else dx
    ay = -dy if dy < 0 else dy
    return ax if ax > ay else ay


@nb.njit(fastmath=False, parallel=False, cache=True)
def _first_step_precomputed_legacy_rng(
    dx: int,
    dy: int,
    cur_dist: int,
    nb_feasible: np.ndarray,
    nb_cost: np.ndarray,
    rng_states: np.ndarray,
    stream: int,
) -> tuple[int, float]:
    """Select optimal feasible neighbor using precomputed 8-dir tables with EXACT v0.1a.2 RNG draw order (P1a+)."""
    best_dir = -1
    best_dist = cur_dist
    best_cost = 1e300
    tie_count = 0

    for d in range(8):
        if not nb_feasible[d]:
            continue
        nd = _cheb_delta(dx - int(DX_8[d]), dy - int(DY_8[d]))
        if nd >= cur_dist:
            continue
        cost = nb_cost[d]
        if nd < best_dist or (nd == best_dist and cost < best_cost - 1e-12):
            best_dir = d
            best_dist = nd
            best_cost = cost
            tie_count = 1
        elif nd == best_dist and abs(cost - best_cost) <= 1e-12:
            tie_count += 1
            if rng_uniform(rng_states, stream) < (1.0 / tie_count):
                best_dir = d
                best_cost = cost

    if best_dir < 0:
        return -1, 0.0
    return best_dir, best_cost


@nb.njit(fastmath=False, parallel=False, cache=True)
def first_step_toward(
    ax: int,
    ay: int,
    tx: int,
    ty: int,
    width: int,
    height: int,
    passable: np.ndarray,
    agent_count: np.ndarray,
    max_density: np.ndarray,
    move_cost_mult: np.ndarray,
    move_base: float,
    energy: float,
    rng_states: np.ndarray,
    stream: int,
) -> tuple[int, float]:
    """Select optimal feasible neighbor strictly reducing Chebyshev distance to (tx, ty)."""
    cur_dist = chebyshev_dist(ax, ay, tx, ty)
    if cur_dist == 0:
        return -1, 0.0

    best_dir = -1
    best_dist = cur_dist
    best_cost = 1e300
    tie_count = 0

    for d in range(8):
        nx = ax + int(DX_8[d])
        ny = ay + int(DY_8[d])
        if nx < 0 or nx >= width or ny < 0 or ny >= height:
            continue
        if not passable[ny, nx]:
            continue
        if agent_count[ny, nx] >= max_density[ny, nx]:
            continue
        cost = move_base * move_cost_mult[ny, nx]
        if energy < cost:
            continue
        nd = chebyshev_dist(nx, ny, tx, ty)
        if nd >= cur_dist:
            continue

        if nd < best_dist or (nd == best_dist and cost < best_cost - 1e-12):
            best_dir = d
            best_dist = nd
            best_cost = cost
            tie_count = 1
        elif nd == best_dist and abs(cost - best_cost) <= 1e-12:
            tie_count += 1
            if rng_uniform(rng_states, stream) < (1.0 / tie_count):
                best_dir = d
                best_cost = cost

    if best_dir < 0:
        return -1, 0.0
    return best_dir, best_cost


@nb.njit(fastmath=False, parallel=False, cache=True)
def unified_cell_score(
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
    """Unified expected net energy gain over H_plan ticks divided by fixed e_ref."""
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


@nb.njit(fastmath=False, parallel=False, cache=True)
def evaluate_agent_decision_p1a_plus(
    slot: int,
    tick: int,
    width: int,
    height: int,
    food: np.ndarray,
    passable: np.ndarray,
    agent_count: np.ndarray,
    max_density: np.ndarray,
    move_cost_mult: np.ndarray,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    energy_arr: np.ndarray,
    age_arr: np.ndarray,
    heading_arr: np.ndarray,
    mem_x_arr: np.ndarray,
    mem_y_arr: np.ndarray,
    mem_food_arr: np.ndarray,
    mem_tick_arr: np.ndarray,
    genome_arr: np.ndarray,
    n_alive: int,
    cap: int,
    rng_states: np.ndarray,
    p: KernelParams,
    update_memory: bool,
    nb_feasible: np.ndarray,
    nb_cost: np.ndarray,
    feasible_dirs: np.ndarray,
) -> tuple[int, int, float, float, float, float, bool, float, float, int, int, int, float, int, int]:
    """Compute Utility AI decision for `slot` with P1a+ 8-neighbor precomputation (bitwise-identical to v0.1a.2).

    Returns (action, move_dir, u_forage, u_move, u_repro, u_rest, pool_full_blocked,
             score_c0, best_target_score, target_x, target_y, move_reason, v_mem, mem_x, mem_y).
    """
    ax = int(x_arr[slot])
    ay = int(y_arr[slot])
    e = energy_arr[slot]
    age = int(age_arr[slot])

    g_v = genome_arr[slot, GENE_VISION]
    g_s = genome_arr[slot, GENE_STORAGE]
    g_m = genome_arr[slot, GENE_MOBILITY]

    r_cont = vision_radius_cont(g_v, p.r_min, p.r_span)
    r_sq = r_cont * r_cont
    r_int = int(math.floor(r_cont))
    e_max = energy_max_from_gene(g_s, p.e_max_min, p.e_max_span)
    e_room = e_max - e
    if e_room < 0.0:
        e_room = 0.0
    move_base = move_base_from_gene(g_m, p.move_base_max, p.move_base_span)
    h_rate = harvest_rate_from_gene(g_m, p.harvest_max, p.harvest_span)

    # Precompute 8 neighbor feasibility & move costs ONCE per agent (P1a+)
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

    # --- 1. Local memory decay / reset ---
    mx = int(mem_x_arr[slot])
    my = int(mem_y_arr[slot])
    mfood = mem_food_arr[slot]
    mtick = int(mem_tick_arr[slot])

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

    # --- 2. Scan Euclidean circle for memory update & best visible target ---
    y0 = ay - r_int
    if y0 < 0:
        y0 = 0
    y1 = ay + r_int
    if y1 >= height:
        y1 = height - 1
    x0 = ax - r_int
    if x0 < 0:
        x0 = 0
    x1 = ax + r_int
    if x1 >= width:
        x1 = width - 1

    best_vis_food = -1.0
    best_vis_fx = -1
    best_vis_fy = -1

    count_c0_others = int(agent_count[ay, ax]) - 1
    if count_c0_others < 0:
        count_c0_others = 0
    score_c0 = unified_cell_score(
        f_c0,
        0,
        p.h_plan,
        p.k_patch,
        h_rate,
        p.conv_eff,
        e_room,
        e_max,
        p.e_ref,
        0.0,
        0.0,
        p.w_dist,
        count_c0_others,
        int(max_density[ay, ax]),
        p.w_crowd,
    )

    best_target_score = -1e300
    best_target_dir = -1
    best_target_ties = 0
    best_target_x = -1
    best_target_y = -1
    best_target_kind = MOVE_REASON_NONE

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

            if dx == 0 and dy == 0:
                continue
            if n_feasible == 0:
                continue
            if agent_count[cy, cx] >= max_density[cy, cx]:
                continue

            dist = _cheb_delta(dx, dy)
            step_dir, step_cost = _first_step_precomputed_legacy_rng(
                dx, dy, dist, nb_feasible, nb_cost, rng_states, RNG_AGENTS
            )
            if step_dir < 0:
                continue
            dest_cost = move_base * move_cost_mult[cy, cx]
            sc = unified_cell_score(
                fc,
                dist,
                p.h_plan,
                p.k_patch,
                h_rate,
                p.conv_eff,
                e_room,
                e_max,
                p.e_ref,
                step_cost,
                dest_cost,
                p.w_dist,
                int(agent_count[cy, cx]),
                int(max_density[cy, cx]),
                p.w_crowd,
            )
            if sc > best_target_score + 1e-12:
                best_target_score = sc
                best_target_dir = step_dir
                best_target_ties = 1
                best_target_x = cx
                best_target_y = cy
                best_target_kind = MOVE_REASON_VISIBLE_TARGET
            elif abs(sc - best_target_score) <= 1e-12:
                best_target_ties += 1
                if rng_uniform(rng_states, RNG_AGENTS) < (1.0 / best_target_ties):
                    best_target_dir = step_dir
                    best_target_x = cx
                    best_target_y = cy
                    best_target_kind = MOVE_REASON_VISIBLE_TARGET

    # Update memory if a richer cell was seen
    if best_vis_food >= p.f_mem_min and best_vis_food > v_mem:
        mx = best_vis_fx
        my = best_vis_fy
        mfood = best_vis_food
        mtick = tick
        v_mem = best_vis_food

    if update_memory:
        mem_x_arr[slot] = np.int16(mx)
        mem_y_arr[slot] = np.int16(my)
        mem_food_arr[slot] = mfood
        mem_tick_arr[slot] = np.int32(mtick)

    # --- 3. Evaluate remembered cell if OUTSIDE current Euclidean vision circle ---
    if n_feasible > 0 and mx >= 0 and v_mem >= p.f_mem_min:
        dmx = mx - ax
        dmy = my - ay
        if dmx * dmx + dmy * dmy > r_sq:
            dist_m = _cheb_delta(dmx, dmy)
            step_dir, step_cost = _first_step_precomputed_legacy_rng(
                dmx, dmy, dist_m, nb_feasible, nb_cost, rng_states, RNG_AGENTS
            )
            if step_dir >= 0:
                dest_cost_m = move_base * move_cost_mult[my, mx]
                sc_m = unified_cell_score(
                    v_mem,
                    dist_m,
                    p.h_plan,
                    p.k_patch,
                    h_rate,
                    p.conv_eff,
                    e_room,
                    e_max,
                    p.e_ref,
                    step_cost,
                    dest_cost_m,
                    p.w_dist,
                    0,
                    int(max_density[my, mx]),
                    p.w_crowd,
                )
                if sc_m > best_target_score + 1e-12:
                    best_target_score = sc_m
                    best_target_dir = step_dir
                    best_target_ties = 1
                    best_target_x = mx
                    best_target_y = my
                    best_target_kind = MOVE_REASON_MEMORY_TARGET
                elif abs(sc_m - best_target_score) <= 1e-12:
                    best_target_ties += 1
                    if rng_uniform(rng_states, RNG_AGENTS) < (1.0 / best_target_ties):
                        best_target_dir = step_dir
                        best_target_x = mx
                        best_target_y = my
                        best_target_kind = MOVE_REASON_MEMORY_TARGET

    # --- 4. Compute 4 action utilities ---
    neg_inf = -1e300

    if f_c0 > 0.0 and e_room > 0.0:
        u_forage = p.w_f * score_c0
    else:
        u_forage = neg_inf

    u_move = neg_inf
    chosen_move_dir = -1
    move_reason = MOVE_REASON_NONE
    target_x = -1
    target_y = -1
    if n_feasible > 0:
        if best_target_dir >= 0 and best_target_score > score_c0 + p.margin:
            u_move = p.w_m * best_target_score
            chosen_move_dir = best_target_dir
            move_reason = best_target_kind
            target_x = best_target_x
            target_y = best_target_y
        elif f_c0 < p.f_mem_min:
            cur_h = int(heading_arr[slot])
            cand_dir = -1
            used_heading = False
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
                    used_heading = True
            if cand_dir < 0:
                pick = rng_randint(rng_states, RNG_AGENTS, 0, n_feasible)
                cand_dir = int(feasible_dirs[pick])

            scost = nb_cost[cand_dir]
            u_move = p.w_m * (p.u_explore_max * (1.0 - e / e_max) - scost / p.e_ref)
            chosen_move_dir = cand_dir
            move_reason = MOVE_REASON_EXPLORE_HEADING if used_heading else MOVE_REASON_EXPLORE_RANDOM
            target_x = ax + int(DX_8[cand_dir])
            target_y = ay + int(DY_8[cand_dir])

    u_repro = neg_inf
    pool_full_blocked = False
    if age >= p.maturity_age and e >= p.e_repro_threshold and e > p.e_overhead:
        if n_alive >= cap:
            pool_full_blocked = True
        else:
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

    # Strict tie-breaking priority: FORAGE > REPRODUCE > MOVE > REST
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

    return (
        best_action,
        chosen_move_dir,
        u_forage,
        u_move,
        u_repro,
        u_rest,
        pool_full_blocked,
        score_c0,
        best_target_score,
        target_x,
        target_y,
        move_reason,
        v_mem,
        mx,
        my,
    )


def explain_agent_decision(state: WorldState, slot: int) -> dict[str, float | int | str]:
    """On-demand read-only Utility AI breakdown on current (post-tick) WorldState without mutating state.

    Note: Evaluates the current post-tick environment and agent state. For true pre-tick Utility AI
    logging at the exact moment of decision inside the simulation loop, use `DecisionTracker` (ENG-07).
    """
    if not state.alive[slot]:
        raise ValueError(f"Slot {slot} is not alive.")
    p = build_kernel_params(state.config)
    rng_copy = state.rng_states.copy()
    nb_feasible = np.empty(8, dtype=np.bool_)
    nb_cost = np.empty(8, dtype=np.float64)
    feasible_dirs = np.empty(8, dtype=np.int8)
    (
        action,
        move_dir,
        u_f,
        u_m,
        u_r,
        u_rest,
        pool_blocked,
        _score_c0,
        _best_target_score,
        _target_x,
        _target_y,
        _move_reason,
        _v_mem,
        _mx,
        _my,
    ) = evaluate_agent_decision_p1a_plus(
        slot,
        state.tick,
        state.width,
        state.height,
        state.food,
        state.passable,
        state.agent_count,
        state.max_density,
        state.move_cost_mult,
        state.x,
        state.y,
        state.energy,
        state.age,
        state.heading,
        state.mem_x,
        state.mem_y,
        state.mem_food,
        state.mem_tick,
        state.genome,
        state.n_alive,
        state.cap,
        rng_copy,
        p,
        False,
        nb_feasible,
        nb_cost,
        feasible_dirs,
    )
    names = {
        ACTION_FORAGE: "FORAGE",
        ACTION_MOVE: "MOVE",
        ACTION_REPRODUCE: "REPRODUCE",
        ACTION_REST: "REST",
    }
    return {
        "agent_id": int(state.agent_id[slot]),
        "action": names[int(action)],
        "move_dir": int(move_dir),
        "u_forage": float(u_f),
        "u_move": float(u_m),
        "u_reproduce": float(u_r),
        "u_rest": float(u_rest),
        "pool_full_blocked": bool(pool_blocked),
    }
