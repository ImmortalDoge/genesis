"""Explainable Utility AI v2.0: Geometry G1 (Octile + sqrt(2) + no corner-cutting), P1b single-draw tie-break, SplitMix64."""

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
    GENE_REPRO_STRATEGY,
    GENE_SOCIALITY,
    GENE_STORAGE,
    GENE_VISION,
    energy_max_from_gene,
    harvest_rate_from_gene,
    move_base_from_gene,
    repro_threshold_from_gene,
    vision_radius_cont,
)
from genesis.core.pedigree import compute_coancestry_njit
from genesis.core.rng import (
    PURPOSE_EXPLORE_FALLBACK,
    PURPOSE_EXPLORE_HEADING,
    PURPOSE_FIRST_STEP_TIE,
    PURPOSE_SHARE_TIE,
    PURPOSE_TARGET_TIE_BASE,
    agent_u64,
    agent_uniform,
)
from genesis.core.state import (
    ACTION_FORAGE,
    ACTION_MOVE,
    ACTION_REPRODUCE,
    ACTION_REST,
    ACTION_SHARE,
    DIR8_STEP_MULT,
    DX_8,
    DY_8,
    SQRT2,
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
def octile_dist_delta(dx: int, dy: int) -> float:
    """Octile distance for integer offset (dx, dy): (max - min) + sqrt(2) * min."""
    ax = -dx if dx < 0 else dx
    ay = -dy if dy < 0 else dy
    if ax < ay:
        mn = ax
        mx = ay
    else:
        mn = ay
        mx = ax
    return float(mx - mn) + SQRT2 * float(mn)


@nb.njit(fastmath=False, parallel=False, cache=True)
def octile_dist(x1: int, y1: int, x2: int, y2: int) -> float:
    return octile_dist_delta(x1 - x2, y1 - y2)


@nb.njit(fastmath=False, parallel=False, cache=True)
def is_step_allowed(
    ax: int,
    ay: int,
    d: int,
    width: int,
    height: int,
    passable: np.ndarray,
    no_corner_cutting: bool,
) -> bool:
    """Check bounds, target passability, and G1 no-corner-cutting rule for direction `d`."""
    nx = ax + int(DX_8[d])
    ny = ay + int(DY_8[d])
    if nx < 0 or nx >= width or ny < 0 or ny >= height:
        return False
    if not passable[ny, nx]:
        return False
    if no_corner_cutting and (d & 1) == 1:
        if not (passable[ay, nx] or passable[ny, ax]):
            return False
    return True


@nb.njit(fastmath=False, parallel=False, cache=True)
def _min_travel_to_target(
    dx: int,
    dy: int,
    nb_feasible: np.ndarray,
    nb_cost: np.ndarray,
    dest_step_cost: float,
    w_dist: float,
    geometry_octile: bool,
) -> tuple[bool, float]:
    """Compute minimum estimated travel cost to offset (dx, dy) with ZERO PRNG draws (P1b)."""
    if geometry_octile:
        cur_oct = octile_dist_delta(dx, dy)
        found = False
        best_est = 1e300
        best_geom = 1e300
        for d in range(8):
            if not nb_feasible[d]:
                continue
            rem_oct = octile_dist_delta(dx - int(DX_8[d]), dy - int(DY_8[d]))
            if rem_oct >= cur_oct - 1e-9:
                continue
            est = nb_cost[d] + w_dist * rem_oct * dest_step_cost
            geom = DIR8_STEP_MULT[d] + rem_oct
            if (
                not found
                or est < best_est - 1e-12
                or (abs(est - best_est) <= 1e-12 and geom < best_geom - 1e-12)
            ):
                found = True
                best_est = est
                best_geom = geom
        return found, best_est

    # Legacy Chebyshev mode (for TOST compatibility)
    cur_dist = _cheb_delta(dx, dy)
    found = False
    best_nd = cur_dist
    best_c = 1e300
    for d in range(8):
        if not nb_feasible[d]:
            continue
        nd = _cheb_delta(dx - int(DX_8[d]), dy - int(DY_8[d]))
        if nd >= cur_dist:
            continue
        c = nb_cost[d]
        if not found or nd < best_nd or (nd == best_nd and c < best_c - 1e-12):
            found = True
            best_nd = nd
            best_c = c
    if not found:
        return False, 0.0
    return True, best_c + w_dist * float(cur_dist - 1) * dest_step_cost


@nb.njit(fastmath=False, parallel=False, cache=True)
def _pick_first_step_p1b(
    dx: int,
    dy: int,
    nb_feasible: np.ndarray,
    nb_cost: np.ndarray,
    dest_step_cost: float,
    w_dist: float,
    geometry_octile: bool,
    sim_seed_u64: np.uint64,
    u_tick: np.uint64,
    aid_u64: np.uint64,
    tied_dirs: np.ndarray,
) -> int:
    """Resolve optimal first-step direction ONCE for the winning target via SplitMix64 (P1b)."""
    n_ties = 0
    if geometry_octile:
        cur_oct = octile_dist_delta(dx, dy)
        best_est = 1e300
        best_geom = 1e300
        for d in range(8):
            if not nb_feasible[d]:
                continue
            rem_oct = octile_dist_delta(dx - int(DX_8[d]), dy - int(DY_8[d]))
            if rem_oct >= cur_oct - 1e-9:
                continue
            est = nb_cost[d] + w_dist * rem_oct * dest_step_cost
            geom = DIR8_STEP_MULT[d] + rem_oct
            if (
                n_ties == 0
                or est < best_est - 1e-12
                or (abs(est - best_est) <= 1e-12 and geom < best_geom - 1e-12)
            ):
                best_est = est
                best_geom = geom
                tied_dirs[0] = np.int8(d)
                n_ties = 1
            elif abs(est - best_est) <= 1e-12 and abs(geom - best_geom) <= 1e-12:
                tied_dirs[n_ties] = np.int8(d)
                n_ties += 1
    else:
        cur_dist = _cheb_delta(dx, dy)
        best_nd = cur_dist
        best_c = 1e300
        for d in range(8):
            if not nb_feasible[d]:
                continue
            nd = _cheb_delta(dx - int(DX_8[d]), dy - int(DY_8[d]))
            if nd >= cur_dist:
                continue
            c = nb_cost[d]
            if n_ties == 0 or nd < best_nd or (nd == best_nd and c < best_c - 1e-12):
                best_nd = nd
                best_c = c
                tied_dirs[0] = np.int8(d)
                n_ties = 1
            elif nd == best_nd and abs(c - best_c) <= 1e-12:
                tied_dirs[n_ties] = np.int8(d)
                n_ties += 1

    if n_ties == 0:
        return -1
    if n_ties == 1:
        return int(tied_dirs[0])
    pick = int(agent_u64(sim_seed_u64, u_tick, aid_u64, PURPOSE_FIRST_STEP_TIE) % np.uint64(n_ties))
    return int(tied_dirs[pick])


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
    w_dist: float,
    geometry_octile: bool,
    no_corner_cutting: bool,
    sim_seed_u64: np.uint64,
    u_tick: np.uint64,
    aid_u64: np.uint64,
) -> tuple[int, float, float]:
    """Standalone helper: select optimal feasible first step toward (tx, ty).

    Returns (chosen_dir, first_step_cost, min_est_travel). Returns (-1, 0.0, 0.0) if unreachable.
    """
    dx = tx - ax
    dy = ty - ay
    if dx == 0 and dy == 0:
        return -1, 0.0, 0.0

    nb_feasible = np.empty(8, dtype=np.bool_)
    nb_cost = np.empty(8, dtype=np.float64)
    tied_dirs = np.empty(8, dtype=np.int8)

    for d in range(8):
        if is_step_allowed(ax, ay, d, width, height, passable, no_corner_cutting):
            nx = ax + int(DX_8[d])
            ny = ay + int(DY_8[d])
            step_mult = DIR8_STEP_MULT[d] if geometry_octile else 1.0
            c = move_base * move_cost_mult[ny, nx] * step_mult
            nb_cost[d] = c
            nb_feasible[d] = agent_count[ny, nx] < max_density[ny, nx] and energy >= c
        else:
            nb_feasible[d] = False
            nb_cost[d] = 1e300

    dest_step_cost = move_base * move_cost_mult[ty, tx]
    found, min_travel = _min_travel_to_target(
        dx, dy, nb_feasible, nb_cost, dest_step_cost, w_dist, geometry_octile
    )
    if not found:
        return -1, 0.0, 0.0

    chosen = _pick_first_step_p1b(
        dx,
        dy,
        nb_feasible,
        nb_cost,
        dest_step_cost,
        w_dist,
        geometry_octile,
        sim_seed_u64,
        u_tick,
        aid_u64,
        tied_dirs,
    )
    if chosen < 0:
        return -1, 0.0, 0.0
    return chosen, nb_cost[chosen], min_travel


@nb.njit(fastmath=False, parallel=False, cache=True)
def unified_cell_score(
    f_val: float,
    d_ticks: int,
    min_travel: float,
    h_plan: int,
    k_patch: float,
    harvest_rate: float,
    conv_eff: float,
    e_room: float,
    e_max: float,
    e_ref: float,
    count_others: int,
    max_dens: int,
    w_crowd: float,
) -> float:
    """Unified expected net energy gain over H_plan ticks divided by fixed e_ref (v2.0)."""
    travel = 0.0 if d_ticks == 0 else min_travel

    e_room_arrival = e_room + travel
    if e_room_arrival > e_max:
        e_room_arrival = e_max

    t_eat = h_plan - d_ticks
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
def harvest_mult_from_age(age: int, p: KernelParams) -> float:
    """3-phase aging harvest efficiency curve (§4.2); returns 1.0 in gompertz_1phase mode."""
    if not p.aging_three_phase:
        return 1.0
    if age < p.maturity_age:
        if p.maturity_age <= 0:
            return 1.0
        return p.juvenile_harvest_floor + (1.0 - p.juvenile_harvest_floor) * (
            float(age) / float(p.maturity_age)
        )
    if age < p.post_repro_age_eff:
        return 1.0
    v = 1.0 - p.elder_harvest_slope * float(age - p.post_repro_age_eff)
    return p.elder_harvest_floor if v < p.elder_harvest_floor else v


@nb.njit(fastmath=False, parallel=False, cache=True)
def road_mult_from_trail(t_val: float, p: KernelParams) -> float:
    """Proto-road step cost multiplier 1 - road_discount * T / (T + k_road) (§4.1)."""
    if not p.pheromones_enabled or t_val <= 0.0 or p.road_discount <= 0.0:
        return 1.0
    return 1.0 - p.road_discount * (t_val / (t_val + p.k_road))


@nb.njit(fastmath=False, parallel=False, cache=True)
def evaluate_agent_decision_v2(
    slot: int,
    tick: int,
    width: int,
    height: int,
    food: np.ndarray,
    passable: np.ndarray,
    agent_count: np.ndarray,
    max_density: np.ndarray,
    move_cost_mult: np.ndarray,
    trail: np.ndarray,
    cell_head: np.ndarray,
    agent_next: np.ndarray,
    ped_parent_a: np.ndarray,
    ped_parent_b: np.ndarray,
    ped_f: np.ndarray,
    ibd_nodes: np.ndarray,
    ibd_phi: np.ndarray,
    agent_id_arr: np.ndarray,
    alive_arr: np.ndarray,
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
    repro_cooldown_arr: np.ndarray,
    temperament_arr: np.ndarray,
    mate_slot_arr: np.ndarray,
    n_alive: int,
    cap: int,
    p: KernelParams,
    update_memory: bool,
    nb_feasible: np.ndarray,
    nb_cost: np.ndarray,
    feasible_dirs: np.ndarray,
    tied_dirs: np.ndarray,
    ext_harvest_mult: float = 1.0,
    ext_move_cost_mult: float = 1.0,
) -> tuple[int, int, float, float, float, float, float, int, bool, float, float, int, int, int, float, int, int]:
    """Compute Utility AI v2.0 decision (5 actions: FORAGE, MOVE, REPRODUCE, SHARE, REST).

    Returns (action, move_dir, u_forage, u_move, u_repro, u_share, u_rest, share_target_slot,
             pool_full_blocked, score_c0, best_target_score, target_x, target_y, move_reason, v_mem, mem_x, mem_y).
    """
    ax = int(x_arr[slot])
    ay = int(y_arr[slot])
    e = energy_arr[slot]
    age = int(age_arr[slot])
    aid_u64 = np.uint64(agent_id_arr[slot])
    u_tick = np.uint64(tick)

    g_v = genome_arr[slot, GENE_VISION]
    g_s = genome_arr[slot, GENE_STORAGE]
    g_m = genome_arr[slot, GENE_MOBILITY]
    g_r = genome_arr[slot, GENE_REPRO_STRATEGY]
    g_soc = genome_arr[slot, GENE_SOCIALITY]

    r_cont = vision_radius_cont(g_v, p.r_min, p.r_span)
    r_sq = r_cont * r_cont
    r_int = int(math.floor(r_cont))
    e_max = energy_max_from_gene(g_s, p.e_max_min, p.e_max_span)
    e_room = e_max - e
    if e_room < 0.0:
        e_room = 0.0
    move_base = move_base_from_gene(g_m, p.move_base_max, p.move_base_span)
    if ext_move_cost_mult != 1.0:
        move_base *= ext_move_cost_mult
    h_rate = harvest_rate_from_gene(g_m, p.harvest_max, p.harvest_span) * harvest_mult_from_age(age, p)
    if ext_harvest_mult != 1.0:
        h_rate *= ext_harvest_mult

    is_elder_comp = p.aging_three_phase and p.aging_compensator and age >= p.post_repro_age_eff
    eff_lambda_mem = 0.5 * p.lambda_mem if is_elder_comp else p.lambda_mem

    # Precompute 8 neighbor feasibility & G1 move costs (with proto-road discount) ONCE per agent
    n_feasible = 0
    for d in range(8):
        if is_step_allowed(ax, ay, d, width, height, passable, p.no_corner_cutting):
            nx = ax + int(DX_8[d])
            ny = ay + int(DY_8[d])
            step_mult = DIR8_STEP_MULT[d] if p.geometry_octile else 1.0
            c = move_base * move_cost_mult[ny, nx] * step_mult * road_mult_from_trail(trail[ny, nx], p)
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
        v_mem = mfood * math.exp(-eff_lambda_mem * dt)
        if v_mem < p.f_mem_min or (ax == mx and ay == my and f_c0 < p.f_mem_min):
            mx = -1
            my = -1
            mfood = 0.0
            mtick = -1
            v_mem = 0.0

    # --- 2. Scan Euclidean circle for memory update & best visible target (P1b: zero PRNG for first_step) ---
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
        0.0,
        p.h_plan,
        p.k_patch,
        h_rate,
        p.conv_eff,
        e_room,
        e_max,
        p.e_ref,
        count_c0_others,
        int(max_density[ay, ax]),
        p.w_crowd,
    )

    best_target_score = -1e300
    best_target_ties = 0
    best_target_x = -1
    best_target_y = -1
    best_target_kind = MOVE_REASON_NONE
    best_target_dest_cost = 0.0
    tie_seq = np.uint64(0)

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

            dest_cost = move_base * move_cost_mult[cy, cx] * road_mult_from_trail(trail[cy, cx], p)
            has_step, min_travel = _min_travel_to_target(
                dx, dy, nb_feasible, nb_cost, dest_cost, p.w_dist, p.geometry_octile
            )
            if not has_step:
                continue
            d_ticks = _cheb_delta(dx, dy)
            sc = unified_cell_score(
                fc,
                d_ticks,
                min_travel,
                p.h_plan,
                p.k_patch,
                h_rate,
                p.conv_eff,
                e_room,
                e_max,
                p.e_ref,
                int(agent_count[cy, cx]),
                int(max_density[cy, cx]),
                p.w_crowd,
            )
            if p.pheromones_enabled and fc > 0.0 and trail[cy, cx] > 0.0 and p.w_trail > 0.0:
                sc += p.w_trail * g_soc * (math.log(1.0 + trail[cy, cx]) / p.log_1_plus_tmax)
            if sc > best_target_score + 1e-12:
                best_target_score = sc
                best_target_ties = 1
                best_target_x = cx
                best_target_y = cy
                best_target_kind = MOVE_REASON_VISIBLE_TARGET
                best_target_dest_cost = dest_cost
            elif abs(sc - best_target_score) <= 1e-12:
                best_target_ties += 1
                u_tie = agent_uniform(
                    p.sim_seed_u64, u_tick, aid_u64, PURPOSE_TARGET_TIE_BASE + tie_seq
                )
                tie_seq += np.uint64(1)
                if u_tie < (1.0 / best_target_ties):
                    best_target_x = cx
                    best_target_y = cy
                    best_target_kind = MOVE_REASON_VISIBLE_TARGET
                    best_target_dest_cost = dest_cost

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
            dest_cost_m = move_base * move_cost_mult[my, mx] * road_mult_from_trail(trail[my, mx], p)
            has_step_m, min_travel_m = _min_travel_to_target(
                dmx, dmy, nb_feasible, nb_cost, dest_cost_m, p.w_dist, p.geometry_octile
            )
            if has_step_m:
                d_ticks_m = _cheb_delta(dmx, dmy)
                sc_m = unified_cell_score(
                    v_mem,
                    d_ticks_m,
                    min_travel_m,
                    p.h_plan,
                    p.k_patch,
                    h_rate,
                    p.conv_eff,
                    e_room,
                    e_max,
                    p.e_ref,
                    0,
                    int(max_density[my, mx]),
                    p.w_crowd,
                )
                if p.pheromones_enabled and v_mem > 0.0 and trail[my, mx] > 0.0 and p.w_trail > 0.0:
                    sc_m += p.w_trail * g_soc * (math.log(1.0 + trail[my, mx]) / p.log_1_plus_tmax)
                if sc_m > best_target_score + 1e-12:
                    best_target_score = sc_m
                    best_target_ties = 1
                    best_target_x = mx
                    best_target_y = my
                    best_target_kind = MOVE_REASON_MEMORY_TARGET
                    best_target_dest_cost = dest_cost_m
                elif abs(sc_m - best_target_score) <= 1e-12:
                    best_target_ties += 1
                    u_tie = agent_uniform(
                        p.sim_seed_u64, u_tick, aid_u64, PURPOSE_TARGET_TIE_BASE + tie_seq
                    )
                    tie_seq += np.uint64(1)
                    if u_tie < (1.0 / best_target_ties):
                        best_target_x = mx
                        best_target_y = my
                        best_target_kind = MOVE_REASON_MEMORY_TARGET
                        best_target_dest_cost = dest_cost_m

    # --- 4. Compute action utilities ---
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
        if best_target_x >= 0 and best_target_score > score_c0 + p.margin:
            # P1b: resolve first-step direction tie-break ONCE for the winning target
            chosen_move_dir = _pick_first_step_p1b(
                best_target_x - ax,
                best_target_y - ay,
                nb_feasible,
                nb_cost,
                best_target_dest_cost,
                p.w_dist,
                p.geometry_octile,
                p.sim_seed_u64,
                u_tick,
                aid_u64,
                tied_dirs,
            )
            if chosen_move_dir >= 0:
                u_move = p.w_m * best_target_score
                move_reason = best_target_kind
                target_x = best_target_x
                target_y = best_target_y
        elif f_c0 < p.f_mem_min:
            cur_h = int(heading_arr[slot])
            cand_dir = -1
            used_heading = False
            if p.geometry_octile or p.pheromones_enabled:
                # Unified weighted EXPLORE over feasible neighbors (eliminates zero-trail confound
                # between pheromones.enabled=True and False while keeping chebyshev_legacy TOST exact)
                w_arr = np.empty(8, dtype=np.float64)
                sum_wh = 0.0
                if cur_h >= 0:
                    h_left = (cur_h + 7) & 7
                    h_right = (cur_h + 1) & 7
                    for i_f in range(n_feasible):
                        df = int(feasible_dirs[i_f])
                        if df == cur_h:
                            wh = p.p_straight
                        elif df == h_left or df == h_right:
                            wh = 0.5 * (1.0 - p.p_straight)
                        else:
                            wh = 0.0
                        w_arr[i_f] = wh
                        sum_wh += wh
                if sum_wh > 0.0:
                    used_heading = True
                else:
                    for i_f in range(n_feasible):
                        w_arr[i_f] = 1.0

                tot_w = 0.0
                last_nz_dir = -1
                for i_f in range(n_feasible):
                    if w_arr[i_f] <= 0.0:
                        continue
                    df = int(feasible_dirs[i_f])
                    if p.pheromones_enabled and p.beta_trail > 0.0:
                        t_nb = trail[ay + int(DY_8[df]), ax + int(DX_8[df])]
                        if t_nb > 0.0:
                            w_arr[i_f] *= 1.0 + p.beta_trail * g_soc * (
                                math.log(1.0 + t_nb) / p.log_1_plus_tmax
                            )
                    tot_w += w_arr[i_f]
                    last_nz_dir = df

                if tot_w > 0.0:
                    u_draw = agent_uniform(p.sim_seed_u64, u_tick, aid_u64, PURPOSE_EXPLORE_HEADING) * tot_w
                    acc = 0.0
                    for i_f in range(n_feasible):
                        if w_arr[i_f] <= 0.0:
                            continue
                        acc += w_arr[i_f]
                        if u_draw <= acc:
                            cand_dir = int(feasible_dirs[i_f])
                            break
                    if cand_dir < 0:
                        cand_dir = last_nz_dir
                if cand_dir < 0:
                    pick = int(
                        agent_u64(p.sim_seed_u64, u_tick, aid_u64, PURPOSE_EXPLORE_FALLBACK)
                        % np.uint64(n_feasible)
                    )
                    cand_dir = int(feasible_dirs[pick])
            else:
                if cur_h >= 0:
                    roll = agent_uniform(p.sim_seed_u64, u_tick, aid_u64, PURPOSE_EXPLORE_HEADING)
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
                    pick = int(
                        agent_u64(p.sim_seed_u64, u_tick, aid_u64, PURPOSE_EXPLORE_FALLBACK)
                        % np.uint64(n_feasible)
                    )
                    cand_dir = int(feasible_dirs[pick])

            scost = nb_cost[cand_dir]
            u_move = p.w_m * (p.u_explore_max * (1.0 - e / e_max) - scost / p.e_ref)
            chosen_move_dir = cand_dir
            move_reason = MOVE_REASON_EXPLORE_HEADING if used_heading else MOVE_REASON_EXPLORE_RANDOM
            target_x = ax + int(DX_8[cand_dir])
            target_y = ay + int(DY_8[cand_dir])

    u_repro = neg_inf
    pool_full_blocked = False
    e_repro = repro_threshold_from_gene(
        g_r,
        e_max,
        float(temperament_arr[slot]),
        p.e_repro_min,
        p.e_repro_span,
        p.repro_e_max_cap_frac,
    )
    if (
        age >= p.maturity_age
        and age < p.post_repro_age_eff
        and int(repro_cooldown_arr[slot]) == 0
        and e >= e_repro
    ):
        repro_ok = True
        if p.repro_sexual:
            m_slot = int(mate_slot_arr[slot])
            if m_slot < 0 or not alive_arr[m_slot]:
                repro_ok = False
            else:
                m_e_max = energy_max_from_gene(
                    genome_arr[m_slot, GENE_STORAGE], p.e_max_min, p.e_max_span
                )
                m_e_repro = repro_threshold_from_gene(
                    genome_arr[m_slot, GENE_REPRO_STRATEGY],
                    m_e_max,
                    float(temperament_arr[m_slot]),
                    p.e_repro_min,
                    p.e_repro_span,
                    p.repro_e_max_cap_frac,
                )
                if energy_arr[m_slot] < m_e_repro:
                    repro_ok = False
                else:
                    mdx = int(x_arr[m_slot]) - ax
                    mdy = int(y_arr[m_slot]) - ay
                    if _cheb_delta(mdx, mdy) > 1:
                        repro_ok = False
                    elif p.no_corner_cutting and mdx != 0 and mdy != 0:
                        if not (passable[ay, int(x_arr[m_slot])] or passable[int(y_arr[m_slot]), ax]):
                            repro_ok = False
        elif e <= p.e_overhead:
            repro_ok = False

        if repro_ok:
            if n_alive >= cap:
                pool_full_blocked = True
            else:
                has_space = agent_count[ay, ax] < max_density[ay, ax]
                if not has_space:
                    for d in range(8):
                        if is_step_allowed(ax, ay, d, width, height, passable, p.no_corner_cutting):
                            nx = ax + int(DX_8[d])
                            ny = ay + int(DY_8[d])
                            if agent_count[ny, nx] < max_density[ny, nx]:
                                has_space = True
                                break
                if has_space:
                    u_repro = p.w_r * (e - e_repro) / p.e_ref

    # --- 5. ACTION_SHARE (kin altruism via Hamilton's rule r*B > C, §4.3) ---
    u_share = neg_inf
    share_target_slot = -1
    if p.kin_altruism_enabled and g_soc > 0.0 and p.w_share > 0.0:
        theta_donor = p.theta_donor_elder if is_elder_comp else p.theta_donor
        if e > theta_donor * e_max:
            c_self = p.elder_cost_discount if is_elder_comp else 1.0
            surplus_base = p.share_frac * (e - theta_donor * e_max)
            self_term = c_self * (1.0 - e / e_max)
            aid_a = int(agent_id_arr[slot])

            best_u_sh = 0.0
            n_sh_ties = 0
            sh_ties = np.empty(256, dtype=np.int32)

            for step_idx in range(-1, 8):
                if step_idx == -1:
                    nx = ax
                    ny = ay
                else:
                    if not is_step_allowed(ax, ay, step_idx, width, height, passable, p.no_corner_cutting):
                        continue
                    nx = ax + int(DX_8[step_idx])
                    ny = ay + int(DY_8[step_idx])

                b_slot = int(cell_head[ny * width + nx])
                while b_slot >= 0:
                    if b_slot != slot and alive_arr[b_slot]:
                        # Verify recipient's current live coordinates are still within G1 1-ring
                        bx_c = int(x_arr[b_slot])
                        by_c = int(y_arr[b_slot])
                        sdx = bx_c - ax
                        sdy = by_c - ay
                        adj_ok = _cheb_delta(sdx, sdy) <= 1
                        if adj_ok and p.no_corner_cutting and sdx != 0 and sdy != 0:
                            if not (passable[ay, bx_c] or passable[by_c, ax]):
                                adj_ok = False
                        if adj_ok:
                            e_b = energy_arr[b_slot]
                            e_max_b = energy_max_from_gene(
                                genome_arr[b_slot, GENE_STORAGE], p.e_max_min, p.e_max_span
                            )
                            if e_b < p.theta_need * e_max_b:
                                _, r_ab = compute_coancestry_njit(
                                    aid_a,
                                    int(agent_id_arr[b_slot]),
                                    ped_parent_a,
                                    ped_parent_b,
                                    ped_f,
                                    p.kin_ibd_depth,
                                    ibd_nodes,
                                    ibd_phi,
                                )
                                if r_ab >= p.kin_r_min:
                                    max_recv = (e_max_b - e_b) / p.eta_share
                                    de = surplus_base if surplus_base < max_recv else max_recv
                                    if de > 0.0:
                                        b_urg = 1.0 / (0.20 + e_b / e_max_b)
                                        net_val = r_ab * p.eta_share * b_urg - self_term
                                        u_cand = p.w_share * g_soc * (de * net_val) / p.e_ref
                                        if u_cand > 0.0:
                                            if n_sh_ties == 0 or u_cand > best_u_sh + 1e-12:
                                                best_u_sh = u_cand
                                                sh_ties[0] = np.int32(b_slot)
                                                n_sh_ties = 1
                                            elif abs(u_cand - best_u_sh) <= 1e-12 and n_sh_ties < 256:
                                                sh_ties[n_sh_ties] = np.int32(b_slot)
                                                n_sh_ties += 1
                    b_slot = int(agent_next[b_slot])

            if n_sh_ties > 0:
                u_share = best_u_sh
                if n_sh_ties == 1:
                    share_target_slot = int(sh_ties[0])
                else:
                    pick = int(
                        agent_u64(p.sim_seed_u64, u_tick, aid_u64, PURPOSE_SHARE_TIE)
                        % np.uint64(n_sh_ties)
                    )
                    share_target_slot = int(sh_ties[pick])

    u_rest = p.w_rest * (e / e_max)

    # Strict tie-breaking priority: FORAGE > REPRODUCE > SHARE > MOVE > REST (§2.3)
    best_action = ACTION_FORAGE
    best_u = u_forage
    if u_repro > best_u:
        best_u = u_repro
        best_action = ACTION_REPRODUCE
    if u_share > best_u:
        best_u = u_share
        best_action = ACTION_SHARE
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
        u_share,
        u_rest,
        share_target_slot,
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
    """On-demand read-only Utility AI breakdown on current (post-tick) WorldState without mutating state."""
    if not state.alive[slot]:
        raise ValueError(f"Slot {slot} is not alive.")
    p = build_kernel_params(state.config)
    nb_feasible = np.empty(8, dtype=np.bool_)
    nb_cost = np.empty(8, dtype=np.float64)
    feasible_dirs = np.empty(8, dtype=np.int8)
    tied_dirs = np.empty(8, dtype=np.int8)
    # Build fresh temporary spatial index & IBD scratch buffers without mutating WorldState
    local_cell_head = np.full(state.height * state.width, -1, dtype=np.int32)
    local_agent_next = np.full(state.cap, -1, dtype=np.int32)
    alive_slots = np.flatnonzero(state.alive).astype(np.int32)
    if alive_slots.size > 1:
        alive_slots = alive_slots[np.argsort(state.agent_id[alive_slots], kind="mergesort")]
    for s_i in alive_slots:
        si = int(s_i)
        cidx = int(state.y[si]) * state.width + int(state.x[si])
        local_agent_next[si] = local_cell_head[cidx]
        local_cell_head[cidx] = np.int32(si)
    local_ibd_nodes = np.empty_like(state.ibd_nodes)
    local_ibd_phi = np.empty_like(state.ibd_phi)
    ext_h_mult = 1.0
    ext_m_mult = 1.0
    if state._ext_runtime is not None and state._ext_runtime.active:
        ext_h_mult = float(state._ext_runtime.ports.ext_harvest_mult[slot])
        ext_m_mult = float(state._ext_runtime.ports.ext_move_cost_mult[slot])
    (
        action,
        move_dir,
        u_f,
        u_m,
        u_r,
        u_sh,
        u_rest,
        sh_slot,
        pool_blocked,
        _score_c0,
        _best_target_score,
        _target_x,
        _target_y,
        _move_reason,
        _v_mem,
        _mx,
        _my,
    ) = evaluate_agent_decision_v2(
        slot,
        state.tick,
        state.width,
        state.height,
        state.food,
        state.passable,
        state.agent_count,
        state.max_density,
        state.move_cost_mult,
        state.trail,
        local_cell_head,
        local_agent_next,
        state.ped_parent_a,
        state.ped_parent_b,
        state.ped_f,
        local_ibd_nodes,
        local_ibd_phi,
        state.agent_id,
        state.alive,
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
        state.repro_cooldown,
        state.temperament,
        state.mate_slot,
        state.n_alive,
        state.cap,
        p,
        False,
        nb_feasible,
        nb_cost,
        feasible_dirs,
        tied_dirs,
        ext_h_mult,
        ext_m_mult,
    )
    names = {
        ACTION_FORAGE: "FORAGE",
        ACTION_MOVE: "MOVE",
        ACTION_REPRODUCE: "REPRODUCE",
        ACTION_SHARE: "SHARE",
        ACTION_REST: "REST",
    }
    return {
        "agent_id": int(state.agent_id[slot]),
        "action": names[int(action)],
        "move_dir": int(move_dir),
        "u_forage": float(u_f),
        "u_move": float(u_m),
        "u_reproduce": float(u_r),
        "u_share": float(u_sh),
        "u_rest": float(u_rest),
        "share_target_id": int(state.agent_id[sh_slot]) if sh_slot >= 0 else -1,
        "pool_full_blocked": bool(pool_blocked),
    }
