"""Variant A1+ (P1a+): Bitwise-compatible optimized SoA + Numba prototype preserving exact v0.1a.2 RNG order.

Includes all P1a engineering improvements (`KernelParams`, O(N) `alive_by_id`, O(1) `lineage_counts`,
single-pass `@njit` stats, cached `m_ones`, dynamic pool) PLUS P1a+ (precomputing 8 neighbor feasibility
and step costs once per agent while preserving the exact `first_step_toward` RNG draw order from v0.1a.2).
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from genesis.core.environment import step_environment_kernel
from genesis.core.genetics import (
    GENE_MOBILITY,
    GENE_STORAGE,
    GENE_VISION,
    NUM_GENES,
    energy_max_from_gene,
    harvest_rate_from_gene,
    move_base_from_gene,
    mutate_genome_into,
    vision_radius_cont,
)
from genesis.core.rng import RNG_AGENTS, RNG_ORDER, rng_randint, rng_shuffle_int32, rng_uniform
from genesis.core.state import (
    ACTION_FORAGE,
    ACTION_MOVE,
    ACTION_NONE,
    ACTION_REPRODUCE,
    ACTION_REST,
    DX_8,
    DY_8,
    heap_pop_min,
)
from research.prototypes.a1_genesis_opt_numba import (
    GenesisOptNumbaPrototype,
    KernelParams,
    _cell_score,
    _cheb,
    compute_stats_kernel,
    step_aging_opt_kernel,
    sum_2d_kernel,
)
from research.prototypes.common import TickReport


@nb.njit(fastmath=False, parallel=False)
def _first_step_precomputed_legacy_rng(
    dx: int,
    dy: int,
    cur_dist: int,
    nb_feasible: np.ndarray,
    nb_cost: np.ndarray,
    rng_states: np.ndarray,
) -> tuple[int, float]:
    """Select optimal feasible neighbor using precomputed 8-dir tables with EXACT v0.1a.2 RNG draw order."""
    best_dir = -1
    best_dist = cur_dist
    best_cost = 1e300
    tie_count = 0

    for d in range(8):
        if not nb_feasible[d]:
            continue
        nd = _cheb(dx - int(DX_8[d]), dy - int(DY_8[d]))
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
            if rng_uniform(rng_states, RNG_AGENTS) < (1.0 / tie_count):
                best_dir = d
                best_cost = cost

    if best_dir < 0:
        return -1, 0.0
    return best_dir, best_cost


@nb.njit(fastmath=False, parallel=False)
def step_agents_p1a_plus_kernel(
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

        # Precompute 8 neighbor feasibility & costs ONCE per agent (P1a+)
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

        # 1. Local memory decay / reset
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

        # 2. Current cell score & Euclidean circle scan (preserving exact v0.1a.2 RNG sequence)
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
        best_target_dir = -1
        best_target_ties = 0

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

                if cx == ax and cy == ay:
                    continue
                if agent_count[cy, cx] >= max_density[cy, cx]:
                    continue
                if n_feasible == 0:
                    continue

                dist = _cheb(dx, dy)
                step_dir, step_cost = _first_step_precomputed_legacy_rng(
                    dx, dy, dist, nb_feasible, nb_cost, rng_states
                )
                if step_dir < 0:
                    continue
                dcost = move_base * move_cost_mult[cy, cx]
                sc = _cell_score(
                    fc, dist, p.h_plan, p.k_patch, h_rate, p.conv_eff, e_room, e_max, p.e_ref,
                    step_cost, dcost, p.w_dist, int(agent_count[cy, cx]), int(max_density[cy, cx]), p.w_crowd,
                )
                if sc > best_target_score + 1e-12:
                    best_target_score = sc
                    best_target_dir = step_dir
                    best_target_ties = 1
                elif abs(sc - best_target_score) <= 1e-12:
                    best_target_ties += 1
                    if rng_uniform(rng_states, RNG_AGENTS) < (1.0 / best_target_ties):
                        best_target_dir = step_dir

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
                step_dir_m, step_cost_m = _first_step_precomputed_legacy_rng(
                    dmx, dmy, dist_m, nb_feasible, nb_cost, rng_states
                )
                if step_dir_m >= 0:
                    dcost_m = move_base * move_cost_mult[my, mx]
                    sc_m = _cell_score(
                        v_mem, dist_m, p.h_plan, p.k_patch, h_rate, p.conv_eff, e_room, e_max, p.e_ref,
                        step_cost_m, dcost_m, p.w_dist, 0, int(max_density[my, mx]), p.w_crowd,
                    )
                    if sc_m > best_target_score + 1e-12:
                        best_target_score = sc_m
                        best_target_dir = step_dir_m
                        best_target_ties = 1
                    elif abs(sc_m - best_target_score) <= 1e-12:
                        best_target_ties += 1
                        if rng_uniform(rng_states, RNG_AGENTS) < (1.0 / best_target_ties):
                            best_target_dir = step_dir_m

        # 4. Compute 4 action utilities
        neg_inf = -1e300
        u_forage = p.w_f * score_c0 if (f_c0 > 0.0 and e_room > 0.0) else neg_inf

        u_move = neg_inf
        chosen_move_dir = -1
        if n_feasible > 0:
            if best_target_dir >= 0 and best_target_score > score_c0 + p.margin:
                u_move = p.w_m * best_target_score
                chosen_move_dir = best_target_dir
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


class GenesisP1aPlusPrototype(GenesisOptNumbaPrototype):
    """Variant A1+ (P1a+): Bitwise-compatible with Genesis v0.1a.2 (identical RNG draw order)."""

    name = "Genesis Evolved Core P1a+ (Bitwise-Compatible SoA + Numba)"
    variant_code = "A1+"

    def step(self) -> TickReport:
        assert self.state is not None and self.spec is not None
        st = self.state
        cfg = st.config
        st.tick += 1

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
        ) = step_agents_p1a_plus_kernel(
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
