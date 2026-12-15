"""Main @njit simulation engine (P1a + P1a+): KernelParams, O(N) alive_by_id, O(1) lineage_counts, single-pass stats."""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from genesis.core.chronicle import Chronicle
from genesis.core.decision import (
    _cheb_delta,
    evaluate_agent_decision_v2,
    harvest_mult_from_age,
    is_step_allowed,
)
from genesis.core.decision_log import (
    _EMPTY_DECISION_BUFFERS,
    _EMPTY_TRACKED_IDS,
    MOVE_REASON_MEMORY_TARGET,
    MOVE_REASON_NONE,
    MOVE_REASON_VISIBLE_TARGET,
    OUTCOME_DIED_AGE,
    OUTCOME_DIED_EXT,
    OUTCOME_DIED_LOAD,
    OUTCOME_DIED_STARVATION,
    OUTCOME_FORAGE,
    OUTCOME_MOVE,
    OUTCOME_REPRO_FALLBACK_REST,
    OUTCOME_REPRODUCE,
    OUTCOME_REPRODUCE_PARTNER,
    OUTCOME_REST,
    OUTCOME_SHARE,
    TRACK_MODE_OFF,
    DecisionTracker,
    TickDecisionBuffers,
    is_id_tracked,
    record_agent_decision,
    record_terminal_death,
)
from genesis.core.environment import (
    step_environment_kernel,
    step_environment_kernel_ext,
    step_trail_kernel,
)
from genesis.core.genetics import (
    GENE_MOBILITY,
    GENE_REPRO_STRATEGY,
    GENE_SOCIALITY,
    GENE_STORAGE,
    GENE_VISION,
    NUM_GENES,
    crossover_and_mutate_genome_into,
    energy_max_from_gene,
    harvest_rate_from_gene,
    metabolism_from_genes,
    mutate_genome_asexual_into,
    repro_cooldown_from_gene,
    repro_phi_from_gene,
    repro_threshold_from_gene,
    sample_temperament,
)
from genesis.core.matching import build_cell_linked_list, sexual_matching_phase_kernel
from genesis.core.pedigree import compute_coancestry_njit
from genesis.core.recessive_load import (
    count_hom_het,
    effective_genetic_load,
    mutate_chromosomes_asexual,
    recombine_and_mutate_sexual,
)
from genesis.core.rng import (
    PURPOSE_BIRTH_CELL,
    PURPOSE_EXT_MORT,
    PURPOSE_GOMPERTZ,
    PURPOSE_HEADING,
    PURPOSE_LOAD_MORT,
    PURPOSE_SEX,
    RNG_ORDER,
    agent_u64,
    agent_uniform,
    rng_shuffle_int32,
)
from genesis.extensions.base import (
    CAUSE_AGE,
    CAUSE_EXT,
    CAUSE_LOAD,
    CAUSE_STARV,
    EMPTY_ACTION_PORTS,
    EMPTY_LIFECYCLE_BUFS,
    EMPTY_MATE_ELIGIBLE,
    EMPTY_MET_PORTS,
    ActionPorts,
    ExtensionRuntime,
    MetabolismPorts,
    TickLifecycleBuffers,
)
from genesis.core.state import (
    ACTION_FORAGE,
    ACTION_MOVE,
    ACTION_NONE,
    ACTION_REPRODUCE,
    ACTION_REST,
    ACTION_SHARE,
    DX_8,
    DY_8,
    KernelParams,
    TickStats,
    WorldState,
    build_kernel_params,
    grow_pedigree_if_needed,
    grow_pool_if_needed,
    heap_pop_min,
    heap_push,
    rebuild_bookkeeping,
)
from genesis.events import EventEngine


@nb.njit(fastmath=False, parallel=False, cache=True)
def _step_aging_and_metabolism_kernel(
    tick: int,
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
    genome: np.ndarray,
    inbreeding_f: np.ndarray,
    chrom_a: np.ndarray,
    chrom_b: np.ndarray,
    lineage_id: np.ndarray,
    lineage_counts: np.ndarray,
    active_lineages: int,
    food: np.ndarray,
    agent_count: np.ndarray,
    free_slots: np.ndarray,
    n_free: int,
    alive_by_id: np.ndarray,
    n_alive: int,
    p: KernelParams,
    track_mode: int,
    tracked_ids: np.ndarray,
    min_tid: int,
    max_tid: int,
    dec_bufs: TickDecisionBuffers,
    ports_active: bool,
    met_ports: MetabolismPorts,
    lc_bufs: TickLifecycleBuffers,
) -> tuple[int, int, int, int, int, int, int, int, float, float, float, int, int]:
    """Increment age, burn metabolism (with load/IBD/ext penalty), apply starvation, ext, juvenile load, and Gompertz mortality.

    Returns (n_free, n_alive, active_lineages, deaths_starv, deaths_age, deaths_load, deaths_ext, death_age_sum,
             metabolism_burn, ext_energy_drain_total, death_loss, n_logged, died_count).
    """
    deaths_starv = 0
    deaths_age = 0
    deaths_load = 0
    deaths_ext = 0
    death_age_sum = 0
    metabolism_burn = 0.0
    ext_energy_drain_total = 0.0
    death_loss = 0.0
    lin_cap = lineage_counts.shape[0]
    write_idx = 0
    n_logged = 0
    died_count = 0
    u_tick = np.uint64(tick)

    for idx in range(n_alive):
        slot = int(alive_by_id[idx])
        if not alive[slot]:
            continue

        a = int(age[slot]) + 1
        age[slot] = np.int32(a)

        if p.metabolism_enabled:
            e = energy[slot]
            cost = metabolism_from_genes(
                genome[slot, GENE_VISION],
                genome[slot, GENE_STORAGE],
                genome[slot, GENE_SOCIALITY],
                e,
                p.m0,
                p.c_v,
                p.c_s_load,
                p.c_s_cap,
                p.c_soc_eff,
                p.r_min,
                p.r_span,
                p.e_max_min,
                p.e_max_span,
            )
            load_val = 0.0
            if p.inbreeding_mode == 1:
                load_val = effective_genetic_load(chrom_a[slot], chrom_b[slot], p.h_dom)
                cost *= 1.0 + p.s_met * load_val
            elif p.inbreeding_mode == 2:
                cost *= 1.0 + p.ibd_kappa_f * float(inbreeding_f[slot])

            if p.aging_three_phase and a >= p.post_repro_age_eff and p.elder_met_slope > 0.0:
                cost *= 1.0 + p.elder_met_slope * float(a - p.post_repro_age_eff)

            if last_action[slot] == ACTION_REST:
                cost *= p.rest_discount

            if ports_active:
                cost *= met_ports.ext_met_mult[slot]

            if e <= cost:
                if track_mode != 0:
                    aid = int(agent_id[slot])
                    if track_mode == 2 or is_id_tracked(aid, tracked_ids, min_tid, max_tid):
                        ax_d = int(x[slot])
                        ay_d = int(y[slot])
                        n_logged = record_terminal_death(
                            dec_bufs,
                            n_logged,
                            tick,
                            aid,
                            ax_d,
                            ay_d,
                            e,
                            food[ay_d, ax_d],
                            a,
                            int(agent_count[ay_d, ax_d]) - 1,
                            int(heading[slot]),
                            int(mem_x[slot]),
                            int(mem_y[slot]),
                            OUTCOME_DIED_STARVATION,
                        )
                metabolism_burn += e
                energy[slot] = 0.0
                alive[slot] = False
                agent_count[y[slot], x[slot]] -= 1
                n_free = heap_push(free_slots, n_free, slot)
                lid = int(lineage_id[slot])
                if 0 <= lid < lin_cap:
                    lineage_counts[lid] -= 1
                    if lineage_counts[lid] == 0:
                        active_lineages -= 1
                if ports_active:
                    lc_bufs.died_slot[died_count] = np.int32(slot)
                    lc_bufs.died_agent_id[died_count] = agent_id[slot]
                    lc_bufs.died_cause[died_count] = CAUSE_STARV
                    lc_bufs.died_x[died_count] = x[slot]
                    lc_bufs.died_y[died_count] = y[slot]
                    died_count += 1
                deaths_starv += 1
                death_age_sum += a
                continue
            else:
                e_rem = e - cost
                metabolism_burn += cost
                if ports_active:
                    drain = met_ports.ext_energy_drain[slot]
                    if drain > 0.0:
                        if e_rem <= drain:
                            if track_mode != 0:
                                aid = int(agent_id[slot])
                                if track_mode == 2 or is_id_tracked(aid, tracked_ids, min_tid, max_tid):
                                    ax_d = int(x[slot])
                                    ay_d = int(y[slot])
                                    n_logged = record_terminal_death(
                                        dec_bufs,
                                        n_logged,
                                        tick,
                                        aid,
                                        ax_d,
                                        ay_d,
                                        e_rem,
                                        food[ay_d, ax_d],
                                        a,
                                        int(agent_count[ay_d, ax_d]) - 1,
                                        int(heading[slot]),
                                        int(mem_x[slot]),
                                        int(mem_y[slot]),
                                        OUTCOME_DIED_EXT,
                                    )
                            ext_energy_drain_total += e_rem
                            energy[slot] = 0.0
                            alive[slot] = False
                            agent_count[y[slot], x[slot]] -= 1
                            n_free = heap_push(free_slots, n_free, slot)
                            lid = int(lineage_id[slot])
                            if 0 <= lid < lin_cap:
                                lineage_counts[lid] -= 1
                                if lineage_counts[lid] == 0:
                                    active_lineages -= 1
                            lc_bufs.died_slot[died_count] = np.int32(slot)
                            lc_bufs.died_agent_id[died_count] = agent_id[slot]
                            lc_bufs.died_cause[died_count] = CAUSE_EXT
                            lc_bufs.died_x[died_count] = x[slot]
                            lc_bufs.died_y[died_count] = y[slot]
                            died_count += 1
                            deaths_ext += 1
                            death_age_sum += a
                            continue
                        else:
                            e_rem = e_rem - drain
                            ext_energy_drain_total += drain
                energy[slot] = e_rem

            # Step 3 (ADR-0003 §3.4): Extension direct mortality hazard (priority before LOAD & GOMPERTZ)
            if ports_active:
                h_ext = met_ports.ext_mort_hazard[slot]
                if h_ext > 0.0:
                    if (
                        h_ext >= 1.0
                        or agent_uniform(
                            p.sim_seed_u64, u_tick, np.uint64(agent_id[slot]), PURPOSE_EXT_MORT
                        )
                        < h_ext
                    ):
                        if track_mode != 0:
                            aid = int(agent_id[slot])
                            if track_mode == 2 or is_id_tracked(aid, tracked_ids, min_tid, max_tid):
                                ax_d = int(x[slot])
                                ay_d = int(y[slot])
                                n_logged = record_terminal_death(
                                    dec_bufs,
                                    n_logged,
                                    tick,
                                    aid,
                                    ax_d,
                                    ay_d,
                                    energy[slot],
                                    food[ay_d, ax_d],
                                    a,
                                    int(agent_count[ay_d, ax_d]) - 1,
                                    int(heading[slot]),
                                    int(mem_x[slot]),
                                    int(mem_y[slot]),
                                    OUTCOME_DIED_EXT,
                                )
                        death_loss += energy[slot]
                        energy[slot] = 0.0
                        alive[slot] = False
                        agent_count[y[slot], x[slot]] -= 1
                        n_free = heap_push(free_slots, n_free, slot)
                        lid = int(lineage_id[slot])
                        if 0 <= lid < lin_cap:
                            lineage_counts[lid] -= 1
                            if lineage_counts[lid] == 0:
                                active_lineages -= 1
                        lc_bufs.died_slot[died_count] = np.int32(slot)
                        lc_bufs.died_agent_id[died_count] = agent_id[slot]
                        lc_bufs.died_cause[died_count] = CAUSE_EXT
                        lc_bufs.died_x[died_count] = x[slot]
                        lc_bufs.died_y[died_count] = y[slot]
                        died_count += 1
                        deaths_ext += 1
                        death_age_sum += a
                        continue

            # Juvenile recessive-load / IBD mortality (§3.3)
            if p.inbreeding_mode != 0 and a < p.maturity_age:
                p_load = 0.0
                if p.inbreeding_mode == 1 and load_val > 0.0:
                    p_load = 1.0 - math.exp(-p.s_mort * load_val)
                elif p.inbreeding_mode == 2 and inbreeding_f[slot] > 0.0 and p.maturity_age > 0:
                    p_load = 1.0 - math.exp(
                        -p.ibd_b_lethal * float(inbreeding_f[slot]) / float(p.maturity_age)
                    )
                if (
                    p_load > 0.0
                    and agent_uniform(
                        p.sim_seed_u64, u_tick, np.uint64(agent_id[slot]), PURPOSE_LOAD_MORT
                    )
                    < p_load
                ):
                    if track_mode != 0:
                        aid = int(agent_id[slot])
                        if track_mode == 2 or is_id_tracked(aid, tracked_ids, min_tid, max_tid):
                            ax_d = int(x[slot])
                            ay_d = int(y[slot])
                            n_logged = record_terminal_death(
                                dec_bufs,
                                n_logged,
                                tick,
                                aid,
                                ax_d,
                                ay_d,
                                energy[slot],
                                food[ay_d, ax_d],
                                a,
                                int(agent_count[ay_d, ax_d]) - 1,
                                int(heading[slot]),
                                int(mem_x[slot]),
                                int(mem_y[slot]),
                                OUTCOME_DIED_LOAD,
                            )
                    death_loss += energy[slot]
                    energy[slot] = 0.0
                    alive[slot] = False
                    agent_count[y[slot], x[slot]] -= 1
                    n_free = heap_push(free_slots, n_free, slot)
                    lid = int(lineage_id[slot])
                    if 0 <= lid < lin_cap:
                        lineage_counts[lid] -= 1
                        if lineage_counts[lid] == 0:
                            active_lineages -= 1
                    if ports_active:
                        lc_bufs.died_slot[died_count] = np.int32(slot)
                        lc_bufs.died_agent_id[died_count] = agent_id[slot]
                        lc_bufs.died_cause[died_count] = CAUSE_LOAD
                        lc_bufs.died_x[died_count] = x[slot]
                        lc_bufs.died_y[died_count] = y[slot]
                        died_count += 1
                    deaths_load += 1
                    death_age_sum += a
                    continue

            dies_age = False
            if a >= p.hard_max_age:
                dies_age = True
            elif a >= p.senescence_age:
                p_death = p.gompertz_b * math.exp(p.gompertz_gamma * (a - p.senescence_age))
                if (
                    p_death >= 1.0
                    or agent_uniform(p.sim_seed_u64, u_tick, np.uint64(agent_id[slot]), PURPOSE_GOMPERTZ)
                    < p_death
                ):
                    dies_age = True

            if dies_age:
                if track_mode != 0:
                    aid = int(agent_id[slot])
                    if track_mode == 2 or is_id_tracked(aid, tracked_ids, min_tid, max_tid):
                        ax_d = int(x[slot])
                        ay_d = int(y[slot])
                        n_logged = record_terminal_death(
                            dec_bufs,
                            n_logged,
                            tick,
                            aid,
                            ax_d,
                            ay_d,
                            energy[slot],
                            food[ay_d, ax_d],
                            a,
                            int(agent_count[ay_d, ax_d]) - 1,
                            int(heading[slot]),
                            int(mem_x[slot]),
                            int(mem_y[slot]),
                            OUTCOME_DIED_AGE,
                        )
                death_loss += energy[slot]
                energy[slot] = 0.0
                alive[slot] = False
                agent_count[y[slot], x[slot]] -= 1
                n_free = heap_push(free_slots, n_free, slot)
                lid = int(lineage_id[slot])
                if 0 <= lid < lin_cap:
                    lineage_counts[lid] -= 1
                    if lineage_counts[lid] == 0:
                        active_lineages -= 1
                if ports_active:
                    lc_bufs.died_slot[died_count] = np.int32(slot)
                    lc_bufs.died_agent_id[died_count] = agent_id[slot]
                    lc_bufs.died_cause[died_count] = CAUSE_AGE
                    lc_bufs.died_x[died_count] = x[slot]
                    lc_bufs.died_y[died_count] = y[slot]
                    died_count += 1
                deaths_age += 1
                death_age_sum += a
                continue

        alive_by_id[write_idx] = np.int32(slot)
        write_idx += 1

    return (
        n_free,
        write_idx,
        active_lineages,
        deaths_starv,
        deaths_age,
        deaths_load,
        deaths_ext,
        death_age_sum,
        metabolism_burn,
        ext_energy_drain_total,
        death_loss,
        n_logged,
        died_count,
    )


@nb.njit(fastmath=False, parallel=False, cache=True)
def _step_agents_kernel(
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
    trail: np.ndarray,
    cell_head: np.ndarray,
    agent_next: np.ndarray,
    # Agent SoA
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
    sex: np.ndarray,
    repro_cooldown: np.ndarray,
    temperament: np.ndarray,
    lineage_id: np.ndarray,
    lineage_counts: np.ndarray,
    active_lineages: int,
    parent_a_id: np.ndarray,
    parent_b_id: np.ndarray,
    inbreeding_f: np.ndarray,
    chrom_a: np.ndarray,
    chrom_b: np.ndarray,
    generation: np.ndarray,
    birth_tick: np.ndarray,
    birth_x: np.ndarray,
    birth_y: np.ndarray,
    birth_biome: np.ndarray,
    ped_parent_a: np.ndarray,
    ped_parent_b: np.ndarray,
    ped_f: np.ndarray,
    mate_slot: np.ndarray,
    repro_paired_done: np.ndarray,
    ibd_nodes: np.ndarray,
    ibd_phi: np.ndarray,
    free_slots: np.ndarray,
    n_free: int,
    n_alive: int,
    next_agent_id: int,
    p: KernelParams,
    track_mode: int,
    tracked_ids: np.ndarray,
    min_tid: int,
    max_tid: int,
    dec_bufs: TickDecisionBuffers,
    n_logged: int,
    ports_active: bool,
    act_ports: ActionPorts,
    lc_bufs: TickLifecycleBuffers,
) -> tuple[int, int, int, int, int, int, int, int, int, int, int, float, float, float, float, float, float, float, bool, int, int]:
    """Execute Utility AI v2.0 decisions sequentially in `order` inside @njit (5 actions, G1, P1b, IBD, Trail, Share)."""
    cap = alive.shape[0]
    lin_cap = lineage_counts.shape[0]
    births = 0
    born_count = 0
    act_forage = 0
    act_move = 0
    act_reproduce = 0
    act_share = 0
    act_rest = 0
    share_events = 0
    harvested_food = 0.0
    harvested_energy = 0.0
    assimilation_loss = 0.0
    move_burn = 0.0
    repro_overhead_total = 0.0
    share_energy_total = 0.0
    share_loss_total = 0.0
    pool_full_hit = False
    u_tick = np.uint64(tick)

    nb_feasible = np.empty(8, dtype=np.bool_)
    nb_cost = np.empty(8, dtype=np.float64)
    feasible_dirs = np.empty(8, dtype=np.int8)
    tied_dirs = np.empty(8, dtype=np.int8)
    free_nb_x = np.empty(8, dtype=np.int16)
    free_nb_y = np.empty(8, dtype=np.int16)

    for idx in range(n_order):
        slot = int(order[idx])
        if not alive[slot]:
            continue

        # Symmetric pair completion: partner already executed our joint reproduction earlier in this tick (§3.1)
        if p.repro_sexual and repro_paired_done[slot]:
            last_action[slot] = ACTION_REPRODUCE
            act_reproduce += 1
            if track_mode != 0:
                aid_p = int(agent_id[slot])
                if track_mode == 2 or is_id_tracked(aid_p, tracked_ids, min_tid, max_tid):
                    ax_p = int(x[slot])
                    ay_p = int(y[slot])
                    nan_v = math.nan
                    n_logged = record_agent_decision(
                        dec_bufs,
                        n_logged,
                        tick,
                        aid_p,
                        idx,
                        ax_p,
                        ay_p,
                        energy[slot],
                        food[ay_p, ax_p],
                        nan_v,
                        nan_v,
                        nan_v,
                        nan_v,
                        nan_v,
                        nan_v,
                        nan_v,
                        nan_v,
                        -1,
                        int(age[slot]),
                        -1,
                        -1,
                        int(mem_x[slot]),
                        int(mem_y[slot]),
                        int(agent_count[ay_p, ax_p]) - 1,
                        ACTION_REPRODUCE,
                        OUTCOME_REPRODUCE_PARTNER,
                        -1,
                        MOVE_REASON_NONE,
                        int(heading[slot]),
                        False,
                    )
            continue

        ext_h_mult = act_ports.ext_harvest_mult[slot] if ports_active else 1.0
        ext_m_mult = act_ports.ext_move_cost_mult[slot] if ports_active else 1.0
        (
            raw_action,
            move_dir,
            u_forage,
            u_move,
            u_repro,
            u_share,
            u_rest,
            share_target_slot,
            pool_blocked,
            score_c0,
            best_target_score,
            target_x,
            target_y,
            move_reason,
            v_mem_used,
            mem_x_used,
            mem_y_used,
        ) = evaluate_agent_decision_v2(
            slot,
            tick,
            width,
            height,
            food,
            passable,
            agent_count,
            max_density,
            move_cost_mult,
            trail,
            cell_head,
            agent_next,
            ped_parent_a,
            ped_parent_b,
            ped_f,
            ibd_nodes,
            ibd_phi,
            agent_id,
            alive,
            x,
            y,
            energy,
            age,
            heading,
            mem_x,
            mem_y,
            mem_food,
            mem_tick,
            genome,
            repro_cooldown,
            temperament,
            mate_slot,
            n_alive,
            cap,
            p,
            True,
            nb_feasible,
            nb_cost,
            feasible_dirs,
            tied_dirs,
            ext_h_mult,
            ext_m_mult,
        )
        if pool_blocked:
            pool_full_hit = True

        ax = int(x[slot])
        ay = int(y[slot])

        is_tracked = False
        pre_aid = 0
        pre_energy = 0.0
        pre_food_c0 = 0.0
        pre_others_c0 = 0
        pre_heading = -1
        pre_age = 0
        if track_mode != 0:
            pre_aid = int(agent_id[slot])
            if track_mode == 2 or is_id_tracked(pre_aid, tracked_ids, min_tid, max_tid):
                is_tracked = True
                pre_energy = energy[slot]
                pre_food_c0 = food[ay, ax]
                pre_others_c0 = int(agent_count[ay, ax]) - 1
                pre_heading = int(heading[slot])
                pre_age = int(age[slot])

        action = raw_action
        repro_disabled_fallback = False
        if not p.metabolism_enabled and action == ACTION_REPRODUCE:
            action = ACTION_REST
            repro_disabled_fallback = True

        # If a paired agent chooses NOT to reproduce, immediately release the pairing (§3.1)
        if p.repro_sexual and action != ACTION_REPRODUCE:
            m_prev = int(mate_slot[slot])
            if m_prev >= 0:
                mate_slot[slot] = np.int32(-1)
                if int(mate_slot[m_prev]) == slot:
                    mate_slot[m_prev] = np.int32(-1)

        outcome_code = OUTCOME_REST

        if action == ACTION_FORAGE:
            e_max = energy_max_from_gene(genome[slot, GENE_STORAGE], p.e_max_min, p.e_max_span)
            h_rate = harvest_rate_from_gene(genome[slot, GENE_MOBILITY], p.harvest_max, p.harvest_span) * harvest_mult_from_age(int(age[slot]), p)
            if ext_h_mult != 1.0:
                h_rate *= ext_h_mult
            room_food = (e_max - energy[slot]) / p.conv_eff
            if room_food < 0.0:
                room_food = 0.0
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
                if p.pheromones_enabled and amt >= p.f_trail_min and p.q_forage > 0.0:
                    dep_mult = 1.25 if (p.aging_three_phase and p.aging_compensator and int(age[slot]) >= p.post_repro_age_eff) else 1.0
                    nt = trail[ay, ax] + p.q_forage * dep_mult
                    trail[ay, ax] = p.trail_max if nt > p.trail_max else nt
            last_action[slot] = ACTION_FORAGE
            act_forage += 1
            outcome_code = OUTCOME_FORAGE

        elif action == ACTION_MOVE:
            nx = ax + int(DX_8[move_dir])
            ny = ay + int(DY_8[move_dir])
            cost = nb_cost[move_dir]
            if p.metabolism_enabled:
                energy[slot] -= cost
                move_burn += cost
            agent_count[ay, ax] -= 1
            agent_count[ny, nx] += 1
            # Keep O(N) cell linked-list synchronized during Phase 5 so ACTION_SHARE sees movers live
            old_cidx = ay * width + ax
            prev_s = -1
            cur_s = int(cell_head[old_cidx])
            while cur_s >= 0:
                if cur_s == slot:
                    if prev_s < 0:
                        cell_head[old_cidx] = agent_next[slot]
                    else:
                        agent_next[prev_s] = agent_next[slot]
                    break
                prev_s = cur_s
                cur_s = int(agent_next[cur_s])
            new_cidx = ny * width + nx
            agent_next[slot] = cell_head[new_cidx]
            cell_head[new_cidx] = np.int32(slot)
            x[slot] = np.int16(nx)
            y[slot] = np.int16(ny)
            heading[slot] = np.int8(move_dir)
            if p.pheromones_enabled and p.q_move > 0.0:
                rich_vis = move_reason == MOVE_REASON_VISIBLE_TARGET and target_x >= 0 and food[target_y, target_x] >= p.f_trail_min
                rich_mem = move_reason == MOVE_REASON_MEMORY_TARGET and v_mem_used >= p.f_trail_min
                if rich_vis or rich_mem:
                    dep_mult = 1.25 if (p.aging_three_phase and p.aging_compensator and int(age[slot]) >= p.post_repro_age_eff) else 1.0
                    nt = trail[ny, nx] + p.q_move * dep_mult
                    trail[ny, nx] = p.trail_max if nt > p.trail_max else nt
            last_action[slot] = ACTION_MOVE
            act_move += 1
            outcome_code = OUTCOME_MOVE

        elif action == ACTION_SHARE:
            if share_target_slot >= 0 and alive[share_target_slot]:
                e_max_a = energy_max_from_gene(genome[slot, GENE_STORAGE], p.e_max_min, p.e_max_span)
                e_max_b = energy_max_from_gene(genome[share_target_slot, GENE_STORAGE], p.e_max_min, p.e_max_span)
                is_eld_c = p.aging_three_phase and p.aging_compensator and int(age[slot]) >= p.post_repro_age_eff
                theta_d = p.theta_donor_elder if is_eld_c else p.theta_donor
                surplus = p.share_frac * (energy[slot] - theta_d * e_max_a)
                max_recv = (e_max_b - energy[share_target_slot]) / p.eta_share
                de = surplus if surplus < max_recv else max_recv
                if de > 0.0:
                    energy[slot] -= de
                    recv = p.eta_share * de
                    energy[share_target_slot] += recv
                    if energy[share_target_slot] > e_max_b:
                        energy[share_target_slot] = e_max_b
                    share_loss_total += de - recv
                    share_energy_total += de
                    share_events += 1
            last_action[slot] = ACTION_SHARE
            act_share += 1
            outcome_code = OUTCOME_SHARE

        elif action == ACTION_REPRODUCE:
            bx = -1
            by = -1
            pair_valid = True
            b_slot = -1
            if p.repro_sexual:
                b_slot = int(mate_slot[slot])
                if b_slot < 0 or not alive[b_slot] or int(mate_slot[b_slot]) != slot:
                    pair_valid = False
                else:
                    b_e_max = energy_max_from_gene(
                        genome[b_slot, GENE_STORAGE], p.e_max_min, p.e_max_span
                    )
                    b_e_repro = repro_threshold_from_gene(
                        genome[b_slot, GENE_REPRO_STRATEGY],
                        b_e_max,
                        float(temperament[b_slot]),
                        p.e_repro_min,
                        p.e_repro_span,
                        p.repro_e_max_cap_frac,
                    )
                    if energy[b_slot] < b_e_repro:
                        pair_valid = False
                    else:
                        mdx = int(x[b_slot]) - ax
                        mdy = int(y[b_slot]) - ay
                        if _cheb_delta(mdx, mdy) > 1:
                            pair_valid = False
                        elif p.no_corner_cutting and mdx != 0 and mdy != 0:
                            if not (passable[ay, int(x[b_slot])] or passable[int(y[b_slot]), ax]):
                                pair_valid = False

            if pair_valid:
                if agent_count[ay, ax] < max_density[ay, ax]:
                    bx = ax
                    by = ay
                else:
                    n_nb = 0
                    for d in range(8):
                        if is_step_allowed(ax, ay, d, width, height, passable, p.no_corner_cutting):
                            nx = ax + int(DX_8[d])
                            ny = ay + int(DY_8[d])
                            if agent_count[ny, nx] < max_density[ny, nx]:
                                free_nb_x[n_nb] = np.int16(nx)
                                free_nb_y[n_nb] = np.int16(ny)
                                n_nb += 1
                    if n_nb > 0:
                        pick = int(
                            agent_u64(
                                p.sim_seed_u64, u_tick, np.uint64(agent_id[slot]), PURPOSE_BIRTH_CELL
                            )
                            % np.uint64(n_nb)
                        )
                        bx = int(free_nb_x[pick])
                        by = int(free_nb_y[pick])

            if pair_valid and bx >= 0 and n_free > 0:
                c_slot, n_free = heap_pop_min(free_slots, n_free)
                cid = next_agent_id
                next_agent_id += 1
                cid_u64 = np.uint64(cid)

                if p.repro_sexual:
                    # Identify mother (sex == 0) and father (sex == 1)
                    if int(sex[slot]) == 0:
                        m_slot = slot
                        f_slot = b_slot
                    else:
                        m_slot = b_slot
                        f_slot = slot

                    crossover_and_mutate_genome_into(
                        genome[m_slot],
                        genome[f_slot],
                        genome[c_slot],
                        p.sim_seed_u64,
                        u_tick,
                        cid_u64,
                        p.p_mut,
                        p.sigma_mut,
                    )
                    c_ca, c_cb = recombine_and_mutate_sexual(
                        chrom_a[m_slot],
                        chrom_b[m_slot],
                        chrom_a[f_slot],
                        chrom_b[f_slot],
                        p.sim_seed_u64,
                        u_tick,
                        cid_u64,
                        p.mu_del,
                    )
                    f_child, _ = compute_coancestry_njit(
                        int(agent_id[m_slot]),
                        int(agent_id[f_slot]),
                        ped_parent_a,
                        ped_parent_b,
                        ped_f,
                        p.ibd_max_depth,
                        ibd_nodes,
                        ibd_phi,
                    )

                    c_e_max = energy_max_from_gene(
                        genome[c_slot, GENE_STORAGE], p.e_max_min, p.e_max_span
                    )
                    o_a = p.alpha_m * p.e_overhead if int(sex[slot]) == 0 else (1.0 - p.alpha_m) * p.e_overhead
                    o_b = p.e_overhead - o_a
                    phi_a = repro_phi_from_gene(
                        genome[slot, GENE_REPRO_STRATEGY], p.phi_min, p.phi_span
                    )
                    phi_b = repro_phi_from_gene(
                        genome[b_slot, GENE_REPRO_STRATEGY], p.phi_min, p.phi_span
                    )
                    i_a = 0.5 * phi_a * (energy[slot] - o_a)
                    i_b = 0.5 * phi_b * (energy[b_slot] - o_b)
                    e_raw = i_a + i_b
                    if e_raw > c_e_max and e_raw > 0.0:
                        gamma = c_e_max / e_raw
                    else:
                        gamma = 1.0
                    e_child = gamma * e_raw
                    energy[slot] = energy[slot] - o_a - gamma * i_a
                    energy[b_slot] = energy[b_slot] - o_b - gamma * i_b
                    repro_overhead_total += p.e_overhead

                    repro_cooldown[slot] = np.int16(
                        repro_cooldown_from_gene(
                            genome[slot, GENE_REPRO_STRATEGY],
                            float(temperament[slot]),
                            p.cooldown_max,
                        )
                    )
                    repro_cooldown[b_slot] = np.int16(
                        repro_cooldown_from_gene(
                            genome[b_slot, GENE_REPRO_STRATEGY],
                            float(temperament[b_slot]),
                            p.cooldown_max,
                        )
                    )
                    mate_slot[slot] = np.int32(-1)
                    mate_slot[b_slot] = np.int32(-1)
                    repro_paired_done[b_slot] = True

                    lid = int(lineage_id[m_slot])
                    pa_val = agent_id[m_slot]
                    pb_val = agent_id[f_slot]
                    pa_slot = m_slot
                    pb_slot = f_slot
                    gen_a = int(generation[slot])
                    gen_b = int(generation[b_slot])
                    c_gen = (gen_a if gen_a >= gen_b else gen_b) + 1
                else:
                    mutate_genome_asexual_into(
                        genome[slot],
                        genome[c_slot],
                        p.sim_seed_u64,
                        u_tick,
                        cid_u64,
                        p.p_mut,
                        p.sigma_mut,
                    )
                    c_ca, c_cb = mutate_chromosomes_asexual(
                        chrom_a[slot],
                        chrom_b[slot],
                        p.sim_seed_u64,
                        u_tick,
                        cid_u64,
                        p.mu_del,
                    )
                    f_child = float(inbreeding_f[slot])
                    c_e_max = energy_max_from_gene(
                        genome[c_slot, GENE_STORAGE], p.e_max_min, p.e_max_span
                    )
                    avail = energy[slot] - p.e_overhead
                    phi_c = repro_phi_from_gene(
                        genome[slot, GENE_REPRO_STRATEGY], p.phi_min, p.phi_span
                    )
                    e_child = phi_c * avail
                    if e_child > c_e_max:
                        e_child = c_e_max
                    energy[slot] = avail - e_child
                    repro_overhead_total += p.e_overhead
                    repro_cooldown[slot] = np.int16(
                        repro_cooldown_from_gene(
                            genome[slot, GENE_REPRO_STRATEGY],
                            float(temperament[slot]),
                            p.cooldown_max,
                        )
                    )
                    lid = int(lineage_id[slot])
                    pa_val = agent_id[slot]
                    pb_val = np.int64(-1)
                    pa_slot = slot
                    pb_slot = -1
                    c_gen = int(generation[slot]) + 1

                agent_id[c_slot] = np.int64(cid)
                alive[c_slot] = True
                x[c_slot] = np.int16(bx)
                y[c_slot] = np.int16(by)
                energy[c_slot] = e_child
                age[c_slot] = np.int32(0)
                last_action[c_slot] = ACTION_NONE
                sex[c_slot] = np.uint8(
                    agent_u64(p.sim_seed_u64, u_tick, cid_u64, PURPOSE_SEX) & np.uint64(1)
                )
                heading[c_slot] = np.int8(
                    agent_u64(p.sim_seed_u64, u_tick, cid_u64, PURPOSE_HEADING) & np.uint64(7)
                )
                mem_x[c_slot] = np.int16(-1)
                mem_y[c_slot] = np.int16(-1)
                mem_food[c_slot] = 0.0
                mem_tick[c_slot] = np.int32(-1)
                repro_cooldown[c_slot] = np.int16(0)
                temperament[c_slot] = np.float32(
                    sample_temperament(
                        p.sim_seed_u64,
                        u_tick,
                        cid_u64,
                        p.temperament_std,
                        p.temperament_clip,
                    )
                )
                lineage_id[c_slot] = np.int64(lid)
                if 0 <= lid < lin_cap:
                    if lineage_counts[lid] == 0:
                        active_lineages += 1
                    lineage_counts[lid] += 1
                parent_a_id[c_slot] = pa_val
                parent_b_id[c_slot] = pb_val
                inbreeding_f[c_slot] = np.float32(f_child)
                chrom_a[c_slot] = c_ca
                chrom_b[c_slot] = c_cb
                generation[c_slot] = np.int32(c_gen)
                birth_tick[c_slot] = np.int32(tick)
                birth_x[c_slot] = np.int16(bx)
                birth_y[c_slot] = np.int16(by)
                birth_biome[c_slot] = biome_id[by, bx]

                # Append to flat PedigreeTable
                ped_parent_a[cid] = np.int32(pa_val)
                ped_parent_b[cid] = np.int32(pb_val)
                ped_f[cid] = np.float32(f_child)

                # Since cid strictly increases, appending keeps alive_by_id[:n_alive] sorted by id!
                alive_by_id[n_alive] = np.int32(c_slot)
                agent_count[by, bx] += 1
                bcidx = by * width + bx
                agent_next[c_slot] = cell_head[bcidx]
                cell_head[bcidx] = np.int32(c_slot)
                if ports_active:
                    lc_bufs.born_slot[born_count] = np.int32(c_slot)
                    lc_bufs.born_agent_id[born_count] = np.int64(cid)
                    lc_bufs.born_parent_a_slot[born_count] = np.int32(pa_slot)
                    lc_bufs.born_parent_b_slot[born_count] = np.int32(pb_slot)
                    born_count += 1
                n_alive += 1
                births += 1
                last_action[slot] = ACTION_REPRODUCE
                act_reproduce += 1
                outcome_code = OUTCOME_REPRODUCE
            else:
                if p.repro_sexual:
                    mate_slot[slot] = np.int32(-1)
                    if b_slot >= 0 and int(mate_slot[b_slot]) == slot:
                        mate_slot[b_slot] = np.int32(-1)
                if n_free == 0:
                    pool_full_hit = True
                last_action[slot] = ACTION_REST
                act_rest += 1
                outcome_code = OUTCOME_REPRO_FALLBACK_REST

        else:
            last_action[slot] = ACTION_REST
            act_rest += 1
            outcome_code = OUTCOME_REPRO_FALLBACK_REST if repro_disabled_fallback else OUTCOME_REST

        if is_tracked:
            sh_tid = int(agent_id[share_target_slot]) if share_target_slot >= 0 else -1
            n_logged = record_agent_decision(
                dec_bufs,
                n_logged,
                tick,
                pre_aid,
                idx,
                ax,
                ay,
                pre_energy,
                pre_food_c0,
                score_c0,
                u_forage,
                u_move,
                u_repro,
                u_share,
                u_rest,
                best_target_score,
                v_mem_used,
                sh_tid,
                pre_age,
                target_x,
                target_y,
                mem_x_used,
                mem_y_used,
                pre_others_c0,
                raw_action,
                outcome_code,
                move_dir,
                move_reason,
                pre_heading,
                pool_blocked,
            )

    # End-of-tick repro_cooldown decrement ONLY for agents that did NOT reproduce this tick (§3.1)
    for idx in range(n_order):
        slot = int(order[idx])
        if alive[slot] and last_action[slot] != ACTION_REPRODUCE and repro_cooldown[slot] > 0:
            repro_cooldown[slot] -= np.int16(1)

    return (
        n_free,
        n_alive,
        active_lineages,
        next_agent_id,
        births,
        act_forage,
        act_move,
        act_reproduce,
        act_share,
        act_rest,
        share_events,
        harvested_food,
        harvested_energy,
        assimilation_loss,
        move_burn,
        repro_overhead_total,
        share_energy_total,
        share_loss_total,
        pool_full_hit,
        n_logged,
        born_count,
    )


@nb.njit(fastmath=False, parallel=False, cache=True)
def _trail_summary_kernel(trail: np.ndarray, passable: np.ndarray) -> tuple[float, float]:
    h, w = trail.shape
    tot = 0.0
    cnt = 0
    mx = 0.0
    for y in range(h):
        for x in range(w):
            if passable[y, x]:
                v = trail[y, x]
                tot += v
                cnt += 1
                if v > mx:
                    mx = v
    return (tot / float(cnt)) if cnt > 0 else 0.0, mx


@nb.njit(fastmath=False, parallel=False, cache=True)
def _sum_2d_kernel(arr: np.ndarray) -> float:
    h, w = arr.shape
    s = 0.0
    for y in range(h):
        for x in range(w):
            s += arr[y, x]
    return s


@nb.njit(fastmath=False, parallel=False, cache=True)
def _compute_stats_single_pass_kernel(
    alive_by_id: np.ndarray,
    n_alive: int,
    energy: np.ndarray,
    age: np.ndarray,
    generation: np.ndarray,
    sex: np.ndarray,
    inbreeding_f: np.ndarray,
    chrom_a: np.ndarray,
    chrom_b: np.ndarray,
    genome: np.ndarray,
    compute_genes: bool,
    out_gene_means: np.ndarray,
    out_gene_stds: np.ndarray,
) -> tuple[float, float, float, float, float, float, float]:
    """Single-pass @njit stats: total_energy, mean_age, mean_generation, sex_ratio_f, mean_F, mean_n_hom, mean_n_het."""
    if n_alive == 0:
        if compute_genes:
            for k in range(NUM_GENES):
                out_gene_means[k] = 0.0
                out_gene_stds[k] = 0.0
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    tot_e = 0.0
    tot_age = 0.0
    tot_gen = 0.0
    tot_f_sex = 0
    tot_ibd = 0.0
    tot_hom = 0
    tot_het = 0

    if compute_genes:
        g_sum = np.zeros(NUM_GENES, dtype=np.float64)
        g_sq = np.zeros(NUM_GENES, dtype=np.float64)
        for i in range(n_alive):
            s = int(alive_by_id[i])
            tot_e += energy[s]
            tot_age += age[s]
            tot_gen += generation[s]
            if int(sex[s]) == 0:
                tot_f_sex += 1
            tot_ibd += float(inbreeding_f[s])
            nh, nht = count_hom_het(chrom_a[s], chrom_b[s])
            tot_hom += nh
            tot_het += nht
            for k in range(NUM_GENES):
                v = genome[s, k]
                g_sum[k] += v
                g_sq[k] += v * v
        inv_n = 1.0 / float(n_alive)
        for k in range(NUM_GENES):
            mu = g_sum[k] * inv_n
            var = g_sq[k] * inv_n - mu * mu
            if var < 0.0:
                var = 0.0
            out_gene_means[k] = mu
            out_gene_stds[k] = math.sqrt(var)
        return (
            tot_e,
            tot_age * inv_n,
            tot_gen * inv_n,
            float(tot_f_sex) * inv_n,
            tot_ibd * inv_n,
            float(tot_hom) * inv_n,
            float(tot_het) * inv_n,
        )

    for i in range(n_alive):
        s = int(alive_by_id[i])
        tot_e += energy[s]
        tot_age += age[s]
        tot_gen += generation[s]
        if int(sex[s]) == 0:
            tot_f_sex += 1
        tot_ibd += float(inbreeding_f[s])
        nh, nht = count_hom_het(chrom_a[s], chrom_b[s])
        tot_hom += nh
        tot_het += nht
    inv_n = 1.0 / float(n_alive)
    return (
        tot_e,
        tot_age * inv_n,
        tot_gen * inv_n,
        float(tot_f_sex) * inv_n,
        tot_ibd * inv_n,
        float(tot_hom) * inv_n,
        float(tot_het) * inv_n,
    )


def _get_alive_sorted_by_id(state: WorldState) -> np.ndarray:
    """Return alive slot indices sorted strictly by ascending agent_id."""
    if (
        state._bookkeeping_n_alive != state.n_alive
        or state._bookkeeping_next_agent_id != state.next_agent_id
    ):
        rebuild_bookkeeping(state)
    return state.alive_by_id[: state.n_alive].copy()


def step(
    state: WorldState,
    event_engine: EventEngine | None = None,
    chronicle: Chronicle | None = None,
    *,
    collect_gene_stats: bool = False,
    params: KernelParams | None = None,
    decision_tracker: DecisionTracker | None = None,
    ext_runtime: ExtensionRuntime | None = None,
) -> TickStats:
    """Advance WorldState by exactly 1 deterministic tick (P1a + P1a+ + ENG-07 + ADR-0003 Phase Extensions)."""
    cfg = state.config
    state.tick += 1

    # Sync guard in case an external caller mutated SoA arrays directly
    if (
        state._bookkeeping_n_alive != state.n_alive
        or state._bookkeeping_next_agent_id != state.next_agent_id
    ):
        rebuild_bookkeeping(state)

    # Resolve ExtensionRuntime (zero-cost None fast-path when no extensions are active)
    rt: ExtensionRuntime | None = ext_runtime if ext_runtime is not None else state._ext_runtime
    if ext_runtime is None:
        if rt is not None and rt._bound_config is not None and rt._bound_config is not cfg:
            from genesis.extensions.registry import reconcile_extensions

            rt = reconcile_extensions(state, debug_validate=rt.debug_validate)
        elif rt is None and (cfg.has_active_extensions() or state.extensions):
            from genesis.extensions.registry import reconcile_extensions

            rt = reconcile_extensions(state)
    ports_active = rt is not None and rt.active

    # Optional dynamic pool expansion & PedigreeTable capacity check before tick actions
    if cfg.population.pool_auto_grow:
        grow_pool_if_needed(state, ext_runtime=rt)
    grow_pedigree_if_needed(state)
    if ports_active:
        assert rt is not None
        if rt.ports.cap != state.cap:
            rt.on_pool_grow(state, rt.ports.cap, state.cap)

    # 1. Events (with cached m_ones fast path + climate_shift + migration + ext:* routing)
    if event_engine is None:
        event_engine = EventEngine(cfg.events, state.width, state.height)
    m_r_map, m_k_map, shock_loss, mean_delta_t, started_ev, ended_ev = event_engine.apply_for_tick(state)

    # HOOK 1: on_pre_environment (read-only ClimateContext per ADR-0003 §3.3)
    if ports_active:
        assert rt is not None
        rt.run_pre_environment(state, event_engine.last_ext_events, event_engine.last_climate_context)

    # 2. Environment regeneration & cap_clip_loss (+ conservative G1 trail diffusion & evap)
    if ports_active:
        assert rt is not None
        regen_total, cap_clip_loss = step_environment_kernel_ext(
            state.food,
            state.k_base,
            state.r_base,
            state.passable,
            m_r_map,
            m_k_map,
            rt.ports.ext_r_mult,
            rt.ports.ext_k_mult,
            state.k_eff,
            state.r_eff,
            state.tick,
            cfg.season.amplitude,
            cfg.season.period,
            cfg.season.s_min,
            cfg.season.epsilon,
        )
    else:
        regen_total, cap_clip_loss = step_environment_kernel(
            state.food,
            state.k_base,
            state.r_base,
            state.passable,
            m_r_map,
            m_k_map,
            state.k_eff,
            state.r_eff,
            state.tick,
            cfg.season.amplitude,
            cfg.season.period,
            cfg.season.s_min,
            cfg.season.epsilon,
        )
    if cfg.pheromones.enabled:
        step_trail_kernel(
            state.trail,
            state.trail_tmp,
            state.passable,
            cfg.pheromones.evap_rate,
            cfg.pheromones.diff_rate,
            cfg.pheromones.trail_max,
            cfg.geometry.no_corner_cutting,
        )

    p = params if params is not None else build_kernel_params(cfg)

    # Prepare ENG-07 decision tracker buffers (zero-alloc singletons when disabled)
    if decision_tracker is not None:
        track_mode, tracked_ids, min_tid, max_tid, dec_bufs = decision_tracker.prepare_for_tick(state)
    else:
        track_mode = TRACK_MODE_OFF
        tracked_ids = _EMPTY_TRACKED_IDS
        min_tid = 0
        max_tid = -1
        dec_bufs = _EMPTY_DECISION_BUFFERS

    # HOOK 2: on_pre_metabolism
    if ports_active:
        assert rt is not None
        rt.run_pre_metabolism(state)
        met_ports = rt.ports.met
        lc_bufs = rt.lifecycle_bufs
    else:
        met_ports = EMPTY_MET_PORTS
        lc_bufs = EMPTY_LIFECYCLE_BUFS

    # 3. Age, metabolism, genetic load, ext drain/hazard, starvation, Gompertz mortality (O(N) via alive_by_id!)
    (
        state.n_free,
        state.n_alive,
        state.active_lineages,
        deaths_starv,
        deaths_age,
        deaths_load,
        deaths_ext,
        death_age_sum,
        metabolism_burn,
        ext_energy_drain_total,
        death_loss,
        n_logged,
        died_count,
    ) = _step_aging_and_metabolism_kernel(
        state.tick,
        state.agent_id,
        state.alive,
        state.x,
        state.y,
        state.energy,
        state.age,
        state.last_action,
        state.heading,
        state.mem_x,
        state.mem_y,
        state.genome,
        state.inbreeding_f,
        state.chrom_a,
        state.chrom_b,
        state.lineage_id,
        state.lineage_counts,
        state.active_lineages,
        state.food,
        state.agent_count,
        state.free_slots,
        state.n_free,
        state.alive_by_id,
        state.n_alive,
        p,
        track_mode,
        tracked_ids,
        min_tid,
        max_tid,
        dec_bufs,
        ports_active,
        met_ports,
        lc_bufs,
    )

    # HOOK 3: on_post_metabolism (Phase 3 death cleanup + ext_mate_eligible before Phase 4b)
    if ports_active:
        assert rt is not None
        rt.run_post_metabolism(state, died_count)
        mate_elig_arr = rt.ports.ext_mate_eligible
    else:
        mate_elig_arr = EMPTY_MATE_ELIGIBLE

    # 4. Activation order + O(N) cell linked-list spatial index (reset cell_head even when n_order == 0!)
    n_order = state.n_alive
    if n_order > 0:
        state.order_buf[:n_order] = state.alive_by_id[:n_order]
        if cfg.activation_order == "random" and n_order > 1:
            rng_shuffle_int32(state.rng_states, RNG_ORDER, state.order_buf, n_order)
        build_cell_linked_list(
            state.alive_by_id,
            n_order,
            state.x,
            state.y,
            state.width,
            state.cell_head,
            state.agent_next,
        )
    else:
        state.cell_head.fill(-1)

    # 4b. Explicit sexual pair matching (O(N), G1 no-corner-cutting, SplitMix64, ext_mate_eligible)
    if p.repro_sexual and n_order > 0:
        mate_pairs = sexual_matching_phase_kernel(
            state.order_buf,
            n_order,
            state.tick,
            state.width,
            state.height,
            state.passable,
            state.agent_count,
            state.max_density,
            state.cell_head,
            state.agent_next,
            state.agent_id,
            state.alive,
            state.x,
            state.y,
            state.energy,
            state.age,
            state.sex,
            state.genome,
            state.repro_cooldown,
            state.temperament,
            state.mate_ready,
            state.mate_slot,
            state.repro_paired_done,
            state.ped_parent_a,
            state.ped_parent_b,
            state.ped_f,
            state.ibd_nodes,
            state.ibd_phi,
            p,
            ports_active,
            mate_elig_arr,
        )
    else:
        mate_pairs = 0

    # HOOK 4: on_pre_actions (ext_harvest_mult / ext_move_cost_mult before Utility AI)
    if ports_active:
        assert rt is not None
        rt.run_pre_actions(state)
        act_ports = rt.ports.act
    else:
        act_ports = EMPTY_ACTION_PORTS

    # 5. Agent decisions & actions (5 actions, G1, P1b, SplitMix64, Sexual/IBD, Trail, Share, ENG-07)
    (
        state.n_free,
        state.n_alive,
        state.active_lineages,
        state.next_agent_id,
        births,
        act_forage,
        act_move,
        act_reproduce,
        act_share,
        act_rest,
        share_events,
        harvested_food,
        harvested_energy,
        assimilation_loss,
        move_burn,
        repro_overhead,
        share_energy_total,
        share_loss,
        pool_full_hit,
        n_logged,
        born_count,
    ) = _step_agents_kernel(
        state.order_buf,
        n_order,
        state.alive_by_id,
        state.tick,
        state.width,
        state.height,
        state.biome_id,
        state.food,
        state.passable,
        state.agent_count,
        state.max_density,
        state.move_cost_mult,
        state.trail,
        state.cell_head,
        state.agent_next,
        state.agent_id,
        state.alive,
        state.x,
        state.y,
        state.energy,
        state.age,
        state.last_action,
        state.heading,
        state.mem_x,
        state.mem_y,
        state.mem_food,
        state.mem_tick,
        state.genome,
        state.sex,
        state.repro_cooldown,
        state.temperament,
        state.lineage_id,
        state.lineage_counts,
        state.active_lineages,
        state.parent_a_id,
        state.parent_b_id,
        state.inbreeding_f,
        state.chrom_a,
        state.chrom_b,
        state.generation,
        state.birth_tick,
        state.birth_x,
        state.birth_y,
        state.birth_biome,
        state.ped_parent_a,
        state.ped_parent_b,
        state.ped_f,
        state.mate_slot,
        state.repro_paired_done,
        state.ibd_nodes,
        state.ibd_phi,
        state.free_slots,
        state.n_free,
        state.n_alive,
        state.next_agent_id,
        p,
        track_mode,
        tracked_ids,
        min_tid,
        max_tid,
        dec_bufs,
        n_logged,
        ports_active,
        act_ports,
        lc_bufs,
    )

    state._bookkeeping_n_alive = state.n_alive
    state._bookkeeping_next_agent_id = state.next_agent_id

    # HOOK 5: on_post_actions (Phase 5 birth inheritance + post-move spatial interactions)
    if ports_active:
        assert rt is not None
        rt.run_post_actions(state, born_count)
        ext_food_inflow = rt.ports.food_inflow
        ext_food_outflow = rt.ports.food_outflow
    else:
        ext_food_inflow = 0.0
        ext_food_outflow = 0.0

    if decision_tracker is not None:
        decision_tracker.commit_tick(state, n_logged)

    # Record closed ledgers
    state.food_ledger.record_tick(
        regen=regen_total,
        harvested=harvested_food,
        cap_clip_loss=cap_clip_loss,
        shock_loss=shock_loss,
        ext_inflow=ext_food_inflow,
        ext_outflow=ext_food_outflow,
    )
    state.energy_ledger.record_tick(
        harvested_energy=harvested_energy,
        assimilation_loss=assimilation_loss,
        external_inflow=0.0,
        metabolism_burn=metabolism_burn,
        move_burn=move_burn,
        repro_overhead=repro_overhead,
        death_loss=death_loss,
        share_loss=share_loss,
        ext_energy_drain=ext_energy_drain_total,
    )

    # 6–7. Single-pass @njit Stats & O(1) Chronicle
    total_food = _sum_2d_kernel(state.food)
    mean_trail, max_trail = (
        _trail_summary_kernel(state.trail, state.passable)
        if cfg.pheromones.enabled
        else (0.0, 0.0)
    )
    g_means_arr = np.empty(NUM_GENES, dtype=np.float64)
    g_stds_arr = np.empty(NUM_GENES, dtype=np.float64)
    (
        total_energy,
        mean_age,
        mean_generation,
        sex_ratio_f,
        mean_inbreeding_f,
        mean_n_hom,
        mean_n_het,
    ) = _compute_stats_single_pass_kernel(
        state.alive_by_id,
        state.n_alive,
        state.energy,
        state.age,
        state.generation,
        state.sex,
        state.inbreeding_f,
        state.chrom_a,
        state.chrom_b,
        state.genome,
        collect_gene_stats,
        g_means_arr,
        g_stds_arr,
    )
    mean_energy = total_energy / state.n_alive if state.n_alive > 0 else 0.0

    ext_metrics = rt.collect_all_metrics(state) if (ports_active and rt is not None) else {}

    stats = TickStats(
        tick=state.tick,
        n_alive=state.n_alive,
        births=births,
        deaths_starvation=deaths_starv,
        deaths_age=deaths_age,
        deaths_load=deaths_load,
        deaths_ext=deaths_ext,
        ext_energy_drain=ext_energy_drain_total,
        act_forage=act_forage,
        act_move=act_move,
        act_reproduce=act_reproduce,
        act_share=act_share,
        act_rest=act_rest,
        share_events=share_events,
        share_energy_total=share_energy_total,
        share_loss=share_loss,
        total_food=total_food,
        total_energy=total_energy,
        mean_energy=mean_energy,
        mean_age=mean_age,
        mean_generation=mean_generation,
        death_age_sum=death_age_sum,
        active_lineages=state.active_lineages,
        pool_full_hit=pool_full_hit,
        mean_delta_t=mean_delta_t,
        sex_ratio_f=sex_ratio_f,
        mate_pairs=mate_pairs,
        mean_inbreeding_f=mean_inbreeding_f,
        mean_n_hom=mean_n_hom,
        mean_n_het=mean_n_het,
        mean_trail=mean_trail,
        max_trail=max_trail,
        mean_genes=tuple(float(v) for v in g_means_arr) if (collect_gene_stats and state.n_alive > 0) else None,
        std_genes=tuple(float(v) for v in g_stds_arr) if (collect_gene_stats and state.n_alive > 0) else None,
        ext_metrics=ext_metrics,
    )

    if chronicle is not None:
        chronicle.update(state, stats, started_ev, ended_ev)

    return stats


def run(
    state: WorldState,
    ticks: int,
    chronicle: Chronicle | None = None,
    stop_on_extinction: bool = False,
    *,
    collect_gene_stats: bool = False,
    decision_tracker: DecisionTracker | None = None,
) -> list[TickStats]:
    """Run `ticks` simulation steps and return per-tick statistics."""
    event_engine = EventEngine(state.config.events, state.width, state.height)
    params = build_kernel_params(state.config)
    history: list[TickStats] = []
    for _ in range(ticks):
        stats = step(
            state,
            event_engine=event_engine,
            chronicle=chronicle,
            collect_gene_stats=collect_gene_stats,
            params=params,
            decision_tracker=decision_tracker,
        )
        history.append(stats)
        if stop_on_extinction and stats.n_alive == 0:
            break
    return history
