"""Numba @njit kernels for virology extension (ext_id = 1, V1-V3, ext-virology-spec v1.1)."""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from genesis.core.decision import is_step_allowed
from genesis.core.genetics import (
    GENE_MOBILITY,
    GENE_REPRO_STRATEGY,
    GENE_SOCIALITY,
    GENE_STORAGE,
    GENE_VISION,
    energy_max_from_gene,
    reflect_01,
)
from genesis.core.recessive_load import popcount64
from genesis.core.rng import agent_normal, agent_u64, agent_uniform, ext_global_u64, ext_global_uniform
from genesis.core.state import DX_8, DY_8
from genesis.extensions.base import compose_hazard_prob
from genesis.extensions.virology.config import VirologyKernelParams

_TWO_PI = 2.0 * math.pi
_VIROLOGY_EXT_ID = np.uint64(1)

# Infection state codes
INF_SUSCEPTIBLE = np.uint8(0)
INF_ACTIVE = np.uint8(1)
INF_LATENT = np.uint8(2)

# Safe HGT adaptive gene indices (GENE_STORAGE=1 strictly excluded to protect energy <= E_max!)
_SAFE_HGT_GENES = np.array(
    [GENE_VISION, GENE_MOBILITY, GENE_REPRO_STRATEGY, GENE_SOCIALITY],
    dtype=np.int8,
)

# Disjoint SplitMix64 purpose codes for ext_id = 1 ([1_000_000 .. 1_999_999], ext-virology-spec v1.1 §1.2)
PURPOSE_INIT_MHC_A = np.uint64(1_000_001)
PURPOSE_INIT_MHC_B = np.uint64(1_000_002)

PURPOSE_INH_MHC_A = np.uint64(1_000_010)
PURPOSE_INH_MHC_B = np.uint64(1_000_011)
PURPOSE_MUT_MHC_A_TRIG = np.uint64(1_000_012)
PURPOSE_MUT_MHC_A_BIT = np.uint64(1_000_013)
PURPOSE_MUT_MHC_B_TRIG = np.uint64(1_000_014)
PURPOSE_MUT_MHC_B_BIT = np.uint64(1_000_015)

PURPOSE_VERT_ACT = np.uint64(1_000_020)
PURPOSE_VERT_LAT = np.uint64(1_000_021)

PURPOSE_CON_INFECT = np.uint64(1_000_030)
PURPOSE_CON_DONOR = np.uint64(1_000_031)
PURPOSE_ENV_INFECT = np.uint64(1_000_032)

PURPOSE_TX_ANT_TRIG = np.uint64(1_000_040)
PURPOSE_TX_ANT_BIT = np.uint64(1_000_041)
PURPOSE_TX_VIR_TRIG = np.uint64(1_000_042)
PURPOSE_TX_VIR_Z1 = np.uint64(1_000_043)
PURPOSE_TX_VIR_Z2 = np.uint64(1_000_044)
PURPOSE_SUPER_TRIG = np.uint64(1_000_045)
PURPOSE_SUPER_MASK = np.uint64(1_000_046)
PURPOSE_TX_LAT_TRIG = np.uint64(1_000_047)
PURPOSE_TX_LAT_Z1 = np.uint64(1_000_048)
PURPOSE_TX_LAT_Z2 = np.uint64(1_000_049)

PURPOSE_INTRA_ANT_TRIG = np.uint64(1_000_050)
PURPOSE_INTRA_ANT_BIT = np.uint64(1_000_051)
PURPOSE_INTRA_VIR_TRIG = np.uint64(1_000_052)
PURPOSE_INTRA_VIR_Z1 = np.uint64(1_000_053)
PURPOSE_INTRA_VIR_Z2 = np.uint64(1_000_054)

PURPOSE_LAT_ENTER = np.uint64(1_000_060)
PURPOSE_LAT_REACT = np.uint64(1_000_061)
PURPOSE_ERV_INT = np.uint64(1_000_062)
PURPOSE_ERV_INH_M = np.uint64(1_000_063)
PURPOSE_ERV_INH_F = np.uint64(1_000_064)
PURPOSE_ERV_INH_TIE = np.uint64(1_000_065)
PURPOSE_ERV_SIL = np.uint64(1_000_066)
PURPOSE_ERV_REACT = np.uint64(1_000_067)
PURPOSE_HGT_CAP = np.uint64(1_000_068)
PURPOSE_HGT_GENE = np.uint64(1_000_069)
PURPOSE_HGT_APPLY = np.uint64(1_000_070)

# Global draw_index offsets for ext_global_u64(sim_seed, tick, ext_id=1, draw_index)
GLOBAL_MHC_POOL_BASE = np.uint64(0)
GLOBAL_OUTBREAK_BASE = np.uint64(1_000_000)
GLOBAL_STRAIN_ANT_BASE = np.uint64(2_000_000)
GLOBAL_NECRO_RESERVOIR_BASE = np.uint64(1_000_000_000)
GLOBAL_SHED_RESERVOIR_BASE = np.uint64(2_000_000_000)


@nb.njit(fastmath=False, parallel=False, cache=True)
def _sigmoid_neg(x: float) -> float:
    """Compute 1 / (1 + exp(x)) safely without float64 overflow."""
    if x >= 60.0:
        return 0.0
    if x <= -60.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(x))


@nb.njit(fastmath=False, parallel=False, cache=True)
def _compute_recognition(
    antigen: np.uint64,
    mhc_a_s: np.uint64,
    mhc_b_s: np.uint64,
    erv_flags_s: np.uint8,
    erv_antigen_s: np.uint64,
    imm_mem: np.ndarray,
    imm_mem_tick: np.ndarray,
    slot: int,
    tick: int,
    vp: VirologyKernelParams,
) -> tuple[float, float]:
    """Compute (r_mhc, r_mem) from diploid MHC (+ optional ERV) and 4-slot decaying immune memory."""
    da = popcount64(antigen ^ mhc_a_s)
    db = popcount64(antigen ^ mhc_b_s)
    d_min = da if da <= db else db
    if vp.erv_enabled and (int(erv_flags_s) & 1) != 0:
        de = popcount64(antigen ^ erv_antigen_s)
        if de < d_min:
            d_min = de
    r_mhc = _sigmoid_neg(vp.beta_mhc * (float(d_min) - vp.d0_mhc))

    r_mem = 0.0
    for m in range(4):
        tm = int(imm_mem_tick[slot, m])
        if tm >= 0:
            dt = tick - tm
            if dt < 0:
                dt = 0
            dm = popcount64(antigen ^ imm_mem[slot, m])
            val = math.exp(-vp.lambda_imm * float(dt)) * _sigmoid_neg(
                vp.beta_mem * (float(dm) - vp.d0_mem)
            )
            if val > r_mem:
                r_mem = val
    return r_mhc, r_mem


@nb.njit(fastmath=False, parallel=False, cache=True)
def _deposit_env_virion(
    y: int,
    x: int,
    width: int,
    delta_v: float,
    antigen: np.uint64,
    clade_antigen: np.uint64,
    virulence: float,
    latency: float,
    strain_id: int,
    env_virion: np.ndarray,
    env_antigen: np.ndarray,
    env_clade_antigen: np.ndarray,
    env_virulence: np.ndarray,
    env_latency: np.ndarray,
    env_strain_id: np.ndarray,
    cell_shed_seq: np.ndarray,
    reservoir_base: np.uint64,
    v_env_max: float,
    sim_seed_u64: np.uint64,
    u_tick: np.uint64,
) -> None:
    """Unified reservoir-sampling environmental virion deposit (ext-virology-spec v1.1 §2.1D)."""
    if delta_v <= 0.0:
        return
    cur = env_virion[y, x]
    new_v = cur + delta_v
    if new_v > v_env_max:
        new_v = v_env_max
    cidx = y * width + x
    seq = int(cell_shed_seq[cidx])
    replace = False
    if cur <= 0.0:
        replace = True
    else:
        u = ext_global_uniform(
            sim_seed_u64,
            u_tick,
            _VIROLOGY_EXT_ID,
            reservoir_base + np.uint64(cidx) * np.uint64(1_000) + np.uint64(seq),
        )
        if u < delta_v / (cur + delta_v):
            replace = True
    if replace:
        env_antigen[y, x] = antigen
        env_clade_antigen[y, x] = clade_antigen
        env_virulence[y, x] = np.float32(virulence)
        env_latency[y, x] = np.float32(latency)
        env_strain_id[y, x] = np.int32(strain_id)
    env_virion[y, x] = new_v
    cell_shed_seq[cidx] = np.int32(seq + 1)


@nb.njit(fastmath=False, parallel=False, cache=True)
def init_mhc_kernel(
    alive_by_id: np.ndarray,
    n_alive: int,
    agent_id: np.ndarray,
    mhc_a: np.ndarray,
    mhc_b: np.ndarray,
    sim_seed_u64: np.uint64,
    u_tick: np.uint64,
    init_mhc_alleles: int,
) -> None:
    """Initialize diploid 64-bit MHC alleles from standing pool K_mhc (or unique uint64 if K_mhc == 0)."""
    if init_mhc_alleles > 0:
        pool = np.empty(init_mhc_alleles, dtype=np.uint64)
        for k in range(init_mhc_alleles):
            pool[k] = ext_global_u64(
                sim_seed_u64, np.uint64(0), _VIROLOGY_EXT_ID, GLOBAL_MHC_POOL_BASE + np.uint64(k)
            )
        k_u64 = np.uint64(init_mhc_alleles)
        for i in range(n_alive):
            s = int(alive_by_id[i])
            aid = np.uint64(agent_id[s])
            ia = int(agent_u64(sim_seed_u64, u_tick, aid, PURPOSE_INIT_MHC_A) % k_u64)
            ib = int(agent_u64(sim_seed_u64, u_tick, aid, PURPOSE_INIT_MHC_B) % k_u64)
            mhc_a[s] = pool[ia]
            mhc_b[s] = pool[ib]
    else:
        for i in range(n_alive):
            s = int(alive_by_id[i])
            aid = np.uint64(agent_id[s])
            mhc_a[s] = agent_u64(sim_seed_u64, u_tick, aid, PURPOSE_INIT_MHC_A)
            mhc_b[s] = agent_u64(sim_seed_u64, u_tick, aid, PURPOSE_INIT_MHC_B)


@nb.njit(fastmath=False, parallel=False, cache=True)
def seed_outbreak_kernel(
    alive_by_id: np.ndarray,
    n_alive: int,
    x: np.ndarray,
    y: np.ndarray,
    region_mask: np.ndarray,
    inf_state: np.ndarray,
    viral_load: np.ndarray,
    imm_act: np.ndarray,
    virus_antigen: np.ndarray,
    virus_clade_antigen: np.ndarray,
    virus_virulence: np.ndarray,
    virus_latency: np.ndarray,
    virus_strain_id: np.ndarray,
    hgt_gene_idx: np.ndarray,
    hgt_gene_val: np.ndarray,
    count: int,
    strain_id: int,
    antigen: np.uint64,
    virulence: float,
    latency: float,
    initial_load: float,
    event_idx: int,
    sim_seed_u64: np.uint64,
    u_tick: np.uint64,
) -> int:
    """Deterministically infect up to `count` SUSCEPTIBLE agents in region_mask without replacement."""
    if count <= 0 or n_alive <= 0:
        return 0
    cands = np.empty(n_alive, dtype=np.int32)
    n_cand = 0
    for i in range(n_alive):
        s = int(alive_by_id[i])
        if inf_state[s] == INF_SUSCEPTIBLE and region_mask[int(y[s]), int(x[s])]:
            cands[n_cand] = np.int32(s)
            n_cand += 1
    if n_cand == 0:
        return 0
    n_pick = count if count < n_cand else n_cand
    draw_base = GLOBAL_OUTBREAK_BASE + np.uint64(event_idx) * np.uint64(10_000)
    for k in range(n_pick):
        rem = n_cand - k
        r = ext_global_u64(sim_seed_u64, u_tick, _VIROLOGY_EXT_ID, draw_base + np.uint64(k))
        j = k + int(r % np.uint64(rem))
        tmp = cands[k]
        cands[k] = cands[j]
        cands[j] = tmp
        s = int(cands[k])
        inf_state[s] = INF_ACTIVE
        viral_load[s] = initial_load
        imm_act[s] = np.float32(0.0)
        virus_antigen[s] = antigen
        virus_clade_antigen[s] = antigen
        virus_virulence[s] = np.float32(virulence)
        virus_latency[s] = np.float32(latency)
        virus_strain_id[s] = np.int32(strain_id)
        hgt_gene_idx[s] = np.int8(-1)
        hgt_gene_val[s] = np.float32(0.0)
    return n_pick


@nb.njit(fastmath=False, parallel=False, cache=True)
def decay_env_virions_kernel(
    env_virion: np.ndarray,
    env_antigen: np.ndarray,
    env_clade_antigen: np.ndarray,
    env_virulence: np.ndarray,
    env_latency: np.ndarray,
    env_strain_id: np.ndarray,
    passable: np.ndarray,
    temperature_base: np.ndarray,
    moisture: np.ndarray,
    has_climate_shift: bool,
    delta_t_map: np.ndarray,
    delta_m_map: np.ndarray,
    tick: int,
    season_period: int,
    vp: VirologyKernelParams,
) -> None:
    """Seasonal + climate_shift decay of extracellular virions on passable grid cells."""
    h, w = env_virion.shape
    dt_season = vp.delta_t_season * math.sin(_TWO_PI * float(tick) / float(season_period))
    for yy in range(h):
        for xx in range(w):
            v = env_virion[yy, xx]
            if v <= 0.0:
                continue
            if not passable[yy, xx]:
                env_virion[yy, xx] = 0.0
                env_antigen[yy, xx] = np.uint64(0)
                env_clade_antigen[yy, xx] = np.uint64(0)
                env_virulence[yy, xx] = np.float32(0.0)
                env_latency[yy, xx] = np.float32(0.0)
                env_strain_id[yy, xx] = np.int32(0)
                continue
            t_eff = temperature_base[yy, xx] + dt_season
            m_eff = moisture[yy, xx]
            if has_climate_shift:
                t_eff += delta_t_map[yy, xx]
                m_eff += delta_m_map[yy, xx]
            if m_eff < 0.0:
                m_eff = 0.0
            elif m_eff > 1.0:
                m_eff = 1.0
            t_excess = t_eff - vp.t_ref_decay
            if t_excess < 0.0:
                t_excess = 0.0
            delta_env = vp.delta_env_base * math.exp(
                vp.alpha_t_decay * t_excess + vp.alpha_m_decay * (1.0 - m_eff)
            )
            if delta_env < vp.delta_env_min:
                delta_env = vp.delta_env_min
            elif delta_env > 1.0:
                delta_env = 1.0
            nv = v * (1.0 - delta_env)
            if nv < 1e-6:
                env_virion[yy, xx] = 0.0
                env_antigen[yy, xx] = np.uint64(0)
                env_clade_antigen[yy, xx] = np.uint64(0)
                env_virulence[yy, xx] = np.float32(0.0)
                env_latency[yy, xx] = np.float32(0.0)
                env_strain_id[yy, xx] = np.int32(0)
            else:
                env_virion[yy, xx] = nv


@nb.njit(fastmath=False, parallel=False, cache=True)
def pre_metabolism_virology_kernel(
    alive_by_id: np.ndarray,
    n_alive: int,
    agent_id: np.ndarray,
    energy: np.ndarray,
    age: np.ndarray,
    genome: np.ndarray,
    e_max_min: float,
    e_max_span: float,
    senescence_age: int,
    mhc_a: np.ndarray,
    mhc_b: np.ndarray,
    inf_state: np.ndarray,
    viral_load: np.ndarray,
    imm_act: np.ndarray,
    virus_antigen: np.ndarray,
    virus_clade_antigen: np.ndarray,
    virus_virulence: np.ndarray,
    virus_latency: np.ndarray,
    virus_strain_id: np.ndarray,
    imm_mem: np.ndarray,
    imm_mem_tick: np.ndarray,
    imm_mem_ptr: np.ndarray,
    erv_antigen: np.ndarray,
    erv_virulence: np.ndarray,
    erv_flags: np.ndarray,
    erv_strain_id: np.ndarray,
    hgt_gene_idx: np.ndarray,
    hgt_gene_val: np.ndarray,
    ext_energy_drain: np.ndarray,
    ext_mort_hazard: np.ndarray,
    sim_seed_u64: np.uint64,
    tick: int,
    vp: VirologyKernelParams,
) -> tuple[int, int, int]:
    """Within-host 2D (V_t, imm_act) dynamics, clearance, latency/ERV transitions, and CouplingPorts output.

    Returns (recoveries_this_tick, erv_integrations_this_tick, erv_reactivations_this_tick).
    """
    u_tick = np.uint64(tick)
    recoveries = 0
    erv_ints = 0
    erv_reacts = 0

    for i in range(n_alive):
        s = int(alive_by_id[i])
        st_code = inf_state[s]
        aid_u64 = np.uint64(agent_id[s])

        if st_code == INF_ACTIVE:
            vt = viral_load[s]
            at = float(imm_act[s])
            ant = virus_antigen[s]
            nu = float(virus_virulence[s])
            ell = float(virus_latency[s])

            r_mhc, r_mem = _compute_recognition(
                ant, mhc_a[s], mhc_b[s], erv_flags[s], erv_antigen[s], imm_mem, imm_mem_tick, s, tick, vp
            )

            f_e = energy[s] / vp.e_ref_imm
            if f_e < vp.f_e_min:
                f_e = vp.f_e_min
            elif f_e > 1.0:
                f_e = 1.0

            stim = vt / (vt + vp.k_v_act)
            a_next = at + (vp.k_act_mhc * r_mhc + vp.k_act_mem * r_mem) * stim * f_e - vp.delta_act * at
            if a_next < 0.0:
                a_next = 0.0
            elif a_next > 1.0:
                a_next = 1.0

            c_imm = vp.c_base + vp.c_mhc * r_mhc + vp.c_act * a_next + vp.c_mem_direct * r_mem
            c_eff = c_imm * f_e
            g_nu = vp.g_min + (vp.g_max - vp.g_min) * nu
            v_next = vt + (g_nu * (1.0 - vt / vp.v_max) - c_eff) * vt
            if v_next < 0.0:
                v_next = 0.0
            elif v_next > vp.v_max:
                v_next = vp.v_max

            if v_next < vp.v_clear:
                # Clearance -> store antigen in circular immune memory buffer and zero viral slots cleanly
                inf_state[s] = INF_SUSCEPTIBLE
                viral_load[s] = 0.0
                imm_act[s] = np.float32(0.0)
                virus_antigen[s] = np.uint64(0)
                virus_clade_antigen[s] = np.uint64(0)
                virus_virulence[s] = np.float32(0.0)
                virus_latency[s] = np.float32(0.0)
                virus_strain_id[s] = np.int32(0)
                hgt_gene_idx[s] = np.int8(-1)
                hgt_gene_val[s] = np.float32(0.0)
                ptr = int(imm_mem_ptr[s]) & 3
                imm_mem[s, ptr] = ant
                imm_mem_tick[s, ptr] = np.int32(tick)
                imm_mem_ptr[s] = np.uint8((ptr + 1) & 3)
                recoveries += 1
                continue

            # Optional V3 latency entry (ACTIVE -> LATENT) before drain/death if viral load is low
            if vp.latency_enabled and ell > 0.0 and v_next < vp.v_lat_max:
                p_lat = vp.p_enter_lat * ell * (0.5 + 0.5 * r_mhc)
                if p_lat > 1.0:
                    p_lat = 1.0
                if agent_uniform(sim_seed_u64, u_tick, aid_u64, PURPOSE_LAT_ENTER) < p_lat:
                    inf_state[s] = INF_LATENT
                    viral_load[s] = 0.0
                    imm_act[s] = np.float32(0.0)
                    continue

            viral_load[s] = v_next
            imm_act[s] = np.float32(a_next)

            # V2 intra-host mutation at high viral load
            if vp.evolution_enabled and v_next > vp.v_mut_thresh:
                frac = v_next / vp.v_max
                if vp.p_intra_antigen_mut > 0.0:
                    if agent_uniform(sim_seed_u64, u_tick, aid_u64, PURPOSE_INTRA_ANT_TRIG) < (
                        vp.p_intra_antigen_mut * frac
                    ):
                        bit = agent_u64(sim_seed_u64, u_tick, aid_u64, PURPOSE_INTRA_ANT_BIT) & np.uint64(63)
                        virus_antigen[s] = ant ^ (np.uint64(1) << bit)
                if vp.p_intra_vir_mut > 0.0 and vp.sigma_v_vir > 0.0:
                    if agent_uniform(sim_seed_u64, u_tick, aid_u64, PURPOSE_INTRA_VIR_TRIG) < (
                        vp.p_intra_vir_mut * frac
                    ):
                        z = agent_normal(
                            sim_seed_u64, u_tick, aid_u64, PURPOSE_INTRA_VIR_Z1, PURPOSE_INTRA_VIR_Z2
                        )
                        nu = reflect_01(nu + vp.sigma_v_vir * z)
                        virus_virulence[s] = np.float32(nu)
                        g_nu = vp.g_min + (vp.g_max - vp.g_min) * nu

            # CouplingPorts output: energy theft + immune cost + non-linear virulence mortality
            drain = vp.k_rep_drain * g_nu * v_next + vp.k_imm_cost * c_eff
            if drain > 0.0:
                ext_energy_drain[s] += drain

            if v_next > vp.v_symp and vp.k_mort > 0.0 and nu > 0.0:
                rate = vp.k_mort * (nu ** vp.gamma_vir) * (v_next - vp.v_symp)
                if rate > 0.0:
                    h_vir = 1.0 - math.exp(-rate)
                    ext_mort_hazard[s] = compose_hazard_prob(ext_mort_hazard[s], h_vir)

        elif st_code == INF_LATENT and vp.latency_enabled:
            # V3 ERV germline integration
            if vp.erv_enabled and (int(erv_flags[s]) & 1) == 0 and vp.p_erv_integrate > 0.0:
                if agent_uniform(sim_seed_u64, u_tick, aid_u64, PURPOSE_ERV_INT) < vp.p_erv_integrate:
                    erv_antigen[s] = virus_antigen[s]
                    erv_virulence[s] = virus_virulence[s]
                    erv_flags[s] = np.uint8(1)
                    erv_strain_id[s] = virus_strain_id[s]
                    erv_ints += 1

            # Stress / aging reactivation (LATENT -> ACTIVE; never re-enters LATENT on same tick)
            e_max = energy_max_from_gene(genome[s, GENE_STORAGE], e_max_min, e_max_span)
            stressed = (energy[s] < vp.theta_stress * e_max) or (int(age[s]) + 1 >= senescence_age)
            p_react = vp.p_react_stress if stressed else vp.p_react_base
            if p_react > 0.0 and agent_uniform(sim_seed_u64, u_tick, aid_u64, PURPOSE_LAT_REACT) < p_react:
                inf_state[s] = INF_ACTIVE
                viral_load[s] = vp.v_init
                imm_act[s] = np.float32(0.0)

        elif st_code == INF_SUSCEPTIBLE and vp.erv_enabled and int(erv_flags[s]) == 1 and vp.p_erv_react > 0.0:
            # Un-silenced ERV stress reactivation into live exogenous infection
            e_max = energy_max_from_gene(genome[s, GENE_STORAGE], e_max_min, e_max_span)
            if energy[s] < vp.theta_stress * e_max:
                if agent_uniform(sim_seed_u64, u_tick, aid_u64, PURPOSE_ERV_REACT) < vp.p_erv_react:
                    inf_state[s] = INF_ACTIVE
                    viral_load[s] = vp.v_init
                    imm_act[s] = np.float32(0.0)
                    virus_antigen[s] = erv_antigen[s]
                    virus_clade_antigen[s] = erv_antigen[s]
                    virus_virulence[s] = erv_virulence[s]
                    virus_latency[s] = np.float32(vp.init_latency)
                    virus_strain_id[s] = erv_strain_id[s]
                    hgt_gene_idx[s] = np.int8(-1)
                    hgt_gene_val[s] = np.float32(0.0)
                    erv_reacts += 1

    return recoveries, erv_ints, erv_reacts


@nb.njit(fastmath=False, parallel=False, cache=True)
def post_metabolism_virology_kernel(
    died_slot: np.ndarray,
    died_x: np.ndarray,
    died_y: np.ndarray,
    died_count: int,
    alive_by_id: np.ndarray,
    n_alive: int,
    width: int,
    passable: np.ndarray,
    mhc_a: np.ndarray,
    mhc_b: np.ndarray,
    inf_state: np.ndarray,
    viral_load: np.ndarray,
    imm_act: np.ndarray,
    virus_antigen: np.ndarray,
    virus_clade_antigen: np.ndarray,
    virus_virulence: np.ndarray,
    virus_latency: np.ndarray,
    virus_strain_id: np.ndarray,
    imm_mem: np.ndarray,
    imm_mem_tick: np.ndarray,
    imm_mem_ptr: np.ndarray,
    erv_antigen: np.ndarray,
    erv_virulence: np.ndarray,
    erv_flags: np.ndarray,
    erv_strain_id: np.ndarray,
    hgt_gene_idx: np.ndarray,
    hgt_gene_val: np.ndarray,
    env_virion: np.ndarray,
    env_antigen: np.ndarray,
    env_clade_antigen: np.ndarray,
    env_virulence: np.ndarray,
    env_latency: np.ndarray,
    env_strain_id: np.ndarray,
    cell_shed_seq: np.ndarray,
    ext_mate_eligible: np.ndarray,
    sim_seed_u64: np.uint64,
    tick: int,
    vp: VirologyKernelParams,
) -> None:
    """Necro-transmission on Phase 3 deaths, full slot cleanup, and ext_mate_eligible gating."""
    u_tick = np.uint64(tick)
    zero64 = np.uint64(0)
    zero32 = np.float32(0.0)

    if died_count > 0:
        cell_shed_seq[:] = np.int32(0)
        for i in range(died_count):
            s = int(died_slot[i])
            if vp.env_transmission_enabled and inf_state[s] == INF_ACTIVE and vp.q_necro > 0.0:
                dx = int(died_x[i])
                dy = int(died_y[i])
                if passable[dy, dx]:
                    _deposit_env_virion(
                        dy,
                        dx,
                        width,
                        vp.q_necro * viral_load[s],
                        virus_antigen[s],
                        virus_clade_antigen[s],
                        float(virus_virulence[s]),
                        float(virus_latency[s]),
                        int(virus_strain_id[s]),
                        env_virion,
                        env_antigen,
                        env_clade_antigen,
                        env_virulence,
                        env_latency,
                        env_strain_id,
                        cell_shed_seq,
                        GLOBAL_NECRO_RESERVOIR_BASE,
                        vp.v_env_max,
                        sim_seed_u64,
                        u_tick,
                    )
            # Complete cleanup of dead slot before Phase 5 reuse
            mhc_a[s] = zero64
            mhc_b[s] = zero64
            inf_state[s] = INF_SUSCEPTIBLE
            viral_load[s] = 0.0
            imm_act[s] = zero32
            virus_antigen[s] = zero64
            virus_clade_antigen[s] = zero64
            virus_virulence[s] = zero32
            virus_latency[s] = zero32
            virus_strain_id[s] = np.int32(0)
            for m in range(4):
                imm_mem[s, m] = zero64
                imm_mem_tick[s, m] = np.int32(-1)
            imm_mem_ptr[s] = np.uint8(0)
            erv_antigen[s] = zero64
            erv_virulence[s] = zero32
            erv_flags[s] = np.uint8(0)
            erv_strain_id[s] = np.int32(0)
            hgt_gene_idx[s] = np.int8(-1)
            hgt_gene_val[s] = zero32

    for i in range(n_alive):
        s = int(alive_by_id[i])
        if inf_state[s] == INF_ACTIVE and viral_load[s] >= vp.v_mate_block:
            ext_mate_eligible[s] = False


@nb.njit(fastmath=False, parallel=False, cache=True)
def pre_actions_virology_kernel(
    alive_by_id: np.ndarray,
    n_alive: int,
    inf_state: np.ndarray,
    viral_load: np.ndarray,
    ext_harvest_mult: np.ndarray,
    ext_move_cost_mult: np.ndarray,
    vp: VirologyKernelParams,
) -> None:
    """Apply symptomatic foraging slowdown and movement penalty in Phase 5."""
    denom = vp.v_max - vp.v_symp
    if denom <= 0.0:
        return
    inv_denom = 1.0 / denom
    for i in range(n_alive):
        s = int(alive_by_id[i])
        if inf_state[s] == INF_ACTIVE:
            vt = viral_load[s]
            if vt > vp.v_symp:
                u_v = (vt - vp.v_symp) * inv_denom
                if u_v > 1.0:
                    u_v = 1.0
                hm = 1.0 - vp.k_harv * u_v
                if hm < vp.harvest_floor:
                    hm = vp.harvest_floor
                ext_harvest_mult[s] *= hm
                ext_move_cost_mult[s] *= 1.0 + vp.k_move * u_v


@nb.njit(fastmath=False, parallel=False, cache=True)
def post_actions_virology_kernel(
    alive_by_id: np.ndarray,
    n_alive: int,
    agent_id: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    energy: np.ndarray,
    genome: np.ndarray,
    width: int,
    height: int,
    passable: np.ndarray,
    no_corner_cutting: bool,
    cell_head: np.ndarray,
    agent_next: np.ndarray,
    born_slot: np.ndarray,
    born_agent_id: np.ndarray,
    born_parent_a_slot: np.ndarray,
    born_parent_b_slot: np.ndarray,
    born_count: int,
    mhc_a: np.ndarray,
    mhc_b: np.ndarray,
    inf_state: np.ndarray,
    viral_load: np.ndarray,
    imm_act: np.ndarray,
    virus_antigen: np.ndarray,
    virus_clade_antigen: np.ndarray,
    virus_virulence: np.ndarray,
    virus_latency: np.ndarray,
    virus_strain_id: np.ndarray,
    imm_mem: np.ndarray,
    imm_mem_tick: np.ndarray,
    imm_mem_ptr: np.ndarray,
    erv_antigen: np.ndarray,
    erv_virulence: np.ndarray,
    erv_flags: np.ndarray,
    erv_strain_id: np.ndarray,
    hgt_gene_idx: np.ndarray,
    hgt_gene_val: np.ndarray,
    env_virion: np.ndarray,
    env_antigen: np.ndarray,
    env_clade_antigen: np.ndarray,
    env_virulence: np.ndarray,
    env_latency: np.ndarray,
    env_strain_id: np.ndarray,
    # Scratch buffers
    pend_inf_state: np.ndarray,
    pend_antigen: np.ndarray,
    pend_clade_antigen: np.ndarray,
    pend_virulence: np.ndarray,
    pend_latency: np.ndarray,
    pend_strain_id: np.ndarray,
    pend_load: np.ndarray,
    pend_hgt_idx: np.ndarray,
    pend_hgt_val: np.ndarray,
    donor_slots: np.ndarray,
    donor_aids: np.ndarray,
    donor_weights: np.ndarray,
    cell_shed_seq: np.ndarray,
    next_strain_id: int,
    sim_seed_u64: np.uint64,
    tick: int,
    vp: VirologyKernelParams,
) -> tuple[int, int, int]:
    """Synchronous 4-step post-actions kernel (ext-virology-spec v1.1 §2.1D & §2.2-2.3).

    Returns (new_infections, new_vertical_infections, updated_next_strain_id).
    """
    u_tick = np.uint64(tick)
    zero64 = np.uint64(0)
    zero32 = np.float32(0.0)
    new_inf = 0
    new_vert = 0

    # Clear pending flags & scratch values for all alive slots (O(N), zero scratch leak into persistent arrays)
    for i in range(n_alive):
        s = int(alive_by_id[i])
        pend_inf_state[s] = INF_SUSCEPTIBLE
        pend_clade_antigen[s] = zero64
        pend_hgt_idx[s] = np.int8(-1)
        pend_hgt_val[s] = zero32

    # ------------------------------------------------------------------
    # STEP 1: Newborns — MHC inheritance, ERV inheritance, safe HGT, maternal vertical transmission
    # ------------------------------------------------------------------
    for i in range(born_count):
        c = int(born_slot[i])
        pa = int(born_parent_a_slot[i])  # strictly mother m_slot in sexual mode
        pb = int(born_parent_b_slot[i])  # father f_slot, or -1 in asexual mode
        cid_u64 = np.uint64(born_agent_id[i])

        # Clean newborn viral/memory state
        inf_state[c] = INF_SUSCEPTIBLE
        viral_load[c] = 0.0
        imm_act[c] = zero32
        virus_antigen[c] = zero64
        virus_clade_antigen[c] = zero64
        virus_virulence[c] = zero32
        virus_latency[c] = zero32
        virus_strain_id[c] = np.int32(0)
        for m in range(4):
            imm_mem[c, m] = zero64
            imm_mem_tick[c, m] = np.int32(-1)
        imm_mem_ptr[c] = np.uint8(0)
        hgt_gene_idx[c] = np.int8(-1)
        hgt_gene_val[c] = zero32

        # Diploid MHC inheritance
        if pb >= 0:
            pick_a = (agent_u64(sim_seed_u64, u_tick, cid_u64, PURPOSE_INH_MHC_A) & np.uint64(1)) == np.uint64(1)
            pick_b = (agent_u64(sim_seed_u64, u_tick, cid_u64, PURPOSE_INH_MHC_B) & np.uint64(1)) == np.uint64(1)
            ca = mhc_b[pa] if pick_a else mhc_a[pa]
            cb = mhc_b[pb] if pick_b else mhc_a[pb]
        else:
            ca = mhc_a[pa]
            cb = mhc_b[pa]

        if vp.p_mhc_mut > 0.0:
            if agent_uniform(sim_seed_u64, u_tick, cid_u64, PURPOSE_MUT_MHC_A_TRIG) < vp.p_mhc_mut:
                bit = agent_u64(sim_seed_u64, u_tick, cid_u64, PURPOSE_MUT_MHC_A_BIT) & np.uint64(63)
                ca ^= np.uint64(1) << bit
            if agent_uniform(sim_seed_u64, u_tick, cid_u64, PURPOSE_MUT_MHC_B_TRIG) < vp.p_mhc_mut:
                bit = agent_u64(sim_seed_u64, u_tick, cid_u64, PURPOSE_MUT_MHC_B_BIT) & np.uint64(63)
                cb ^= np.uint64(1) << bit
        mhc_a[c] = ca
        mhc_b[c] = cb

        # V3 Mendelian ERV inheritance
        erv_antigen[c] = zero64
        erv_virulence[c] = zero32
        erv_flags[c] = np.uint8(0)
        erv_strain_id[c] = np.int32(0)
        if vp.erv_enabled:
            if pb >= 0:
                m_has = (int(erv_flags[pa]) & 1) != 0
                f_has = (int(erv_flags[pb]) & 1) != 0
                m_pass = m_has and (agent_uniform(sim_seed_u64, u_tick, cid_u64, PURPOSE_ERV_INH_M) < 0.5)
                f_pass = f_has and (agent_uniform(sim_seed_u64, u_tick, cid_u64, PURPOSE_ERV_INH_F) < 0.5)
                src_erv = -1
                if m_pass and f_pass:
                    src_erv = pb if ((agent_u64(sim_seed_u64, u_tick, cid_u64, PURPOSE_ERV_INH_TIE) & np.uint64(1)) == np.uint64(1)) else pa
                elif m_pass:
                    src_erv = pa
                elif f_pass:
                    src_erv = pb
                if src_erv >= 0:
                    erv_antigen[c] = erv_antigen[src_erv]
                    erv_virulence[c] = erv_virulence[src_erv]
                    erv_strain_id[c] = erv_strain_id[src_erv]
                    fl = int(erv_flags[src_erv])
                    if (fl & 2) == 0 and vp.p_erv_silence > 0.0:
                        if agent_uniform(sim_seed_u64, u_tick, cid_u64, PURPOSE_ERV_SIL) < vp.p_erv_silence:
                            fl |= 2
                    erv_flags[c] = np.uint8(fl)
            else:
                if (int(erv_flags[pa]) & 1) != 0:
                    erv_antigen[c] = erv_antigen[pa]
                    erv_virulence[c] = erv_virulence[pa]
                    erv_strain_id[c] = erv_strain_id[pa]
                    fl = int(erv_flags[pa])
                    if (fl & 2) == 0 and vp.p_erv_silence > 0.0:
                        if agent_uniform(sim_seed_u64, u_tick, cid_u64, PURPOSE_ERV_SIL) < vp.p_erv_silence:
                            fl |= 2
                    erv_flags[c] = np.uint8(fl)

        # V3 safe HGT application to newborn genome (4 safe genes only; GENE_STORAGE=1 strictly excluded!)
        if vp.hgt_enabled and vp.p_hgt_apply > 0.0:
            h_idx = int(hgt_gene_idx[pa])
            h_val = float(hgt_gene_val[pa])
            if h_idx < 0 and pb >= 0:
                h_idx = int(hgt_gene_idx[pb])
                h_val = float(hgt_gene_val[pb])
            if h_idx >= 0 and h_idx != GENE_STORAGE:
                if agent_uniform(sim_seed_u64, u_tick, cid_u64, PURPOSE_HGT_APPLY) < vp.p_hgt_apply:
                    genome[c, h_idx] = reflect_01((1.0 - vp.alpha_hgt) * genome[c, h_idx] + vp.alpha_hgt * h_val)

        # Maternal vertical transmission from mother pa (queued in pend_* so newborn never transmits on birth tick)
        if inf_state[pa] == INF_ACTIVE and vp.p_vert > 0.0:
            pv = vp.p_vert * (viral_load[pa] / vp.v_max)
            if pv > 1.0:
                pv = 1.0
            if agent_uniform(sim_seed_u64, u_tick, cid_u64, PURPOSE_VERT_ACT) < pv:
                pend_inf_state[c] = INF_ACTIVE
                pend_antigen[c] = virus_antigen[pa]
                pend_clade_antigen[c] = virus_clade_antigen[pa]
                pend_virulence[c] = virus_virulence[pa]
                pend_latency[c] = virus_latency[pa]
                pend_strain_id[c] = virus_strain_id[pa]
                pend_load[c] = vp.v_init
                pend_hgt_idx[c] = hgt_gene_idx[pa]
                pend_hgt_val[c] = hgt_gene_val[pa]
                new_vert += 1
        elif vp.latency_enabled and inf_state[pa] == INF_LATENT and vp.p_vert_lat > 0.0:
            if agent_uniform(sim_seed_u64, u_tick, cid_u64, PURPOSE_VERT_LAT) < vp.p_vert_lat:
                pend_inf_state[c] = INF_LATENT
                pend_antigen[c] = virus_antigen[pa]
                pend_clade_antigen[c] = virus_clade_antigen[pa]
                pend_virulence[c] = virus_virulence[pa]
                pend_latency[c] = virus_latency[pa]
                pend_strain_id[c] = virus_strain_id[pa]
                pend_load[c] = 0.0
                new_vert += 1

    # ------------------------------------------------------------------
    # STEP 2: Horizontal 1-ring G1 contact + environmental transmission (read-only pre-commit ACTIVE)
    # ------------------------------------------------------------------
    donor_cap = donor_slots.shape[0]
    for i in range(n_alive):
        s = int(alive_by_id[i])
        if pend_inf_state[s] != INF_SUSCEPTIBLE:
            continue
        cur_st = inf_state[s]
        is_susc = cur_st == INF_SUSCEPTIBLE
        is_super = vp.superinfection_enabled and cur_st == INF_ACTIVE
        if not (is_susc or is_super):
            continue

        ax = int(x[s])
        ay = int(y[s])
        aid_s_u64 = np.uint64(agent_id[s])

        # Collect pre-commit ACTIVE donors in current cell + 8 G1-allowed neighbor cells
        n_don = 0
        lam_sum = 0.0
        for step_idx in range(-1, 8):
            if step_idx == -1:
                nx = ax
                ny = ay
                w_dist = 1.0
            else:
                if not is_step_allowed(ax, ay, step_idx, width, height, passable, no_corner_cutting):
                    continue
                nx = ax + int(DX_8[step_idx])
                ny = ay + int(DY_8[step_idx])
                w_dist = vp.w_adj

            d_slot = int(cell_head[ny * width + nx])
            while d_slot >= 0:
                if d_slot != s and inf_state[d_slot] == INF_ACTIVE:
                    if (not is_super) or (virus_antigen[d_slot] != virus_antigen[s]):
                        w_j = vp.beta_contact * w_dist * viral_load[d_slot]
                        if w_j > 0.0 and n_don < donor_cap:
                            donor_slots[n_don] = np.int32(d_slot)
                            donor_aids[n_don] = agent_id[d_slot]
                            donor_weights[n_don] = w_j
                            n_don += 1
                            lam_sum += w_j
                d_slot = int(agent_next[d_slot])

        contact_hit = False
        if n_don > 0 and lam_sum > 0.0:
            p_con = 1.0 - math.exp(-lam_sum)
            if agent_uniform(sim_seed_u64, u_tick, aid_s_u64, PURPOSE_CON_INFECT) < p_con:
                # Insertion sort donors by ascending agent_id -> 100% order-independent of cell_head/order_buf!
                for a_i in range(1, n_don):
                    k_aid = donor_aids[a_i]
                    k_sl = donor_slots[a_i]
                    k_wt = donor_weights[a_i]
                    b_i = a_i - 1
                    while b_i >= 0 and donor_aids[b_i] > k_aid:
                        donor_aids[b_i + 1] = donor_aids[b_i]
                        donor_slots[b_i + 1] = donor_slots[b_i]
                        donor_weights[b_i + 1] = donor_weights[b_i]
                        b_i -= 1
                    donor_aids[b_i + 1] = k_aid
                    donor_slots[b_i + 1] = k_sl
                    donor_weights[b_i + 1] = k_wt

                pick_u = agent_uniform(sim_seed_u64, u_tick, aid_s_u64, PURPOSE_CON_DONOR) * lam_sum
                acc = 0.0
                chosen_d = int(donor_slots[n_don - 1])
                for a_i in range(n_don):
                    acc += donor_weights[a_i]
                    if pick_u < acc:
                        chosen_d = int(donor_slots[a_i])
                        break

                if is_susc:
                    contact_hit = True
                    pend_inf_state[s] = INF_ACTIVE
                    pend_antigen[s] = virus_antigen[chosen_d]
                    pend_clade_antigen[s] = virus_clade_antigen[chosen_d]
                    pend_virulence[s] = virus_virulence[chosen_d]
                    pend_latency[s] = virus_latency[chosen_d]
                    pend_strain_id[s] = virus_strain_id[chosen_d]
                    pend_load[s] = vp.v_init
                    # V3 HGT capture during direct contact transmission (4 safe genes only)
                    if vp.hgt_enabled and vp.p_hgt_capture > 0.0:
                        if agent_uniform(sim_seed_u64, u_tick, aid_s_u64, PURPOSE_HGT_CAP) < vp.p_hgt_capture:
                            g_pick = int(
                                agent_u64(sim_seed_u64, u_tick, aid_s_u64, PURPOSE_HGT_GENE) & np.uint64(3)
                            )
                            g_idx = int(_SAFE_HGT_GENES[g_pick])
                            pend_hgt_idx[s] = np.int8(g_idx)
                            pend_hgt_val[s] = np.float32(genome[chosen_d, g_idx])
                elif is_super and vp.p_superinfect > 0.0:
                    # Compare net growth rate of donor strain vs resident strain on recipient s
                    f_e = energy[s] / vp.e_ref_imm
                    if f_e < vp.f_e_min:
                        f_e = vp.f_e_min
                    elif f_e > 1.0:
                        f_e = 1.0
                    rm_cur, rmem_cur = _compute_recognition(
                        virus_antigen[s],
                        mhc_a[s],
                        mhc_b[s],
                        erv_flags[s],
                        erv_antigen[s],
                        imm_mem,
                        imm_mem_tick,
                        s,
                        tick,
                        vp,
                    )
                    rm_new, rmem_new = _compute_recognition(
                        virus_antigen[chosen_d],
                        mhc_a[s],
                        mhc_b[s],
                        erv_flags[s],
                        erv_antigen[s],
                        imm_mem,
                        imm_mem_tick,
                        s,
                        tick,
                        vp,
                    )
                    net_cur = (
                        vp.g_min
                        + (vp.g_max - vp.g_min) * float(virus_virulence[s])
                        - (vp.c_base + vp.c_mhc * rm_cur + vp.c_mem_direct * rmem_cur) * f_e
                    )
                    net_new = (
                        vp.g_min
                        + (vp.g_max - vp.g_min) * float(virus_virulence[chosen_d])
                        - (vp.c_base + vp.c_mhc * rm_new + vp.c_mem_direct * rmem_new) * f_e
                    )
                    if net_new > net_cur:
                        if agent_uniform(sim_seed_u64, u_tick, aid_s_u64, PURPOSE_SUPER_TRIG) < vp.p_superinfect:
                            mask = agent_u64(sim_seed_u64, u_tick, aid_s_u64, PURPOSE_SUPER_MASK)
                            reassort_ant = (virus_antigen[s] & mask) | (virus_antigen[chosen_d] & (~mask))
                            pend_inf_state[s] = np.uint8(3)  # sentinel for reassortment commit
                            pend_antigen[s] = reassort_ant
                            pend_clade_antigen[s] = reassort_ant
                            pend_virulence[s] = np.float32(
                                0.5 * (float(virus_virulence[s]) + float(virus_virulence[chosen_d]))
                            )
                            pend_latency[s] = np.float32(
                                0.5 * (float(virus_latency[s]) + float(virus_latency[chosen_d]))
                            )
                            pend_strain_id[s] = np.int32(-1)  # force new strain_id on commit
                            pend_load[s] = viral_load[s] if viral_load[s] > vp.v_init else vp.v_init

        # Environmental transmission (only for SUSCEPTIBLE if contact did not hit)
        if is_susc and (not contact_hit) and vp.env_transmission_enabled and vp.beta_env > 0.0:
            ev_conc = env_virion[ay, ax]
            if ev_conc > 0.0:
                p_env = 1.0 - math.exp(-vp.beta_env * ev_conc)
                if agent_uniform(sim_seed_u64, u_tick, aid_s_u64, PURPOSE_ENV_INFECT) < p_env:
                    pend_inf_state[s] = INF_ACTIVE
                    pend_antigen[s] = env_antigen[ay, ax]
                    pend_clade_antigen[s] = env_clade_antigen[ay, ax]
                    pend_virulence[s] = env_virulence[ay, ax]
                    pend_latency[s] = env_latency[ay, ax]
                    pend_strain_id[s] = env_strain_id[ay, ax]
                    pend_load[s] = vp.v_init

    # ------------------------------------------------------------------
    # STEP 3: Live shedding of pre-commit ACTIVE hosts strictly in alive_by_id order
    # ------------------------------------------------------------------
    if vp.env_transmission_enabled and vp.q_shed > 0.0:
        cell_shed_seq[:] = np.int32(0)
        for i in range(n_alive):
            s = int(alive_by_id[i])
            if inf_state[s] == INF_ACTIVE:
                ax = int(x[s])
                ay = int(y[s])
                if passable[ay, ax]:
                    _deposit_env_virion(
                        ay,
                        ax,
                        width,
                        vp.q_shed * viral_load[s],
                        virus_antigen[s],
                        virus_clade_antigen[s],
                        float(virus_virulence[s]),
                        float(virus_latency[s]),
                        int(virus_strain_id[s]),
                        env_virion,
                        env_antigen,
                        env_clade_antigen,
                        env_virulence,
                        env_latency,
                        env_strain_id,
                        cell_shed_seq,
                        GLOBAL_SHED_RESERVOIR_BASE,
                        vp.v_env_max,
                        sim_seed_u64,
                        u_tick,
                    )

    # ------------------------------------------------------------------
    # STEP 4: Synchronous commit of pend_* -> arrays strictly in alive_by_id order (+ V2/V3 mutations)
    # ------------------------------------------------------------------
    for i in range(n_alive):
        s = int(alive_by_id[i])
        pst = pend_inf_state[s]
        if pst == INF_SUSCEPTIBLE:
            continue
        aid_u64 = np.uint64(agent_id[s])
        ant = pend_antigen[s]
        clade_ant = pend_clade_antigen[s]
        nu = float(pend_virulence[s])
        ell = float(pend_latency[s])
        sid = int(pend_strain_id[s])
        is_reassort = pst == np.uint8(3)

        if is_reassort:
            sid = next_strain_id
            next_strain_id += 1
            inf_state[s] = INF_ACTIVE
            viral_load[s] = pend_load[s]
            imm_act[s] = np.float32(0.5 * float(imm_act[s]))
            virus_antigen[s] = ant
            virus_clade_antigen[s] = ant
            virus_virulence[s] = np.float32(nu)
            virus_latency[s] = np.float32(ell)
            virus_strain_id[s] = np.int32(sid)
            new_inf += 1
            continue

        # V2/V3 transmission mutations (only when evolution_enabled)
        if vp.evolution_enabled:
            ant_mutated = False
            if vp.p_v_antigen_mut > 0.0:
                if agent_uniform(sim_seed_u64, u_tick, aid_u64, PURPOSE_TX_ANT_TRIG) < vp.p_v_antigen_mut:
                    bit = agent_u64(sim_seed_u64, u_tick, aid_u64, PURPOSE_TX_ANT_BIT) & np.uint64(63)
                    ant ^= np.uint64(1) << bit
                    ant_mutated = True
            if vp.p_v_vir_mut > 0.0 and vp.sigma_v_vir > 0.0:
                if agent_uniform(sim_seed_u64, u_tick, aid_u64, PURPOSE_TX_VIR_TRIG) < vp.p_v_vir_mut:
                    z = agent_normal(sim_seed_u64, u_tick, aid_u64, PURPOSE_TX_VIR_Z1, PURPOSE_TX_VIR_Z2)
                    nu = reflect_01(nu + vp.sigma_v_vir * z)
            if vp.latency_enabled and vp.p_v_lat_mut > 0.0 and vp.sigma_v_lat > 0.0:
                if agent_uniform(sim_seed_u64, u_tick, aid_u64, PURPOSE_TX_LAT_TRIG) < vp.p_v_lat_mut:
                    z = agent_normal(sim_seed_u64, u_tick, aid_u64, PURPOSE_TX_LAT_Z1, PURPOSE_TX_LAT_Z2)
                    ell = reflect_01(ell + vp.sigma_v_lat * z)
            if ant_mutated:
                if popcount64(ant ^ clade_ant) >= vp.strain_split_hamming:
                    sid = next_strain_id
                    next_strain_id += 1
                    clade_ant = ant

        inf_state[s] = pst
        viral_load[s] = pend_load[s]
        imm_act[s] = zero32
        virus_antigen[s] = ant
        virus_clade_antigen[s] = clade_ant
        virus_virulence[s] = np.float32(nu)
        virus_latency[s] = np.float32(ell)
        virus_strain_id[s] = np.int32(sid)
        hgt_idx = pend_hgt_idx[s]
        hgt_gene_idx[s] = hgt_idx
        hgt_gene_val[s] = pend_hgt_val[s] if hgt_idx >= 0 else zero32
        new_inf += 1

    return new_inf, new_vert, next_strain_id


@nb.njit(fastmath=False, parallel=False, cache=True)
def collect_virology_metrics_kernel(
    alive_by_id: np.ndarray,
    n_alive: int,
    mhc_a: np.ndarray,
    mhc_b: np.ndarray,
    inf_state: np.ndarray,
    viral_load: np.ndarray,
    virus_antigen: np.ndarray,
    virus_virulence: np.ndarray,
    virus_latency: np.ndarray,
    erv_flags: np.ndarray,
    env_virion: np.ndarray,
) -> tuple[int, int, int, float, float, float, float, float, int, float, float]:
    """Single-pass @njit metrics (ext-virology-spec v1.1 §3.3), including stratified antigen_div without PRNG."""
    h, w = env_virion.shape
    env_tot = 0.0
    env_pos = 0
    for yy in range(h):
        for xx in range(w):
            v = env_virion[yy, xx]
            if v > 0.0:
                env_tot += v
                env_pos += 1

    if n_alive == 0:
        return 0, 0, 0, 0.0, 0.0, 0.0, 0.0, env_tot, env_pos, 0.0, 0.0

    n_active = 0
    n_latent = 0
    n_erv = 0
    n_mhc_het = 0
    sum_load = 0.0
    sum_vir = 0.0
    sum_lat = 0.0

    active_slots = np.empty(n_alive, dtype=np.int32)

    for i in range(n_alive):
        s = int(alive_by_id[i])
        if mhc_a[s] != mhc_b[s]:
            n_mhc_het += 1
        if (int(erv_flags[s]) & 1) != 0:
            n_erv += 1
        st = inf_state[s]
        if st == INF_ACTIVE:
            active_slots[n_active] = np.int32(s)
            n_active += 1
            sum_load += viral_load[s]
            sum_vir += float(virus_virulence[s])
            sum_lat += float(virus_latency[s])
        elif st == INF_LATENT:
            n_latent += 1
            sum_lat += float(virus_latency[s])

    prevalence = float(n_active) / float(n_alive)
    mean_load = sum_load / float(n_active) if n_active > 0 else 0.0
    mean_vir = sum_vir / float(n_active) if n_active > 0 else 0.0
    n_vir_all = n_active + n_latent
    mean_lat = sum_lat / float(n_vir_all) if n_vir_all > 0 else 0.0
    mhc_het_frac = float(n_mhc_het) / float(n_alive)

    # Deterministic stratified sample of up to 64 ACTIVE carriers for pairwise Hamming diversity (zero PRNG)
    antigen_div = 0.0
    if n_active >= 2:
        m_samp = n_active if n_active <= 64 else 64
        samp = np.empty(m_samp, dtype=np.uint64)
        for j in range(m_samp):
            idx = (j * n_active) // m_samp
            samp[j] = virus_antigen[int(active_slots[idx])]
        dist_sum = 0
        n_pairs = 0
        for a_i in range(m_samp):
            aa = samp[a_i]
            for b_i in range(a_i + 1, m_samp):
                dist_sum += popcount64(aa ^ samp[b_i])
                n_pairs += 1
        antigen_div = float(dist_sum) / float(n_pairs)

    return (
        n_active,
        n_latent,
        n_erv,
        prevalence,
        mean_load,
        mean_vir,
        mean_lat,
        env_tot,
        env_pos,
        mhc_het_frac,
        antigen_div,
    )
