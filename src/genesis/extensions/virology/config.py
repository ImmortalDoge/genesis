"""Configuration dataclass and Numba KernelParams for virology extension (ext_id = 1, V1-V3)."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from genesis.config import SimConfig


@dataclass
class VirologyConfig:
    """Numerically calibrated parameters for Genesis virology extension (ext-virology-spec v1.1 §3.1)."""

    # --- V1: base replicator cycle, MHC, adaptive imm_act, memory, transmission ---
    init_mhc_alleles: int = 16
    p_mhc_mut: float = 0.002
    init_infected: int = 0
    init_virulence: float = 0.45
    init_latency: float = 0.0
    v_max: float = 1.0
    v_init: float = 0.10
    v_clear: float = 0.02
    v_symp: float = 0.22
    v_mate_block: float = 0.50
    g_min: float = 0.14
    g_max: float = 0.58
    c_base: float = 0.04
    c_mhc: float = 0.10
    c_act: float = 0.62
    c_mem_direct: float = 0.22
    k_act_mhc: float = 0.085
    k_act_mem: float = 0.45
    k_v_act: float = 0.05
    delta_act: float = 0.006
    d0_mhc: float = 28.0
    beta_mhc: float = 0.35
    d0_mem: float = 4.0
    beta_mem: float = 1.10
    lambda_imm: float = 0.0025
    e_ref_imm: float = 12.0
    f_e_min: float = 0.25
    k_rep_drain: float = 0.35
    k_imm_cost: float = 0.16
    k_mort: float = 0.45
    gamma_vir: float = 2.4
    k_harv: float = 0.45
    harvest_floor: float = 0.35
    k_move: float = 0.60
    beta_contact: float = 0.32
    w_adj: float = 0.35
    p_vert: float = 0.45
    p_vert_lat: float = 0.20
    env_transmission_enabled: bool = True
    beta_env: float = 0.22
    q_shed: float = 0.12
    q_necro: float = 0.65
    v_env_max: float = 3.0
    delta_env_base: float = 0.22
    delta_env_min: float = 0.05
    delta_t_season: float = 6.0
    alpha_t_decay: float = 0.04
    t_ref_decay: float = 15.0
    alpha_m_decay: float = 0.60
    # --- V2: strain coevolution ---
    evolution_enabled: bool = True
    p_v_antigen_mut: float = 0.14
    p_v_vir_mut: float = 0.08
    sigma_v_vir: float = 0.05
    p_intra_antigen_mut: float = 0.005
    p_intra_vir_mut: float = 0.003
    v_mut_thresh: float = 0.45
    strain_split_hamming: int = 4
    superinfection_enabled: bool = False
    p_superinfect: float = 0.05
    # --- V3: latency, ERV, and safe HGT ---
    latency_enabled: bool = False
    v_lat_max: float = 0.35
    p_enter_lat: float = 0.12
    theta_stress: float = 0.30
    p_react_stress: float = 0.15
    p_react_base: float = 0.004
    p_v_lat_mut: float = 0.08
    sigma_v_lat: float = 0.05
    erv_enabled: bool = False
    p_erv_integrate: float = 0.008
    p_erv_silence: float = 0.15
    p_erv_react: float = 0.005
    hgt_enabled: bool = False
    p_hgt_capture: float = 0.01
    p_hgt_apply: float = 0.10
    alpha_hgt: float = 0.25

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VirologyConfig:
        allowed = {f.name for f in fields(cls)}
        unknown = sorted(set(raw.keys()) - allowed)
        if unknown:
            raise ValueError(f"Unknown configuration key(s) in extensions.virology: {unknown}")
        cfg = cls(**raw)
        cfg.validate_self()
        return cfg

    def validate_self(self) -> None:
        for bname in (
            "env_transmission_enabled",
            "evolution_enabled",
            "superinfection_enabled",
            "latency_enabled",
            "erv_enabled",
            "hgt_enabled",
        ):
            if not isinstance(getattr(self, bname), bool):
                raise ValueError(f"virology.{bname} must be bool.")
        if self.erv_enabled and not self.latency_enabled:
            raise ValueError("virology.erv_enabled=True requires latency_enabled=True.")

        for iname in ("init_mhc_alleles", "init_infected", "strain_split_hamming"):
            raw_i = getattr(self, iname)
            if isinstance(raw_i, bool) or not isinstance(raw_i, int):
                raise ValueError(f"virology.{iname} must be an integer, got {raw_i!r}.")
        if self.init_mhc_alleles < 0:
            raise ValueError("virology.init_mhc_alleles must be >= 0.")
        if self.init_infected < 0:
            raise ValueError("virology.init_infected must be >= 0.")
        if self.strain_split_hamming < 1 or self.strain_split_hamming > 64:
            raise ValueError("virology.strain_split_hamming must be in [1, 64].")

        # Validate finiteness on all float fields before range checks
        for f in fields(self):
            if f.name in (
                "env_transmission_enabled",
                "evolution_enabled",
                "superinfection_enabled",
                "latency_enabled",
                "erv_enabled",
                "hgt_enabled",
                "init_mhc_alleles",
                "init_infected",
                "strain_split_hamming",
            ):
                continue
            raw_v = getattr(self, f.name)
            if isinstance(raw_v, bool):
                raise ValueError(f"virology.{f.name} cannot be bool.")
            if not math.isfinite(float(raw_v)):
                raise ValueError(f"virology.{f.name} must be finite, got {raw_v!r}.")

        if not (0.0 < self.v_clear < self.v_init <= self.v_max):
            raise ValueError("virology requires 0 < v_clear < v_init <= v_max.")
        if not (0.0 <= self.v_symp < self.v_max):
            raise ValueError("virology requires 0 <= v_symp < v_max.")
        if not (0.0 <= self.v_mate_block <= self.v_max * 2.0):
            raise ValueError("virology.v_mate_block must be in [0, 2 * v_max].")
        if not (0.0 <= self.g_min <= self.g_max):
            raise ValueError("virology requires 0 <= g_min <= g_max.")
        if self.e_ref_imm <= 0.0 or self.k_v_act <= 0.0 or self.v_env_max <= 0.0:
            raise ValueError("virology.e_ref_imm, k_v_act, v_env_max must be > 0.")
        if not (0.0 < self.harvest_floor <= 1.0):
            raise ValueError("virology.harvest_floor must be in (0, 1].")
        if not (0.0 <= self.f_e_min <= 1.0):
            raise ValueError("virology.f_e_min must be in [0, 1].")
        for pname in (
            "p_mhc_mut",
            "init_virulence",
            "init_latency",
            "delta_act",
            "p_vert",
            "p_vert_lat",
            "delta_env_base",
            "delta_env_min",
            "p_v_antigen_mut",
            "p_v_vir_mut",
            "p_intra_antigen_mut",
            "p_intra_vir_mut",
            "p_superinfect",
            "p_enter_lat",
            "theta_stress",
            "p_react_stress",
            "p_react_base",
            "p_v_lat_mut",
            "p_erv_integrate",
            "p_erv_silence",
            "p_erv_react",
            "p_hgt_capture",
            "p_hgt_apply",
            "alpha_hgt",
        ):
            v = float(getattr(self, pname))
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"virology.{pname} must be in [0, 1], got {v!r}.")
        for nn in (
            "c_base",
            "c_mhc",
            "c_act",
            "c_mem_direct",
            "k_act_mhc",
            "k_act_mem",
            "d0_mhc",
            "beta_mhc",
            "d0_mem",
            "beta_mem",
            "lambda_imm",
            "k_rep_drain",
            "k_imm_cost",
            "k_mort",
            "gamma_vir",
            "k_harv",
            "k_move",
            "beta_contact",
            "w_adj",
            "beta_env",
            "q_shed",
            "q_necro",
            "alpha_t_decay",
            "alpha_m_decay",
            "sigma_v_vir",
            "v_mut_thresh",
            "v_lat_max",
            "sigma_v_lat",
        ):
            v = float(getattr(self, nn))
            if v < 0.0:
                raise ValueError(f"virology.{nn} must be >= 0, got {v!r}.")

    def validate_against_sim(self, sim_cfg: SimConfig) -> None:
        self.validate_self()

    def to_kernel_params(self) -> VirologyKernelParams:
        cached = getattr(self, "_cached_kernel_params", None)
        if cached is None:
            cached = build_virology_params(self)
            object.__setattr__(self, "_cached_kernel_params", cached)
        return cached


class VirologyKernelParams(NamedTuple):
    """Packed scalar parameters passed into @njit virology kernels."""

    init_mhc_alleles: int
    p_mhc_mut: float
    init_virulence: float
    init_latency: float
    v_max: float
    v_init: float
    v_clear: float
    v_symp: float
    v_mate_block: float
    g_min: float
    g_max: float
    c_base: float
    c_mhc: float
    c_act: float
    c_mem_direct: float
    k_act_mhc: float
    k_act_mem: float
    k_v_act: float
    delta_act: float
    d0_mhc: float
    beta_mhc: float
    d0_mem: float
    beta_mem: float
    lambda_imm: float
    e_ref_imm: float
    f_e_min: float
    k_rep_drain: float
    k_imm_cost: float
    k_mort: float
    gamma_vir: float
    k_harv: float
    harvest_floor: float
    k_move: float
    beta_contact: float
    w_adj: float
    p_vert: float
    p_vert_lat: float
    env_transmission_enabled: bool
    beta_env: float
    q_shed: float
    q_necro: float
    v_env_max: float
    delta_env_base: float
    delta_env_min: float
    delta_t_season: float
    alpha_t_decay: float
    t_ref_decay: float
    alpha_m_decay: float
    evolution_enabled: bool
    p_v_antigen_mut: float
    p_v_vir_mut: float
    sigma_v_vir: float
    p_intra_antigen_mut: float
    p_intra_vir_mut: float
    v_mut_thresh: float
    strain_split_hamming: int
    superinfection_enabled: bool
    p_superinfect: float
    latency_enabled: bool
    v_lat_max: float
    p_enter_lat: float
    theta_stress: float
    p_react_stress: float
    p_react_base: float
    p_v_lat_mut: float
    sigma_v_lat: float
    erv_enabled: bool
    p_erv_integrate: float
    p_erv_silence: float
    p_erv_react: float
    hgt_enabled: bool
    p_hgt_capture: float
    p_hgt_apply: float
    alpha_hgt: float


def build_virology_params(cfg: VirologyConfig) -> VirologyKernelParams:
    return VirologyKernelParams(
        init_mhc_alleles=int(cfg.init_mhc_alleles),
        p_mhc_mut=float(cfg.p_mhc_mut),
        init_virulence=float(cfg.init_virulence),
        init_latency=float(cfg.init_latency),
        v_max=float(cfg.v_max),
        v_init=float(cfg.v_init),
        v_clear=float(cfg.v_clear),
        v_symp=float(cfg.v_symp),
        v_mate_block=float(cfg.v_mate_block),
        g_min=float(cfg.g_min),
        g_max=float(cfg.g_max),
        c_base=float(cfg.c_base),
        c_mhc=float(cfg.c_mhc),
        c_act=float(cfg.c_act),
        c_mem_direct=float(cfg.c_mem_direct),
        k_act_mhc=float(cfg.k_act_mhc),
        k_act_mem=float(cfg.k_act_mem),
        k_v_act=float(cfg.k_v_act),
        delta_act=float(cfg.delta_act),
        d0_mhc=float(cfg.d0_mhc),
        beta_mhc=float(cfg.beta_mhc),
        d0_mem=float(cfg.d0_mem),
        beta_mem=float(cfg.beta_mem),
        lambda_imm=float(cfg.lambda_imm),
        e_ref_imm=float(cfg.e_ref_imm),
        f_e_min=float(cfg.f_e_min),
        k_rep_drain=float(cfg.k_rep_drain),
        k_imm_cost=float(cfg.k_imm_cost),
        k_mort=float(cfg.k_mort),
        gamma_vir=float(cfg.gamma_vir),
        k_harv=float(cfg.k_harv),
        harvest_floor=float(cfg.harvest_floor),
        k_move=float(cfg.k_move),
        beta_contact=float(cfg.beta_contact),
        w_adj=float(cfg.w_adj),
        p_vert=float(cfg.p_vert),
        p_vert_lat=float(cfg.p_vert_lat),
        env_transmission_enabled=bool(cfg.env_transmission_enabled),
        beta_env=float(cfg.beta_env),
        q_shed=float(cfg.q_shed),
        q_necro=float(cfg.q_necro),
        v_env_max=float(cfg.v_env_max),
        delta_env_base=float(cfg.delta_env_base),
        delta_env_min=float(cfg.delta_env_min),
        delta_t_season=float(cfg.delta_t_season),
        alpha_t_decay=float(cfg.alpha_t_decay),
        t_ref_decay=float(cfg.t_ref_decay),
        alpha_m_decay=float(cfg.alpha_m_decay),
        evolution_enabled=bool(cfg.evolution_enabled),
        p_v_antigen_mut=float(cfg.p_v_antigen_mut),
        p_v_vir_mut=float(cfg.p_v_vir_mut),
        sigma_v_vir=float(cfg.sigma_v_vir),
        p_intra_antigen_mut=float(cfg.p_intra_antigen_mut),
        p_intra_vir_mut=float(cfg.p_intra_vir_mut),
        v_mut_thresh=float(cfg.v_mut_thresh),
        strain_split_hamming=int(cfg.strain_split_hamming),
        superinfection_enabled=bool(cfg.superinfection_enabled),
        p_superinfect=float(cfg.p_superinfect),
        latency_enabled=bool(cfg.latency_enabled),
        v_lat_max=float(cfg.v_lat_max),
        p_enter_lat=float(cfg.p_enter_lat),
        theta_stress=float(cfg.theta_stress),
        p_react_stress=float(cfg.p_react_stress),
        p_react_base=float(cfg.p_react_base),
        p_v_lat_mut=float(cfg.p_v_lat_mut),
        sigma_v_lat=float(cfg.sigma_v_lat),
        erv_enabled=bool(cfg.erv_enabled),
        p_erv_integrate=float(cfg.p_erv_integrate),
        p_erv_silence=float(cfg.p_erv_silence),
        p_erv_react=float(cfg.p_erv_react),
        hgt_enabled=bool(cfg.hgt_enabled),
        p_hgt_capture=float(cfg.p_hgt_capture),
        p_hgt_apply=float(cfg.p_hgt_apply),
        alpha_hgt=float(cfg.alpha_hgt),
    )
