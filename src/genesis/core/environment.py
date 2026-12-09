"""Environment tick update: seasonality, spatial climate TPC+moisture (D-lite), cap_clip_loss, and logistic regeneration."""

from __future__ import annotations

import math

import numba as nb
import numpy as np

_TWO_PI = 2.0 * math.pi

CLIMATE_MODE_TPC_MOISTURE = 0
CLIMATE_MODE_TPC = 1
CLIMATE_MODE_UNIFORM_ASYMMETRIC = 2

CLIMATE_MODE_TO_CODE: dict[str, int] = {
    "tpc_moisture": CLIMATE_MODE_TPC_MOISTURE,
    "tpc": CLIMATE_MODE_TPC,
    "uniform_asymmetric": CLIMATE_MODE_UNIFORM_ASYMMETRIC,
}


@nb.njit(fastmath=False, parallel=False, cache=True)
def _phi_tpc(temp: float, t_opt: float, sigma_cold: float, sigma_warm: float) -> float:
    diff = temp - t_opt
    sigma = sigma_cold if diff <= 0.0 else sigma_warm
    return math.exp(-0.5 * (diff / sigma) ** 2)


@nb.njit(fastmath=False, parallel=False, cache=True)
def compute_climate_multipliers_kernel(
    temperature_base: np.ndarray,
    moisture: np.ndarray,
    passable: np.ndarray,
    delta_t_map: np.ndarray,
    delta_m_map: np.ndarray,
    mode_code: int,
    t_opt: float,
    sigma_cold: float,
    sigma_warm: float,
    phi_floor: float,
    m_min: float,
    m_max: float,
    beta_w: float,
    kappa_vpd: float,
    kappa_m: float,
    alpha_r: float,
    alpha_k: float,
    k_warm: float,
    k_cold: float,
    out_m_r: np.ndarray,
    out_m_k: np.ndarray,
) -> None:
    """Compute per-cell climate multipliers (m_r_climate, m_k_climate) deterministically in-place.

    Modes:
      0 (`tpc_moisture`, D-lite default): asymmetric TPC + moisture growth limit + VPD heat aridification + delta_m.
      1 (`tpc`): pure asymmetric spatial TPC.
      2 (`uniform_asymmetric`): spatially uniform asymmetric penalty + optional delta_m.
    Guarantees exact identity (1.0, 1.0) whenever delta_t == 0 and delta_m == 0.
    """
    h, w = temperature_base.shape
    for y in range(h):
        for x in range(w):
            if not passable[y, x]:
                out_m_r[y, x] = 1.0
                out_m_k[y, x] = 1.0
                continue

            dt = delta_t_map[y, x]
            dm = delta_m_map[y, x]
            if dt == 0.0 and dm == 0.0:
                out_m_r[y, x] = 1.0
                out_m_k[y, x] = 1.0
                continue

            if mode_code == CLIMATE_MODE_UNIFORM_ASYMMETRIC:
                if dt > 0.0:
                    m_base = math.exp(-k_warm * dt)
                else:
                    m_base = math.exp(-k_cold * (-dt))
                m_moist = math.exp(kappa_m * dm) if dm != 0.0 else 1.0
                m_clim = m_base * m_moist
            else:
                if dt == 0.0:
                    m_tpc = 1.0
                else:
                    t_b = temperature_base[y, x]
                    phi_b = _phi_tpc(t_b, t_opt, sigma_cold, sigma_warm)
                    phi_c = _phi_tpc(t_b + dt, t_opt, sigma_cold, sigma_warm)
                    denom = phi_b if phi_b > phi_floor else phi_floor
                    m_tpc = phi_c / denom

                if mode_code == CLIMATE_MODE_TPC:
                    m_clim = m_tpc
                else:
                    # D-lite (`tpc_moisture`)
                    m_eff = moisture[y, x] + dm
                    if m_eff < 0.0:
                        m_eff = 0.0
                    elif m_eff > 1.0:
                        m_eff = 1.0

                    if m_tpc > 1.0:
                        w_lim = (m_eff**beta_w) if beta_w > 0.0 else 1.0
                        m_lim = 1.0 + (m_tpc - 1.0) * w_lim
                    else:
                        m_lim = m_tpc

                    m_vpd = (
                        math.exp(-kappa_vpd * dt * (1.0 - m_eff))
                        if (dt > 0.0 and kappa_vpd > 0.0)
                        else 1.0
                    )
                    m_moist = math.exp(kappa_m * dm) if (dm != 0.0 and kappa_m > 0.0) else 1.0
                    m_clim = m_lim * m_vpd * m_moist

            if m_clim < m_min:
                m_clim = m_min
            elif m_clim > m_max:
                m_clim = m_max

            out_m_r[y, x] = m_clim**alpha_r
            out_m_k[y, x] = m_clim**alpha_k


@nb.njit(fastmath=False, parallel=False, cache=True)
def step_environment_kernel(
    food: np.ndarray,
    k_base: np.ndarray,
    r_base: np.ndarray,
    passable: np.ndarray,
    m_r_map: np.ndarray,
    m_k_map: np.ndarray,
    k_eff: np.ndarray,
    r_eff: np.ndarray,
    tick: int,
    amplitude: float,
    period: int,
    s_min: float,
    epsilon: float,
) -> tuple[float, float]:
    """Update k_eff, r_eff, cap_clip_loss, and logistic food regeneration in-place.

    Returns (regen_total, cap_clip_loss_total).
    """
    h, w = food.shape
    s_t = 1.0 + amplitude * math.sin(_TWO_PI * tick / period)
    if s_t < s_min:
        s_t = s_min

    regen_total = 0.0
    cap_clip_total = 0.0

    for y in range(h):
        for x in range(w):
            if not passable[y, x]:
                k_eff[y, x] = 0.0
                r_eff[y, x] = 0.0
                if food[y, x] > 0.0:
                    cap_clip_total += food[y, x]
                    food[y, x] = 0.0
                continue

            ke = k_base[y, x] * m_k_map[y, x]
            if ke < 0.0:
                ke = 0.0
            re = r_base[y, x] * s_t * m_r_map[y, x]
            if re < 0.0:
                re = 0.0

            k_eff[y, x] = ke
            r_eff[y, x] = re

            f = food[y, x]
            if f > ke:
                cap_clip_total += f - ke
                f = ke

            if ke > 0.0:
                growth = re * (f + epsilon) * (1.0 - f / ke)
                if growth < 0.0:
                    growth = 0.0
                new_f = f + growth
                if new_f > ke:
                    new_f = ke
                regen_total += new_f - f
                food[y, x] = new_f
            else:
                food[y, x] = 0.0

    return regen_total, cap_clip_total
