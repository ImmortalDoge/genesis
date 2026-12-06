"""Environment tick update: seasonality, cap_clip_loss, and logistic regeneration with epsilon."""

from __future__ import annotations

import math

import numba as nb
import numpy as np

_TWO_PI = 2.0 * math.pi


@nb.njit(fastmath=False, parallel=False)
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
