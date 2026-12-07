"""Multi-layer deterministic procedural world generator (Epoch 1 v0.1b).

Layers:
  1. Elevation: 2D gradient Perlin fBm + domain warping + quantile normalization
     (supports `natural` and `isolated_island` archetypes).
  2. Base temperature: latitudinal gradient - lapse rate + local noise.
  3. Orographic rain shadow + Priority-Flood / D8 river tracing + river moisture buffer.
  4. 7-biome deterministic classification (`water`, `barrier`, `river_oasis`,
     `highlands`, `arid`, `forest_fertile`, `plains`).
"""

from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt

from genesis.config import ProceduralMapConfig
from genesis.worldgen.biomes import (
    BIOME_ARID,
    BIOME_BARRIER,
    BIOME_FOREST_FERTILE,
    BIOME_HIGHLANDS,
    BIOME_PLAINS,
    BIOME_RIVER_OASIS,
    BIOME_WATER,
)

# 8 unit gradient vectors for 2D Perlin noise
_GRAD_X = np.array([1.0, -1.0, 0.0, 0.0, 0.70710678, -0.70710678, 0.70710678, -0.70710678], dtype=np.float64)
_GRAD_Y = np.array([0.0, 0.0, 1.0, -1.0, 0.70710678, 0.70710678, -0.70710678, -0.70710678], dtype=np.float64)

_D8_DY = (-1, -1, 0, 1, 1, 1, 0, -1)
_D8_DX = (0, 1, 1, 1, 0, -1, -1, -1)


def _make_perm(rng: np.random.Generator) -> np.ndarray:
    p = rng.permutation(256).astype(np.int32)
    return np.concatenate([p, p])


def _perlin_2d(xs: np.ndarray, ys: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Vectorized 2D gradient Perlin noise in approximately [-1, 1]."""
    xi = np.floor(xs).astype(np.int32)
    yi = np.floor(ys).astype(np.int32)
    xf = xs - xi
    yf = ys - yi

    xi = xi & 255
    yi = yi & 255

    # Quintic smoothstep
    u = xf * xf * xf * (xf * (xf * 6.0 - 15.0) + 10.0)
    v = yf * yf * yf * (yf * (yf * 6.0 - 15.0) + 10.0)

    aa = perm[perm[xi] + yi] & 7
    ab = perm[perm[xi] + yi + 1] & 7
    ba = perm[perm[xi + 1] + yi] & 7
    bb = perm[perm[xi + 1] + yi + 1] & 7

    g_aa = _GRAD_X[aa] * xf + _GRAD_Y[aa] * yf
    g_ba = _GRAD_X[ba] * (xf - 1.0) + _GRAD_Y[ba] * yf
    g_ab = _GRAD_X[ab] * xf + _GRAD_Y[ab] * (yf - 1.0)
    g_bb = _GRAD_X[bb] * (xf - 1.0) + _GRAD_Y[bb] * (yf - 1.0)

    x1 = g_aa + u * (g_ba - g_aa)
    x2 = g_ab + u * (g_bb - g_ab)
    return x1 + v * (x2 - x1)


def generate_fbm_2d(
    xs: np.ndarray,
    ys: np.ndarray,
    rng: np.random.Generator,
    octaves: int = 4,
    base_scale: float = 24.0,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
) -> np.ndarray:
    """Generate multi-octave normalized 2D Perlin fBm field."""
    total = np.zeros_like(xs, dtype=np.float64)
    amp = 1.0
    freq = 1.0 / base_scale
    amp_sum = 0.0
    for _ in range(octaves):
        perm = _make_perm(rng)
        ox = float(rng.uniform(0.0, 256.0))
        oy = float(rng.uniform(0.0, 256.0))
        total += amp * _perlin_2d(xs * freq + ox, ys * freq + oy, perm)
        amp_sum += amp
        amp *= persistence
        freq *= lacunarity
    return total / amp_sum


def _quantile_normalize(field: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Map values deterministically into [0, 1] by rank (uniform quantile distribution)."""
    out = np.zeros_like(field, dtype=np.float64)
    if mask is None:
        flat = field.ravel()
        n = flat.size
        if n <= 1:
            return out
        order = np.argsort(flat, kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.linspace(0.0, 1.0, n, dtype=np.float64)
        return ranks.reshape(field.shape)

    vals = field[mask]
    n = vals.size
    if n <= 1:
        return out
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.linspace(0.0, 1.0, n, dtype=np.float64)
    out[mask] = ranks
    return out


def _minmax_normalize(field: np.ndarray) -> np.ndarray:
    lo = float(np.min(field))
    hi = float(np.max(field))
    if hi - lo <= 1e-12:
        return np.full_like(field, 0.5, dtype=np.float64)
    return (field - lo) / (hi - lo)


def generate_elevation_layer(
    width: int,
    height: int,
    cfg: ProceduralMapConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Generate Layer 1 elevation in [0, 1] with domain warping and archetype support."""
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )

    if cfg.warp_strength > 0.0:
        wx = generate_fbm_2d(xx, yy, rng, octaves=2, base_scale=cfg.base_scale * 1.2)
        wy = generate_fbm_2d(xx, yy, rng, octaves=2, base_scale=cfg.base_scale * 1.2)
        xw = xx + cfg.warp_strength * cfg.base_scale * wx
        yw = yy + cfg.warp_strength * cfg.base_scale * wy
    else:
        xw, yw = xx, yy

    raw = generate_fbm_2d(
        xw,
        yw,
        rng,
        octaves=cfg.octaves,
        base_scale=cfg.base_scale,
        persistence=cfg.persistence,
        lacunarity=cfg.lacunarity,
    )

    meta: dict[str, Any] = {"world_archetype": cfg.world_archetype}

    if cfg.world_archetype == "isolated_island":
        # Guarantee 100% mainland + organic isolated island ("Australia / Madagascar" diagonal ocean strait)
        quad = int(rng.integers(0, 4))
        u_x = (xx / max(1.0, width - 1.0)) if quad in (0, 2) else (1.0 - xx / max(1.0, width - 1.0))
        u_y = (yy / max(1.0, height - 1.0)) if quad in (0, 1) else (1.0 - yy / max(1.0, height - 1.0))

        # Smoothly warped organic distance from the chosen corner (no circular moat!)
        warp_strait = generate_fbm_2d(
            xx, yy, rng, octaves=3, base_scale=max(10.0, min(width, height) * 0.42)
        )
        # Mild elliptical corner coordinate + organic fBm coastline warp
        corner_d = np.sqrt((u_x * 1.05) ** 2 + (u_y * 0.95) ** 2) + 0.095 * warp_strait

        # Ensure strait width >= island_strait_width cells in normalized coordinates
        min_dim = float(min(width, height))
        strait_norm = max(float(cfg.island_strait_width) + 1.2, 4.2) / min_dim
        isl_cut = 0.43  # island occupies ~14-17% of map in the chosen corner
        strait_outer = isl_cut + strait_norm

        island_mask = corner_d <= isl_cut
        strait_mask = (corner_d > isl_cut) & (corner_d <= strait_outer)
        mainland_mask = corner_d > strait_outer

        elev = np.zeros((height, width), dtype=np.float64)
        e_sea_eff = max(cfg.e_sea, 0.08)

        # Normalize mainland elevation cleanly (preserving bays, lakes, plains, mountains)
        if cfg.quantile_elevation:
            main_norm = _quantile_normalize(raw, mainland_mask)[mainland_mask]
            main_sea_adj = max(0.0, cfg.e_sea * 0.45)
            elev[mainland_mask] = main_sea_adj + (1.0 - main_sea_adj) * main_norm
        else:
            elev[mainland_mask] = _minmax_normalize(raw[mainland_mask]) ** cfg.elevation_exponent

        # Carve natural winding ocean strait strictly below e_sea (zero 8-connected crossing)
        strait_center = 0.5 * (isl_cut + strait_outer)
        strait_depth = np.clip(
            1.0 - np.abs(corner_d[strait_mask] - strait_center) / max(0.5 * strait_norm, 1e-6),
            0.0,
            1.0,
        )
        elev[strait_mask] = e_sea_eff * (0.15 + 0.55 * (1.0 - strait_depth))

        # Shape island interior: organic coastline rising toward interior hills/valleys
        if np.any(island_mask):
            isl_noise = _minmax_normalize(raw[island_mask])
            coast_dist = np.clip((isl_cut - corner_d[island_mask]) / max(isl_cut, 1e-6), 0.0, 1.0)
            isl_lo = e_sea_eff + 0.05
            isl_hi = min(cfg.e_barrier - 0.03, max(cfg.e_highlands + 0.08, isl_lo + 0.40))
            isl_field = 0.65 * isl_noise + 0.35 * np.sqrt(coast_dist)
            elev[island_mask] = isl_lo + (isl_hi - isl_lo) * _minmax_normalize(isl_field)

        meta["island_quadrant"] = quad
        meta["strait_width_cells"] = round(strait_norm * min_dim, 2)
        return np.clip(elev, 0.0, 1.0), meta

    # Natural world archetype
    if cfg.quantile_elevation:
        elev = _quantile_normalize(raw)
    else:
        elev = _minmax_normalize(raw) ** cfg.elevation_exponent
    return np.clip(elev, 0.0, 1.0), meta


def compute_temperature_layer(
    elevation: np.ndarray,
    cfg: ProceduralMapConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Layer 2: latitudinal gradient - elevation lapse rate + local fBm noise."""
    h, w = elevation.shape
    lat = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None]
    t_lat = cfg.t_north + (cfg.t_south - cfg.t_north) * lat
    t_lapse = cfg.lapse_rate * np.maximum(0.0, elevation - cfg.e_ref)

    if cfg.temp_noise_std > 0.0:
        yy, xx = np.meshgrid(
            np.arange(h, dtype=np.float64),
            np.arange(w, dtype=np.float64),
            indexing="ij",
        )
        n_t = generate_fbm_2d(xx, yy, rng, octaves=2, base_scale=max(8.0, cfg.base_scale * 0.7))
        std = float(np.std(n_t))
        if std > 1e-9:
            n_t = n_t / std
        t_noise = cfg.temp_noise_std * n_t
    else:
        t_noise = 0.0

    return t_lat - t_lapse + t_noise


def compute_orographic_moisture(
    elevation: np.ndarray,
    wind_dir: str,
    base_moisture: float,
    orographic_gain: float,
    moisture_recovery: float,
    e_sea: float = 0.0,
) -> np.ndarray:
    """Layer 3a: directional moisture advection with windward precipitation and leeward rain shadow."""
    h, w = elevation.shape
    m_oro = np.empty((h, w), dtype=np.float64)

    if wind_dir in ("west", "east"):
        x_iter = range(w) if wind_dir == "west" else range(w - 1, -1, -1)
        w_air = np.full(h, base_moisture, dtype=np.float64)
        e_prev = elevation[:, next(iter(x_iter))].copy()
        for x in x_iter:
            e_curr = elevation[:, x]
            de = e_curr - e_prev
            is_water = (e_sea > 0.0) & (e_curr < e_sea)

            climb = np.maximum(0.0, de)
            drop = np.minimum(w_air * 0.75, 0.85 * orographic_gain * climb * w_air)
            precip = np.where(climb > 0.0, np.clip(w_air + 2.4 * drop, 0.0, 1.0), w_air)
            m_oro[:, x] = np.where(is_water, 1.0, precip)

            # Update carried air moisture
            w_after_climb = np.maximum(0.05, w_air - drop)
            w_after_flat = w_air + moisture_recovery * (base_moisture - w_air)
            w_air = np.where(climb > 0.0, w_after_climb, w_after_flat)
            w_air = np.where(is_water, np.minimum(1.0, w_air + 0.25), w_air)
            e_prev = e_curr
    elif wind_dir in ("north", "south"):
        y_iter = range(h) if wind_dir == "north" else range(h - 1, -1, -1)
        w_air = np.full(w, base_moisture, dtype=np.float64)
        e_prev = elevation[next(iter(y_iter)), :].copy()
        for y in y_iter:
            e_curr = elevation[y, :]
            de = e_curr - e_prev
            is_water = (e_sea > 0.0) & (e_curr < e_sea)

            climb = np.maximum(0.0, de)
            drop = np.minimum(w_air * 0.75, 0.85 * orographic_gain * climb * w_air)
            precip = np.where(climb > 0.0, np.clip(w_air + 2.4 * drop, 0.0, 1.0), w_air)
            m_oro[y, :] = np.where(is_water, 1.0, precip)

            w_after_climb = np.maximum(0.05, w_air - drop)
            w_after_flat = w_air + moisture_recovery * (base_moisture - w_air)
            w_air = np.where(climb > 0.0, w_after_climb, w_after_flat)
            w_air = np.where(is_water, np.minimum(1.0, w_air + 0.25), w_air)
            e_prev = e_curr
    else:
        raise ValueError(f"Unsupported wind_dir: {wind_dir!r}")

    return np.clip(m_oro, 0.0, 1.0)


def trace_rivers_priority_flood_d8(
    elevation: np.ndarray,
    runoff: np.ndarray,
    e_sea: float,
    e_barrier: float,
    river_quantile: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Layer 3b: Priority-Flood depression filling + D8 flow accumulation + scale-aware river mask.

    Rivers drain to map borders and deep-water cells (`elevation < e_sea`), terminating at coastlines.
    Returns (river_mask[H, W], flow_accum[H, W]).
    """
    h, w = elevation.shape
    water_mask = (elevation < e_sea) if e_sea > 0.0 else np.zeros((h, w), dtype=np.bool_)

    # 1. Priority-Flood depression filling (deterministic tie-breaking by (elev, y, x))
    filled = elevation.copy()
    visited = np.zeros((h, w), dtype=np.bool_)
    heap: list[tuple[float, int, int]] = []

    for y in range(h):
        for x in range(w):
            if y == 0 or y == h - 1 or x == 0 or x == w - 1 or water_mask[y, x]:
                visited[y, x] = True
                heapq.heappush(heap, (float(filled[y, x]), y, x))

    eps = 1e-6
    while heap:
        cur_h, y, x = heapq.heappop(heap)
        for d in range(8):
            ny = y + _D8_DY[d]
            nx = x + _D8_DX[d]
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                visited[ny, nx] = True
                nh = float(filled[ny, nx])
                if nh <= cur_h:
                    nh = cur_h + eps
                    filled[ny, nx] = nh
                heapq.heappush(heap, (nh, ny, nx))

    # 2. D8 flow direction from each land cell to strictly lowest neighbor
    flow_to_y = np.full((h, w), -1, dtype=np.int32)
    flow_to_x = np.full((h, w), -1, dtype=np.int32)
    for y in range(h):
        for x in range(w):
            if water_mask[y, x]:
                continue
            cur_h = filled[y, x]
            best_h = cur_h
            by, bx = -1, -1
            for d in range(8):
                ny = y + _D8_DY[d]
                nx = x + _D8_DX[d]
                if 0 <= ny < h and 0 <= nx < w:
                    nh = filled[ny, nx]
                    if nh < best_h:
                        best_h = nh
                        by, bx = ny, nx
            flow_to_y[y, x] = by
            flow_to_x[y, x] = bx

    # 3. Accumulate flow in descending order of filled elevation
    flow_accum = np.where(water_mask, 0.0, np.maximum(0.05, runoff)).astype(np.float64)
    flat_order = np.argsort(-filled.ravel(), kind="mergesort")
    for flat_idx in flat_order:
        y = int(flat_idx // w)
        x = int(flat_idx % w)
        if water_mask[y, x]:
            continue
        ty = int(flow_to_y[y, x])
        tx = int(flow_to_x[y, x])
        if ty >= 0 and not water_mask[ty, tx]:
            flow_accum[ty, tx] += flow_accum[y, x]

    # 4. Scale-aware river threshold over passable non-barrier land cells
    candidate_land = (~water_mask) & (elevation < e_barrier)
    river_mask = np.zeros((h, w), dtype=np.bool_)
    if np.any(candidate_land):
        scale_factor = 64.0 / math.sqrt(float(h * w))
        eff_q = min(0.995, max(0.80, 1.0 - (1.0 - river_quantile) * scale_factor))
        thresh = max(2.0, float(np.quantile(flow_accum[candidate_land], eff_q)))
        river_mask = candidate_land & (flow_accum >= thresh)

    return river_mask, flow_accum


def classify_biomes(
    elevation: np.ndarray,
    temperature_base: np.ndarray,
    moisture: np.ndarray,
    river_mask: np.ndarray,
    cfg: ProceduralMapConfig,
) -> np.ndarray:
    """Layer 4: deterministic 7-biome classification (including BIOME_WATER = 6)."""
    h, w = elevation.shape
    biomes = np.full((h, w), BIOME_PLAINS, dtype=np.uint8)

    if np.any(river_mask):
        dist_river = distance_transform_edt(~river_mask)
    else:
        dist_river = np.full((h, w), 1e9, dtype=np.float64)

    # Apply strictly in reverse priority (or explicit masks top-down)
    assigned = np.zeros((h, w), dtype=np.bool_)

    # 1. Deep water (BIOME_WATER = 6)
    if cfg.e_sea > 0.0:
        m_water = elevation < cfg.e_sea
        biomes[m_water] = BIOME_WATER
        assigned |= m_water

    # 2. Mountain barrier (BIOME_BARRIER = 0)
    m_bar = (~assigned) & (elevation >= cfg.e_barrier)
    biomes[m_bar] = BIOME_BARRIER
    assigned |= m_bar

    # 3. River oasis (BIOME_RIVER_OASIS = 5)
    m_oasis = (~assigned) & (
        river_mask
        | (
            (dist_river <= cfg.r_oasis)
            & (elevation < cfg.e_highlands)
            & (temperature_base >= cfg.t_oasis_min)
        )
    )
    biomes[m_oasis] = BIOME_RIVER_OASIS
    assigned |= m_oasis

    # 4. Highlands (BIOME_HIGHLANDS = 2)
    m_high = (~assigned) & (
        (elevation >= cfg.e_highlands) | (temperature_base < cfg.t_cold_highlands)
    )
    biomes[m_high] = BIOME_HIGHLANDS
    assigned |= m_high

    # 5. Arid (BIOME_ARID = 1)
    m_arid = (~assigned) & (moisture < cfg.m_arid)
    biomes[m_arid] = BIOME_ARID
    assigned |= m_arid

    # 6. Forest fertile (BIOME_FOREST_FERTILE = 4)
    m_forest = (
        (~assigned)
        & (moisture >= cfg.m_forest)
        & (temperature_base >= cfg.t_forest_min)
        & (temperature_base <= cfg.t_forest_max)
    )
    biomes[m_forest] = BIOME_FOREST_FERTILE
    assigned |= m_forest

    # 7. Remaining -> BIOME_PLAINS = 3 (already initialized)
    return biomes


def build_procedural_layers(
    width: int,
    height: int,
    map_seed: int,
    cfg: ProceduralMapConfig,
    preset_elev_blend: tuple[np.ndarray, float] | None = None,
    preset_moist_blend: tuple[np.ndarray, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Run all 4 layers deterministically from `SeedSequence(map_seed)`.

    Optional `(preset_layer, beta)` tuples support hybrid mode blending.
    Returns (biomes, elevation, temperature_base, moisture, river_mask, metadata).
    """
    ss = np.random.SeedSequence(int(map_seed))
    children = ss.spawn(4)
    rng_elev = np.random.default_rng(children[0])
    rng_temp = np.random.default_rng(children[1])
    rng_moist = np.random.default_rng(children[2])

    # Layer 1: Elevation
    elevation, meta = generate_elevation_layer(width, height, cfg, rng_elev)
    if preset_elev_blend is not None:
        p_elev, beta = preset_elev_blend
        elevation = np.clip(beta * p_elev + (1.0 - beta) * elevation, 0.0, 1.0)

    # Layer 2: Temperature
    temperature_base = compute_temperature_layer(elevation, cfg, rng_temp)

    # Layer 3a: Orographic moisture + fBm noise + thermal evaporation
    m_oro = compute_orographic_moisture(
        elevation=elevation,
        wind_dir=cfg.wind_dir,
        base_moisture=cfg.base_moisture,
        orographic_gain=cfg.orographic_gain,
        moisture_recovery=cfg.moisture_recovery,
        e_sea=cfg.e_sea,
    )
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    m_noise = 0.5 + 0.5 * generate_fbm_2d(
        xx, yy, rng_moist, octaves=3, base_scale=max(8.0, cfg.base_scale * 0.8)
    )
    m_combined = (1.0 - cfg.moisture_noise_weight) * m_oro + cfg.moisture_noise_weight * m_noise
    m_evap = np.clip(m_combined - cfg.evap_coeff * np.maximum(0.0, temperature_base - 20.0), 0.0, 1.0)

    if preset_moist_blend is not None:
        p_moist, beta = preset_moist_blend
        m_evap = np.clip(beta * p_moist + (1.0 - beta) * m_evap, 0.0, 1.0)

    # Layer 3b: Priority-Flood + D8 rivers
    river_mask, _ = trace_rivers_priority_flood_d8(
        elevation=elevation,
        runoff=0.2 + m_evap,
        e_sea=cfg.e_sea,
        e_barrier=cfg.e_barrier,
        river_quantile=cfg.river_quantile,
    )

    # Layer 3c: River moisture buffer
    if np.any(river_mask):
        dist_river = distance_transform_edt(~river_mask)
        river_boost = cfg.river_moisture_gain * np.exp(
            -(dist_river**2) / (2.0 * (cfg.river_moisture_sigma**2))
        )
        moisture = np.clip(m_evap + river_boost, 0.0, 1.0)
    else:
        moisture = m_evap

    if cfg.e_sea > 0.0:
        moisture[elevation < cfg.e_sea] = 1.0

    # Layer 4: Biome classification
    biomes = classify_biomes(elevation, temperature_base, moisture, river_mask, cfg)
    return biomes, elevation, temperature_base, moisture, river_mask, meta
