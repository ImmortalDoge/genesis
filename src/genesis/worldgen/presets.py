"""Deterministic preset maps for Epoch 1 (v0.1a geometry preserved bitwise in v0.1b)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import label

from genesis.config import MapConfig
from genesis.worldgen.biomes import (
    BIOME_ARID,
    BIOME_BARRIER,
    BIOME_FOREST_FERTILE,
    BIOME_HIGHLANDS,
    BIOME_K_BASE,
    BIOME_MAX_DENSITY,
    BIOME_MOVE_COST_MULT,
    BIOME_PASSABLE,
    BIOME_PLAINS,
    BIOME_R_BASE,
    BIOME_RIVER_OASIS,
)


@dataclass
class MapData:
    width: int
    height: int
    biome_id: np.ndarray        # uint8[H, W]
    k_base: np.ndarray          # float64[H, W]
    r_base: np.ndarray          # float64[H, W]
    max_density: np.ndarray     # int32[H, W]
    move_cost_mult: np.ndarray  # float64[H, W]
    passable: np.ndarray        # bool[H, W]
    spawn_groups: list[np.ndarray]  # list of int32[M, 2] (y, x) coordinate arrays
    # v0.1b physical layers & connectivity metadata
    elevation: np.ndarray       # float64[H, W] in [0, 1]
    temperature_base: np.ndarray  # float64[H, W] in deg C
    moisture: np.ndarray        # float64[H, W] in [0, 1]
    river_mask: np.ndarray      # bool[H, W]
    component_id: np.ndarray    # int32[H, W], 0=impassable, 1=mainland, 2+=islands
    spawn_component_ids: list[int] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def _compute_components_g1(
    passable: np.ndarray,
    no_corner_cutting: bool = True,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Label passable components sorted by descending area (1=mainland, 2+=islands).

    Under G1 (`no_corner_cutting=True`), diagonal edges exist iff at least one adjacent
    orthogonal cell is passable, so G1 connected components are mathematically identical
    to 4-connected components (spec §1.1).
    """
    if no_corner_cutting:
        structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    else:
        structure = np.ones((3, 3), dtype=np.int32)
    raw_labels, n_comp = label(passable, structure=structure)
    if n_comp == 0:
        return np.zeros(passable.shape, dtype=np.int32), []

    counts = np.bincount(raw_labels.ravel())[1:]  # skip label 0
    order = np.argsort(-counts, kind="mergesort")  # deterministic descending
    remap = np.zeros(n_comp + 1, dtype=np.int32)
    comp_sizes: list[tuple[int, int]] = []
    for new_id, old_idx in enumerate(order, start=1):
        remap[old_idx + 1] = new_id
        comp_sizes.append((new_id, int(counts[old_idx])))
    return remap[raw_labels], comp_sizes


def _compute_8_components(passable: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Legacy 8-connected components (equivalent to _compute_components_g1(..., no_corner_cutting=False))."""
    return _compute_components_g1(passable, no_corner_cutting=False)


def _build_two_oases_biomes(width: int, height: int) -> tuple[np.ndarray, list[np.ndarray]]:
    """Build exact two_oases biome grid with an 8-cell arid corridor at 64x64."""
    biomes = np.full((height, width), BIOME_PLAINS, dtype=np.uint8)

    # Outer corner highlands (~10-12% of map)
    corner_w = max(1, round(width * 12 / 64))
    corner_h = max(1, round(height * 10 / 64))
    biomes[:corner_h, :corner_w] = BIOME_HIGHLANDS
    biomes[:corner_h, width - corner_w :] = BIOME_HIGHLANDS
    biomes[height - corner_h :, :corner_w] = BIOME_HIGHLANDS
    biomes[height - corner_h :, width - corner_w :] = BIOME_HIGHLANDS

    yy, xx = np.ogrid[:height, :width]

    # Left & right oases: centers (18, 32) and (46, 32) at 64x64
    lx = round(width * 18 / 64)
    rx = round(width * 46 / 64)
    cy = round(height * 32 / 64)
    r_oasis = width * 6.0 / 64.0
    r_forest = width * 10.0 / 64.0

    dist2_l = (xx - lx) ** 2 + (yy - cy) ** 2
    dist2_r = (xx - rx) ** 2 + (yy - cy) ** 2

    forest_mask = (dist2_l <= r_forest**2) | (dist2_r <= r_forest**2)
    oasis_mask_l = dist2_l <= r_oasis**2
    oasis_mask_r = dist2_r <= r_oasis**2

    biomes[forest_mask] = BIOME_FOREST_FERTILE
    biomes[oasis_mask_l | oasis_mask_r] = BIOME_RIVER_OASIS

    # Central arid + barrier belt: x in [28, 35] at 64x64 (exact width 8 cells)
    belt_x0 = round(width * 28 / 64)
    belt_x1 = belt_x0 + max(1, round(width * 8 / 64))
    pass_y0 = round(height * 20 / 64)
    pass_y1 = round(height * 45 / 64)  # inclusive 20..44 -> slice 20:45

    biomes[:pass_y0, belt_x0:belt_x1] = BIOME_BARRIER
    biomes[pass_y1:, belt_x0:belt_x1] = BIOME_BARRIER
    biomes[pass_y0:pass_y1, belt_x0:belt_x1] = BIOME_ARID

    # Recompute exact oasis spawn coordinates (excluding belt if any overlap on tiny maps)
    left_coords = np.argwhere(oasis_mask_l & (biomes == BIOME_RIVER_OASIS)).astype(np.int32)
    right_coords = np.argwhere(oasis_mask_r & (biomes == BIOME_RIVER_OASIS)).astype(np.int32)
    return biomes, [left_coords, right_coords]


def _build_north_south_gradient_biomes(width: int, height: int) -> tuple[np.ndarray, list[np.ndarray]]:
    biomes = np.empty((height, width), dtype=np.uint8)
    b1 = round(height * 11 / 64)
    b2 = round(height * 23 / 64)
    b3 = round(height * 41 / 64)
    b4 = round(height * 52 / 64)
    b5 = round(height * 60 / 64)

    biomes[:b1, :] = BIOME_RIVER_OASIS
    biomes[b1:b2, :] = BIOME_FOREST_FERTILE
    biomes[b2:b3, :] = BIOME_PLAINS
    biomes[b3:b4, :] = BIOME_HIGHLANDS
    biomes[b4:b5, :] = BIOME_ARID
    biomes[b5:, :] = BIOME_BARRIER

    spawn = np.argwhere(biomes != BIOME_BARRIER).astype(np.int32)
    return biomes, [spawn]


def build_preset_reference_layers(
    preset: str, biomes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic reference physical layers (elevation, temperature_base, moisture, river_mask) for presets."""
    h, w = biomes.shape
    lat = np.linspace(0.0, 1.0, h, dtype=np.float64)[:, None]

    # Reference elevation by biome
    elev_by_biome = np.array([0.92, 0.38, 0.76, 0.36, 0.32, 0.22, 0.05], dtype=np.float64)
    elevation = elev_by_biome[biomes].copy()

    # Reference moisture by biome
    moist_by_biome = np.array([0.20, 0.15, 0.45, 0.50, 0.75, 0.95, 1.00], dtype=np.float64)
    moisture = moist_by_biome[biomes].copy()

    river_mask = biomes == BIOME_RIVER_OASIS

    if preset == "uniform_control":
        temperature_base = np.full((h, w), 18.0, dtype=np.float64)
    elif preset == "two_oases":
        temperature_base = np.broadcast_to(14.0 + 8.0 * lat, (h, w)).copy()
        temperature_base[biomes == BIOME_HIGHLANDS] -= 4.0
    elif preset == "north_south_gradient":
        temperature_base = np.broadcast_to(16.0 + 14.0 * lat, (h, w)).copy()
    else:
        raise ValueError(f"Unknown preset: {preset!r}")

    return elevation, temperature_base, moisture, river_mask


def get_virtual_two_oases_biomes(width: int, height: int) -> np.ndarray:
    """Return two_oases biome grid for E2 virtual-coordinate null comparison on uniform_control."""
    biomes, _ = _build_two_oases_biomes(width, height)
    return biomes


def get_virtual_gradient_biomes(width: int, height: int) -> np.ndarray:
    """Return north_south_gradient biome grid for E2' virtual-coordinate null comparison."""
    biomes, _ = _build_north_south_gradient_biomes(width, height)
    return biomes


def generate_preset_map(
    map_cfg: MapConfig,
    r_multiplier: float = 1.0,
    no_corner_cutting: bool = True,
) -> MapData:
    """Create deterministic MapData from preset specification."""
    w, h = map_cfg.width, map_cfg.height
    if map_cfg.preset == "uniform_control":
        biomes = np.full((h, w), BIOME_PLAINS, dtype=np.uint8)
        _, spawn_groups = _build_two_oases_biomes(w, h)
    elif map_cfg.preset == "two_oases":
        biomes, spawn_groups = _build_two_oases_biomes(w, h)
    elif map_cfg.preset == "north_south_gradient":
        biomes, spawn_groups = _build_north_south_gradient_biomes(w, h)
    else:
        raise ValueError(f"Unknown preset: {map_cfg.preset!r}")

    k_base = BIOME_K_BASE[biomes].copy()
    r_base = (BIOME_R_BASE[biomes] * r_multiplier).copy()
    max_density = BIOME_MAX_DENSITY[biomes].copy()
    move_cost_mult = BIOME_MOVE_COST_MULT[biomes].copy()
    passable = BIOME_PASSABLE[biomes].copy()

    elevation, temperature_base, moisture, river_mask = build_preset_reference_layers(
        map_cfg.preset, biomes
    )
    comp_id, comp_sizes = _compute_components_g1(passable, no_corner_cutting=no_corner_cutting)
    spawn_comp_ids = [
        int(comp_id[int(grp[0, 0]), int(grp[0, 1])]) if grp.shape[0] > 0 else 0
        for grp in spawn_groups
    ]

    return MapData(
        width=w,
        height=h,
        biome_id=biomes,
        k_base=k_base,
        r_base=r_base,
        max_density=max_density,
        move_cost_mult=move_cost_mult,
        passable=passable,
        spawn_groups=spawn_groups,
        elevation=elevation,
        temperature_base=temperature_base,
        moisture=moisture,
        river_mask=river_mask,
        component_id=comp_id,
        spawn_component_ids=spawn_comp_ids,
        metadata={
            "mode": "preset",
            "preset": map_cfg.preset,
            "n_components": len(comp_sizes),
            "component_sizes": comp_sizes,
        },
    )
