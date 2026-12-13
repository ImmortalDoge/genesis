"""Unified map generator dispatcher (`preset` / `procedural` / `hybrid`), connectivity, and spawn builder."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from genesis.config import MapConfig, ProceduralMapConfig
from genesis.worldgen.biomes import (
    BIOME_FOREST_FERTILE,
    BIOME_K_BASE,
    BIOME_MAX_DENSITY,
    BIOME_MOVE_COST_MULT,
    BIOME_NAME_TO_ID,
    BIOME_PASSABLE,
    BIOME_PLAINS,
    BIOME_R_BASE,
    BIOME_RIVER_OASIS,
)
from genesis.worldgen.presets import (
    MapData,
    _compute_components_g1,
    generate_preset_map,
)
from genesis.worldgen.procedural import build_procedural_layers


class MapGenerationError(ValueError):
    """Raised when a generated map violates passability, capacity, or archetype invariants."""


def _apply_biome_overrides(
    biomes: np.ndarray,
    r_multiplier: float,
    overrides: dict[str, dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    k_tbl = BIOME_K_BASE.copy()
    r_tbl = BIOME_R_BASE.copy()
    d_tbl = BIOME_MAX_DENSITY.copy()
    m_tbl = BIOME_MOVE_COST_MULT.copy()
    p_tbl = BIOME_PASSABLE.copy()

    for bname, ov in overrides.items():
        bid = BIOME_NAME_TO_ID[bname]
        if "k_base" in ov:
            k_tbl[bid] = float(ov["k_base"])
        if "r_base" in ov:
            r_tbl[bid] = float(ov["r_base"])
        if "max_density" in ov:
            d_tbl[bid] = int(ov["max_density"])
        if "move_cost_mult" in ov:
            m_tbl[bid] = float(ov["move_cost_mult"])
        if "passable" in ov:
            p_tbl[bid] = bool(ov["passable"])
        if not p_tbl[bid]:
            d_tbl[bid] = 0
            m_tbl[bid] = np.inf
            k_tbl[bid] = 0.0
            r_tbl[bid] = 0.0
        elif d_tbl[bid] < 1:
            raise MapGenerationError(
                f"Passable biome {bname!r} must have max_density >= 1 (got {d_tbl[bid]})."
            )

    k_base = k_tbl[biomes].copy()
    r_base = (r_tbl[biomes] * r_multiplier).copy()
    max_density = d_tbl[biomes].copy()
    move_cost_mult = m_tbl[biomes].copy()
    passable = p_tbl[biomes].copy()
    return k_base, r_base, max_density, move_cost_mult, passable


def _select_fertile_patch(
    biomes: np.ndarray,
    comp_mask: np.ndarray,
    center_y: int,
    center_x: int,
    radius: float,
) -> np.ndarray:
    """Return compact coordinate array (y, x) around (center_y, center_x) within comp_mask."""
    h, w = biomes.shape
    yy, xx = np.ogrid[:h, :w]
    patch = comp_mask & (((yy - center_y) ** 2 + (xx - center_x) ** 2) <= radius**2)
    coords = np.argwhere(patch).astype(np.int32)
    if coords.shape[0] == 0:
        coords = np.argwhere(comp_mask).astype(np.int32)
    return coords


def _pick_fertile_centers(
    biomes: np.ndarray,
    comp_mask: np.ndarray,
    n_centers: int,
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """Deterministically pick up to `n_centers` well-separated fertile cells in `comp_mask`."""
    # Priority tiers: river_oasis -> forest_fertile -> plains -> any passable
    tiers = (
        comp_mask & (biomes == BIOME_RIVER_OASIS),
        comp_mask & (biomes == BIOME_FOREST_FERTILE),
        comp_mask & (biomes == BIOME_PLAINS),
        comp_mask,
    )
    pool_coords = np.empty((0, 2), dtype=np.int32)
    for tmask in tiers:
        pts = np.argwhere(tmask).astype(np.int32)
        if pts.shape[0] > 0:
            pool_coords = pts if pool_coords.shape[0] == 0 else np.vstack([pool_coords, pts])
            if pool_coords.shape[0] >= max(24, n_centers * 16):
                break

    if pool_coords.shape[0] == 0:
        return []

    chosen: list[tuple[int, int]] = []
    # First center from the highest-priority tier available
    first_tier = next(np.argwhere(m).astype(np.int32) for m in tiers if np.any(m))
    idx0 = int(rng.integers(0, first_tier.shape[0]))
    chosen.append((int(first_tier[idx0, 0]), int(first_tier[idx0, 1])))

    # Greedy farthest-point selection for remaining centers
    for _ in range(1, n_centers):
        best_pt: tuple[int, int] | None = None
        best_min_d2 = -1.0
        # Subsample deterministically if huge
        if pool_coords.shape[0] > 400:
            sub_idx = rng.choice(pool_coords.shape[0], size=400, replace=False)
            cands = pool_coords[sub_idx]
        else:
            cands = pool_coords
        for row in cands:
            cy, cx = int(row[0]), int(row[1])
            d2 = min((cy - py) ** 2 + (cx - px) ** 2 for py, px in chosen)
            if d2 > best_min_d2:
                best_min_d2 = float(d2)
                best_pt = (cy, cx)
        if best_pt is not None:
            chosen.append(best_pt)

    return chosen


def _build_procedural_spawn_groups(
    biomes: np.ndarray,
    max_density: np.ndarray,
    comp_id: np.ndarray,
    comp_sizes: list[tuple[int, int]],
    cfg: ProceduralMapConfig,
    map_seed: int,
    initial_count: int,
) -> tuple[list[np.ndarray], list[int]]:
    """Build spawn_groups and corresponding component IDs according to spawn_mode & island policy."""
    rng = np.random.default_rng(np.random.SeedSequence([int(map_seed), 99173]))
    h, w = biomes.shape
    patch_r = max(3.5, min(w, h) * 6.0 / 64.0)

    main_mask = comp_id == 1

    if cfg.spawn_mode == "dispersed":
        coords = np.argwhere(main_mask).astype(np.int32)
        return [coords], [1]

    if cfg.spawn_mode == "clustered":
        centers = _pick_fertile_centers(biomes, main_mask, 1, rng)
        cy, cx = centers[0]
        return [_select_fertile_patch(biomes, main_mask, cy, cx, patch_r)], [1]

    # multi_focus (default)
    n_foci = max(1, int(cfg.spawn_foci))
    focus_pop_est = max(10, math.ceil(max(initial_count, 60) / n_foci))
    min_isl_cap = max(20, 2 * focus_pop_est)

    # Check whether a viable isolated island exists for an independent evolutionary focus
    viable_island_cid: int | None = None
    if cfg.spawn_on_islands or cfg.world_archetype == "isolated_island":
        for cid, size in comp_sizes:
            if cid == 1:
                continue
            if size < cfg.min_island_cells:
                continue
            isl_cap = int(np.sum(max_density[comp_id == cid]))
            if isl_cap >= min_isl_cap:
                viable_island_cid = cid
                break

    if cfg.world_archetype == "isolated_island" and viable_island_cid is None:
        raise MapGenerationError(
            "world_archetype='isolated_island' failed to produce a viable isolated island "
            f"(min_island_cells={cfg.min_island_cells}, required_capacity={min_isl_cap})."
        )

    groups: list[np.ndarray] = []
    group_cids: list[int] = []

    main_foci = n_foci - 1 if (viable_island_cid is not None and n_foci >= 2) else n_foci
    main_centers = _pick_fertile_centers(biomes, main_mask, main_foci, rng)
    for cy, cx in main_centers:
        groups.append(_select_fertile_patch(biomes, main_mask, cy, cx, patch_r))
        group_cids.append(1)

    if viable_island_cid is not None:
        isl_mask = comp_id == viable_island_cid
        isl_centers = _pick_fertile_centers(biomes, isl_mask, 1, rng)
        iy, ix = isl_centers[0]
        groups.append(_select_fertile_patch(biomes, isl_mask, iy, ix, patch_r))
        group_cids.append(viable_island_cid)

    return groups, group_cids


def generate_map(
    map_cfg: MapConfig,
    r_multiplier: float = 1.0,
    initial_count: int = 0,
    no_corner_cutting: bool = True,
) -> MapData:
    """Unified map entry point supporting `preset`, `procedural`, and `hybrid` modes."""
    if map_cfg.mode == "preset":
        m = generate_preset_map(
            map_cfg,
            r_multiplier=r_multiplier,
            no_corner_cutting=no_corner_cutting,
        )
        if map_cfg.biome_overrides:
            k_base, r_base, max_density, move_cost_mult, passable = _apply_biome_overrides(
                m.biome_id, r_multiplier, map_cfg.biome_overrides
            )
            comp_id, comp_sizes = _compute_components_g1(passable, no_corner_cutting=no_corner_cutting)
            m.k_base = k_base
            m.r_base = r_base
            m.max_density = max_density
            m.move_cost_mult = move_cost_mult
            m.passable = passable
            m.component_id = comp_id
            m.spawn_component_ids = [
                int(comp_id[int(grp[0, 0]), int(grp[0, 1])]) if grp.shape[0] > 0 else 0
                for grp in m.spawn_groups
            ]
            m.metadata["n_components"] = len(comp_sizes)
            m.metadata["component_sizes"] = comp_sizes
        return m

    w, h = map_cfg.width, map_cfg.height
    pcfg = map_cfg.procedural

    preset_elev_blend = None
    preset_moist_blend = None
    if map_cfg.mode == "hybrid":
        from scipy.ndimage import gaussian_filter

        base_preset = generate_preset_map(map_cfg, r_multiplier=r_multiplier)
        sigma = max(1.5, min(w, h) * 2.5 / 64.0)
        p_elev_smooth = gaussian_filter(base_preset.elevation, sigma=sigma)
        p_moist_smooth = gaussian_filter(base_preset.moisture, sigma=sigma)
        preset_elev_blend = (p_elev_smooth, float(map_cfg.preset_blend))
        preset_moist_blend = (p_moist_smooth, float(map_cfg.preset_blend))
    elif map_cfg.mode != "procedural":
        raise ValueError(f"Unsupported map.mode: {map_cfg.mode!r}")

    biomes, elevation, temperature_base, moisture, river_mask, meta = build_procedural_layers(
        width=w,
        height=h,
        map_seed=map_cfg.map_seed,
        cfg=pcfg,
        preset_elev_blend=preset_elev_blend,
        preset_moist_blend=preset_moist_blend,
    )

    k_base, r_base, max_density, move_cost_mult, passable = _apply_biome_overrides(
        biomes, r_multiplier, map_cfg.biome_overrides
    )

    comp_id, comp_sizes = _compute_components_g1(passable, no_corner_cutting=no_corner_cutting)
    total_cells = w * h
    if not comp_sizes:
        raise MapGenerationError("Generated map has zero passable cells.")

    main_cells = comp_sizes[0][1]
    main_frac = main_cells / float(total_cells)
    # In isolated_island mode, total passable across mainland + main island must satisfy min_passable_frac
    # and mainland itself must remain the dominant landmass.
    effective_passable_cells = (
        main_cells + (comp_sizes[1][1] if len(comp_sizes) > 1 else 0)
        if pcfg.world_archetype == "isolated_island"
        else main_cells
    )
    if effective_passable_cells / float(total_cells) < pcfg.min_passable_frac:
        raise MapGenerationError(
            f"Map passable component fraction {effective_passable_cells / total_cells:.3f} "
            f"< min_passable_frac ({pcfg.min_passable_frac:.3f})."
        )

    main_cap = int(np.sum(max_density[comp_id == 1]))
    checked_cap = (
        main_cap + (int(np.sum(max_density[comp_id == 2])) if len(comp_sizes) > 1 else 0)
        if pcfg.world_archetype == "isolated_island"
        else main_cap
    )
    if initial_count > 0 and checked_cap < 2 * initial_count:
        raise MapGenerationError(
            f"Map density capacity ({checked_cap}) < 2 * initial_count ({2 * initial_count})."
        )

    spawn_groups, spawn_comp_ids = _build_procedural_spawn_groups(
        biomes=biomes,
        max_density=max_density,
        comp_id=comp_id,
        comp_sizes=comp_sizes,
        cfg=pcfg,
        map_seed=map_cfg.map_seed,
        initial_count=initial_count,
    )

    meta.update(
        {
            "mode": map_cfg.mode,
            "preset": map_cfg.preset if map_cfg.mode == "hybrid" else None,
            "preset_blend": map_cfg.preset_blend if map_cfg.mode == "hybrid" else None,
            "map_seed": map_cfg.map_seed,
            "n_components": len(comp_sizes),
            "component_sizes": comp_sizes,
            "main_component_frac": round(main_frac, 4),
            "main_component_capacity": main_cap,
            "has_island_spawn": any(cid > 1 for cid in spawn_comp_ids),
            "spawn_component_ids": list(spawn_comp_ids),
        }
    )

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
        metadata=meta,
    )
