"""4-panel (or 5-panel with climate response) PNG map preview renderer for Genesis v0.1b."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from genesis.config import ClimateConfig, SimConfig
from genesis.core.environment import (
    CLIMATE_MODE_TO_CODE,
    compute_climate_multipliers_kernel,
)
from genesis.worldgen.biomes import BIOME_NAMES, NUM_BIOMES
from genesis.worldgen.generator import generate_map
from genesis.worldgen.presets import MapData

# Contrasting earthy palette for all 7 biomes (0..6): blue is reserved strictly for impassable water (6);
# river_oasis (5) is a harmonious lush valley meadow green (no neon clash with plains/forest).
BIOME_RGB = np.array(
    [
        [78, 78, 86],     # 0: barrier (mountain rock)
        [216, 192, 140],  # 1: arid (warm desert sand)
        [156, 140, 122],  # 2: highlands (alpine brown)
        [188, 198, 134],  # 3: plains (warm steppe/savanna)
        [74, 128, 76],    # 4: forest_fertile (deep pine/forest green)
        [116, 168, 92],   # 5: river_oasis (fertile floodplain meadow)
        [34, 92, 168],    # 6: water (deep sea/lake)
    ],
    dtype=np.uint8,
)


def render_map_preview(
    map_data: MapData,
    out_png: str | Path,
    *,
    title: str | None = None,
    wind_dir: str = "west",
    climate_cfg: ClimateConfig | None = None,
    delta_t: float = 0.0,
    delta_m: float = 0.0,
) -> Path:
    """Render 4-panel (or 5-panel when delta_t/delta_m != 0) diagnostic PNG preview of MapData."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    show_climate = (delta_t != 0.0) or (delta_m != 0.0)
    ncols = 3 if show_climate else 2
    fig, axes = plt.subplots(2, ncols, figsize=(5.8 * ncols, 9.6))

    h, w = map_data.height, map_data.width
    total_cells = float(h * w)

    # Panel 1: Biomes + spawn focus markers
    ax0 = axes[0, 0]
    rgb = BIOME_RGB[map_data.biome_id]
    ax0.imshow(rgb, origin="upper")
    legend_handles = []
    for bid in range(NUM_BIOMES):
        pct = 100.0 * float(np.sum(map_data.biome_id == bid)) / total_cells
        if pct > 0.0 or bid in (0, 3, 6):
            color = tuple(c / 255.0 for c in BIOME_RGB[bid])
            legend_handles.append(mpatches.Patch(color=color, label=f"{BIOME_NAMES[bid]} ({pct:.1f}%)"))

    for i, grp in enumerate(map_data.spawn_groups):
        if grp.shape[0] > 0:
            cy = float(np.mean(grp[:, 0]))
            cx = float(np.mean(grp[:, 1]))
            cid = map_data.spawn_component_ids[i] if i < len(map_data.spawn_component_ids) else 1
            marker = "*" if cid > 1 else "o"
            mcolor = "yellow" if cid > 1 else "red"
            ax0.scatter([cx], [cy], c=mcolor, edgecolors="black", s=95 if cid > 1 else 65, marker=marker, zorder=5)
    ax0.set_title("1. Биомы и очаги спавна (★ = остров)")
    ax0.legend(handles=legend_handles, loc="lower left", fontsize=7.5, framealpha=0.88)

    # Panel 2: Elevation + contours + barrier/water overlay
    ax1 = axes[0, 1]
    im_e = ax1.imshow(map_data.elevation, cmap="terrain", vmin=0.0, vmax=1.0, origin="upper")
    ax1.contour(map_data.elevation, levels=[0.12, 0.35, 0.60, 0.72, 0.88], colors="black", linewidths=0.45, alpha=0.55)
    fig.colorbar(im_e, ax=ax1, fraction=0.046, pad=0.04, label="elevation")
    ax1.set_title("2. Рельеф (elevation)")

    # Panel 3: Base temperature
    ax2 = axes[1, 0]
    im_t = ax2.imshow(map_data.temperature_base, cmap="coolwarm", origin="upper")
    fig.colorbar(im_t, ax=ax2, fraction=0.046, pad=0.04, label="°C")
    ax2.set_title("3. Базовая температура T_base (°C)")

    # Panel 4: Moisture + rivers + wind arrow
    ax3 = axes[1, 1]
    im_m = ax3.imshow(map_data.moisture, cmap="YlGnBu", vmin=0.0, vmax=1.0, origin="upper")
    if np.any(map_data.river_mask):
        ry, rx = np.nonzero(map_data.river_mask)
        ax3.scatter(rx, ry, s=4, c="#00e5ff", alpha=0.85, linewidths=0)
    fig.colorbar(im_m, ax=ax3, fraction=0.046, pad=0.04, label="moisture")
    # Wind arrow indicator
    arrow_map = {
        "west": (0.10, 0.90, 0.16, 0.0),
        "east": (0.26, 0.90, -0.16, 0.0),
        "north": (0.12, 0.93, 0.0, -0.14),
        "south": (0.12, 0.79, 0.0, 0.14),
    }
    ax_x, ax_y, dx, dy = arrow_map.get(wind_dir, arrow_map["west"])
    ax3.annotate(
        "",
        xy=(ax_x + dx, ax_y + dy),
        xytext=(ax_x, ax_y),
        xycoords="axes fraction",
        arrowprops={"arrowstyle": "->", "color": "black", "lw": 2.0},
    )
    ax3.text(0.06, 0.95, f"wind: {wind_dir}", transform=ax3.transAxes, fontsize=8, weight="bold", bbox={"fc": "white", "alpha": 0.75, "pad": 1.5})
    ax3.set_title("4. Влажность (moisture) и русла рек")

    if show_climate:
        ccfg = climate_cfg or ClimateConfig()
        dt_map = np.full((h, w), float(delta_t), dtype=np.float64)
        dm_map = np.full((h, w), float(delta_m), dtype=np.float64)
        out_mr = np.ones((h, w), dtype=np.float64)
        out_mk = np.ones((h, w), dtype=np.float64)
        compute_climate_multipliers_kernel(
            map_data.temperature_base,
            map_data.moisture,
            map_data.passable,
            dt_map,
            dm_map,
            CLIMATE_MODE_TO_CODE[ccfg.mode],
            ccfg.t_opt,
            ccfg.sigma_cold,
            ccfg.sigma_warm,
            ccfg.phi_floor,
            ccfg.m_min,
            ccfg.m_max,
            ccfg.beta_w,
            ccfg.kappa_vpd,
            ccfg.kappa_m,
            ccfg.alpha_r,
            ccfg.alpha_k,
            ccfg.k_warm,
            ccfg.k_cold,
            out_mr,
            out_mk,
        )
        masked_mr = np.where(map_data.passable, out_mr, np.nan)
        ax4 = axes[0, 2]
        im_c = ax4.imshow(masked_mr, cmap="RdYlGn", vmin=0.2, vmax=1.5, origin="upper")
        fig.colorbar(im_c, ax=ax4, fraction=0.046, pad=0.04, label="m_r_climate")
        ax4.set_title(f"5. Отклик климата m_r ({ccfg.mode}, ΔT={delta_t:+.1f}°C, ΔM={delta_m:+.2f})")

        # Summary card in axes[1, 2]
        ax5 = axes[1, 2]
        ax5.axis("off")
        pass_pct = 100.0 * float(np.mean(map_data.passable))
        comp_sizes = map_data.metadata.get("component_sizes", [])
        n_comp = len(comp_sizes)
        main_sz = comp_sizes[0][1] if comp_sizes else 0
        isl_sz = comp_sizes[1][1] if len(comp_sizes) > 1 else 0
        mean_mr = float(np.nanmean(masked_mr))
        lines = [
            "Сводка карты (v0.1b)",
            f"Размер: {w}×{h} ({int(total_cells)} кл.)",
            f"Режим: {map_data.metadata.get('mode', 'unknown')}",
            f"Архетип: {map_data.metadata.get('world_archetype', 'preset')}",
            f"Проходимость: {pass_pct:.1f}%",
            f"Компонент 8-связности: {n_comp}",
            f"Материк (#1): {main_sz} кл.",
            f"Крупнейший остров (#2): {isl_sz} кл.",
            f"Очагов спавна: {len(map_data.spawn_groups)}",
            f"Спавн на острове: {map_data.metadata.get('has_island_spawn', False)}",
            f"Средний m_r при сдвиге: {mean_mr:.3f}",
        ]
        ax5.text(0.05, 0.92, "\n".join(lines), va="top", ha="left", fontsize=10, family="monospace")

    if title:
        fig.suptitle(title, fontsize=12, weight="bold")
    fig.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def render_config_map_preview(
    cfg: SimConfig,
    out_png: str | Path,
    *,
    delta_t: float = 0.0,
    delta_m: float = 0.0,
) -> tuple[Path, MapData]:
    """Generate MapData from SimConfig and save PNG preview."""
    m = generate_map(
        cfg.map,
        r_multiplier=cfg.r_multiplier,
        initial_count=cfg.population.initial_count,
    )
    title = (
        f"Genesis v0.1b Map Preview — mode={cfg.map.mode}, "
        f"archetype={cfg.map.procedural.world_archetype}, seed={cfg.map.map_seed}"
    )
    path = render_map_preview(
        m,
        out_png,
        title=title,
        wind_dir=cfg.map.procedural.wind_dir,
        climate_cfg=cfg.climate,
        delta_t=delta_t,
        delta_m=delta_m,
    )
    return path, m
