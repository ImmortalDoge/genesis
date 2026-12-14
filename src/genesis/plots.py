"""Scientific figure generators for Genesis reports (saved to docs/reports/figures/)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_e1_phase_map(
    e1_manifest: str | Path,
    boundary_manifest: str | Path,
    out_png: str | Path,
) -> Path:
    """Plot E1 population grid + E1_boundary extinction heatmap side-by-side."""
    d1 = _load(e1_manifest)
    db = _load(boundary_manifest)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left: E1 median population heatmap
    m0s = sorted({r["m0"] for r in d1["grid_summary"]})
    rms = sorted({r["r_mult"] for r in d1["grid_summary"]})
    pop_mat = np.zeros((len(m0s), len(rms)))
    for r in d1["grid_summary"]:
        pop_mat[m0s.index(r["m0"]), rms.index(r["r_mult"])] = r["median_final_pop"]
    im0 = axes[0].imshow(pop_mat, aspect="auto", origin="lower", cmap="viridis")
    axes[0].set_xticks(range(len(rms)), [str(x) for x in rms])
    axes[0].set_yticks(range(len(m0s)), [str(x) for x in m0s])
    axes[0].set_xlabel("r_mult (множитель роста пищи)")
    axes[0].set_ylabel("m₀ (базовый метаболизм)")
    axes[0].set_title(f"E1 ({d1['model_id']}): медиана численности на тике {d1['horizon']}")
    for i in range(len(m0s)):
        for j in range(len(rms)):
            axes[0].text(j, i, f"{pop_mat[i, j]:.0f}", ha="center", va="center", color="white", fontsize=9)
    fig.colorbar(im0, ax=axes[0], label="Медиана N")

    # Right: E1_boundary extinction rate heatmap
    bm0s = sorted({r["m0"] for r in db["grid_summary"]})
    brms = sorted({r["r_mult"] for r in db["grid_summary"]})
    ext_mat = np.zeros((len(bm0s), len(brms)))
    for r in db["grid_summary"]:
        ext_mat[bm0s.index(r["m0"]), brms.index(r["r_mult"])] = r["extinction_rate"]
    im1 = axes[1].imshow(ext_mat, aspect="auto", origin="lower", cmap="magma_r", vmin=0.0, vmax=1.0)
    axes[1].set_xticks(range(len(brms)), [str(x) for x in brms])
    axes[1].set_yticks(range(len(bm0s)), [str(x) for x in bm0s])
    axes[1].set_xlabel("r_mult (множитель роста пищи)")
    axes[1].set_ylabel("m₀ (базовый метаболизм)")
    axes[1].set_title(f"E1_boundary ({db['model_id']}): доля вымерших миров (из {db['repeats']})")
    for i in range(len(bm0s)):
        for j in range(len(brms)):
            color = "white" if ext_mat[i, j] > 0.45 else "black"
            axes[1].text(j, i, f"{ext_mat[i, j]:.2f}", ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(im1, ax=axes[1], label="extinction_rate")

    fig.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_e2_prime_phenotypes(e2p_manifest: str | Path, out_png: str | Path) -> Path:
    """Plot seed-level boxplots of physical phenotypes across biomes in E2'."""
    d = _load(e2p_manifest)
    per_biome = d["per_biome_seed_phenotypes"]
    biomes = [b for b in ("river_oasis", "forest_fertile", "plains", "highlands") if b in per_biome]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    panels = [
        ("e_max", "Запас энергии E_max (ед.)", "Физический запас E_max (пол = 10, потолок = 50)"),
        ("r_cont", "Радиус обзора R_cont (клетки)", "Физический радиус обзора R_cont ([1, 5])"),
        ("mobility", "Ген mobility [0, 1]", "Ген mobility (выше = дешевле шаг, ниже сбор)"),
    ]
    for ax, (key, ylabel, title) in zip(axes, panels):
        data = [per_biome[b][key] for b in biomes]
        ax.boxplot(data, tick_labels=biomes, showfliers=True)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(f"E2' ({d['model_id']}, сиды {d['seeds'][0]}..{d['seeds'][-1]}): фенотипы по биому рождения (тик {d['horizon']})")
    fig.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_e3_prime_branching(e3p_manifest: str | Path, out_png: str | Path) -> Path:
    """Plot control vs drought branching trajectories (median + IQR) and gene shifts with neutrals."""
    d = _load(e3p_manifest)
    tr = d["trajectories"]
    sd = d["seed_deltas"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # Panel 1: Local drought left-half population trajectory
    t = tr["ctrl_left"]["ticks"]
    axes[0].axvspan(401, 550, color="orange", alpha=0.15, label="Засуха (401..550)")
    axes[0].plot(t, tr["ctrl_left"]["median"], color="tab:blue", label="Контроль (слева)")
    axes[0].fill_between(t, tr["ctrl_left"]["q25"], tr["ctrl_left"]["q75"], color="tab:blue", alpha=0.18)
    axes[0].plot(t, tr["local_drought_left"]["median"], color="tab:red", label="Локальная засуха")
    axes[0].fill_between(t, tr["local_drought_left"]["q25"], tr["local_drought_left"]["q75"], color="tab:red", alpha=0.18)
    axes[0].set_title("Локальная засуха: численность слева (x < 28)")
    axes[0].set_xlabel("Тик")
    axes[0].set_ylabel("Агенты (медиана и IQR)")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Panel 2: Global severe drought total population trajectory
    axes[1].axvspan(401, 550, color="red", alpha=0.12, label="Глоб. засуха (401..550)")
    axes[1].plot(t, tr["ctrl_total"]["median"], color="tab:blue", label="Контроль (вся карта)")
    axes[1].fill_between(t, tr["ctrl_total"]["q25"], tr["ctrl_total"]["q75"], color="tab:blue", alpha=0.18)
    axes[1].plot(t, tr["global_drought_total"]["median"], color="tab:purple", label="Глоб. засуха (m_r=0.15, m_K=0.4)")
    axes[1].fill_between(t, tr["global_drought_total"]["q25"], tr["global_drought_total"]["q75"], color="tab:purple", alpha=0.18)
    axes[1].set_title("Глобальная засуха: численность по всей карте")
    axes[1].set_xlabel("Тик")
    axes[1].set_ylabel("Агенты (медиана и IQR)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    # Panel 3: Boxplot of tick-550 gene shifts in global drought INCLUDING neutral_0 and neutral_1
    keys = [
        ("global_550_d_vision", "Δvision"),
        ("global_550_d_storage", "Δstorage"),
        ("global_550_d_mobility", "Δmobility"),
        ("global_550_d_neutral_0", "Δneut_0"),
        ("global_550_d_neutral_1", "Δneut_1"),
    ]
    axes[2].axhline(0.0, color="black", linestyle="--", linewidth=1)
    axes[2].boxplot([sd[k] for k, _ in keys], tick_labels=[lbl for _, lbl in keys])
    axes[2].set_title("Сдвиг генов на тике 550 (глоб. засуха − контроль)")
    axes[2].set_ylabel("Δ гена (вкл. нейтральные)")
    axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle(f"E3' ({d['model_id']}, 30 парных снапшотов, сиды {d['seeds'][0]}..{d['seeds'][-1]})")
    fig.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_e4_tost(e4_manifest: str | Path, out_png: str | Path) -> Path:
    """Plot E4 random vs id differences with 95% CI and ±Δ_eq equivalence bands."""
    d = _load(e4_manifest)
    tost = d["tost"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Left: population
    fp = tost["final_pop"]
    axes[0].axvspan(-fp["delta_eq"], fp["delta_eq"], color="green", alpha=0.12, label=f"±Δ_eq = ±{fp['delta_eq']:.1f}")
    axes[0].axvline(0.0, color="black", linestyle="--", linewidth=1)
    lo, hi = fp["ci95_diff"]
    axes[0].errorbar([fp["diff"]], [0], xerr=[[fp["diff"] - lo], [hi - fp["diff"]]], fmt="o", capsize=5)
    axes[0].set_yticks([0], ["final_pop"])
    axes[0].set_xlabel("random − id (агенты)")
    axes[0].set_title(f"Численность (p_tost = {fp['p_tost']:.4g})")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="x", alpha=0.3)

    # Right: genes
    genes = ["vision", "storage", "mobility", "neutral_0", "neutral_1"]
    axes[1].axvspan(-0.05, 0.05, color="green", alpha=0.12, label="±Δ_eq = ±0.05")
    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1)
    for idx, g in enumerate(genes):
        rec = tost.get(g)
        if not rec:
            continue
        lo, hi = rec["ci95_diff"]
        axes[1].errorbar([rec["diff"]], [idx], xerr=[[rec["diff"] - lo], [hi - rec["diff"]]], fmt="o", capsize=5)
    axes[1].set_yticks(range(len(genes)), genes)
    axes[1].set_xlabel("random − id (единицы гена [0, 1])")
    axes[1].set_title("Гены (95% ДИ разницы и коридор ±0.05)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="x", alpha=0.3)

    fig.suptitle(f"E4 TOST ({d['model_id']}, сиды {d['seeds'][0]}..{d['seeds'][-1]})")
    fig.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_b1_ablation(b1_manifest: str | Path, out_png: str | Path) -> Path:
    """Plot B1 single-factor ablation + high-storage counterfactual."""
    d = _load(b1_manifest)
    rows = d["summary"]
    labels = [r["label"].replace("_", "\n") for r in rows]
    ext = [r["extinction_rate"] * 100.0 for r in rows]
    emax = [r["median_e_max_tick400"] for r in rows]
    minp = [r["median_min_pop_shock"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    x = np.arange(len(rows))

    axes[0].bar(x, ext, color=["tab:red" if v > 20 else "tab:blue" for v in ext])
    axes[0].set_xticks(x, labels, fontsize=7.5)
    axes[0].set_ylabel("Вымирание (%)")
    axes[0].set_ylim(0, 108)
    axes[0].set_title("Доля вымерших миров при глоб. засухе")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, emax, color="tab:green")
    axes[1].set_xticks(x, labels, fontsize=7.5)
    axes[1].set_ylabel("E_max (ед. энергии)")
    axes[1].set_title("Физический E_max на тике 400 (до шока)")
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].bar(x, minp, color="tab:purple")
    axes[2].set_xticks(x, labels, fontsize=7.5)
    axes[2].set_ylabel("Агенты (медиана)")
    axes[2].set_title("Мин. численность во время глоб. засухи")
    axes[2].grid(axis="y", alpha=0.3)

    fig.suptitle(f"B1: Пофакторная абляция и контрфактуал высокого storage ({d['model_id']}, сиды {d['seeds'][0]}..{d['seeds'][-1]})")
    fig.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out


def plot_b2_behavior_sweep(b2_manifest: str | Path, out_png: str | Path) -> Path:
    """Plot B2 sensitivity of phenotypes & action shares across H_plan, k_patch, p_straight, u_explore_max."""
    d = _load(b2_manifest)
    rows = d["summary"]
    params = ["h_plan", "k_patch", "p_straight", "u_explore_max"]

    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2))
    for col, pname in enumerate(params):
        sub = [r for r in rows if r["param"] == pname]
        xs = [str(r["val"]) for r in sub]

        # Top row: physical E_max, R_cont, mobility
        ax_top = axes[0, col]
        ax_top.plot(xs, [r["median_e_max"] for r in sub], "o-", label="E_max / 10" if False else "E_max (ед.)")
        ax_top.set_title(pname)
        ax_top.set_ylabel("E_max (ед.)" if col == 0 else "")
        ax_top.grid(alpha=0.3)
        ax_t2 = ax_top.twinx()
        ax_t2.plot(xs, [r["median_r_cont"] for r in sub], "s--", color="tab:orange", label="R_cont (кл.)")
        ax_t2.plot(xs, [r["median_mob"] for r in sub], "^:", color="tab:green", label="mobility")
        if col == 3:
            ax_top.legend(loc="upper left", fontsize=7)
            ax_t2.legend(loc="lower right", fontsize=7)

        # Bottom row: action shares & median pop
        ax_bot = axes[1, col]
        ax_bot.plot(xs, [r["median_forage_share"] for r in sub], "o-", label="FORAGE")
        ax_bot.plot(xs, [r["median_move_share"] for r in sub], "s-", label="MOVE")
        ax_bot.plot(xs, [r["median_rest_share"] for r in sub], "^-", label="REST")
        ax_bot.axhline(0.60, color="red", linestyle="--", linewidth=0.8)
        ax_bot.set_ylim(0, 0.72)
        ax_bot.set_xlabel(pname)
        ax_bot.set_ylabel("Доля действий" if col == 0 else "")
        ax_bot.grid(alpha=0.3)
        if col == 3:
            ax_bot.legend(fontsize=7)

    fig.suptitle(f"B2: Чувствительность фенотипов и долей действий к параметрам Utility AI ({d['model_id']}, сиды {d['seeds'][0]}..{d['seeds'][-1]})")
    fig.tight_layout()
    out = Path(out_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return out
