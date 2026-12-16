"""Follow-up scientific experiments for Genesis Epoch 1 v0.3 (V03-SCI-2).

Addresses the three open scale/horizon questions identified in V03-SCI §5.3
without modifying Epoch 1 v0.3 core physics or existing E12-E17 scripts:
- E13' (`e13_large`): Red Queen & MHC overdominance on 128x128 above Bartlett CCS.
- E14' (`e14_large`): Anderson-May virulence trade-off on 128x128 above Bartlett CCS.
- E15' (`e15_sweep`): Seasonality amplitude sweep A in {0.0, 0.35, 0.50, 0.75} for latency & ERV.
- E16' (`e16_long`): Extended horizon (branch_tick=2800, horizon=4000) for M-class fixation & Genetic Rescue.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from genesis.config import (
    EventSpec,
    MapConfig,
    PopulationConfig,
    ReproductionConfig,
    SeasonConfig,
    SimConfig,
)
from genesis.core.engine import run
from genesis.core.genetics import GENE_NEUTRAL_0, GENE_NEUTRAL_1
from genesis.core.state import create_initial_state
from genesis.experiments.e16_dfe_rescue import run_e16_dfe_rescue
from genesis.experiments.runner import SeriesRunner
from genesis.experiments.stats import (
    bootstrap_ci_json,
    holm_summary,
    mcnemar_exact,
    neutral_vs_half_test,
    paired_diffs,
    paired_wilcoxon_summary,
)


def _periodic_reseed_events(
    horizon: int,
    interval: int | None,
    count: int,
    *,
    virulence: float = 0.45,
) -> list[EventSpec]:
    if interval is None or interval <= 0:
        return []
    events: list[EventSpec] = []
    idx = 1
    tick = interval
    while tick < horizon:
        events.append(
            EventSpec(
                id=f"reseed_{idx:03d}_t{tick}",
                type="ext:virology:seed_outbreak",
                start_tick=tick,
                duration=1,
                region={"kind": "all"},
                params={
                    "count": int(count),
                    "strain_id": 10 + (idx % 900),
                    "virulence": float(virulence),
                },
            )
        )
        idx += 1
        tick += interval
    return events


# ---------------------------------------------------------------------------
# E13': Large-scale Red Queen & MHC overdominance (128x128)
# ---------------------------------------------------------------------------


def _build_e13_large_config(
    arm: str,
    seed: int,
    horizon: int,
    map_size: int,
    init_pop: int,
    init_infected: int,
    reseed_interval: int | None,
    reseed_count: int,
) -> SimConfig:
    if arm == "sexual_virology_on":
        repro_mode, vir_on = "sexual", True
    elif arm == "sexual_virology_off":
        repro_mode, vir_on = "sexual", False
    elif arm == "asexual_virology_on":
        repro_mode, vir_on = "asexual", True
    elif arm == "asexual_virology_off":
        repro_mode, vir_on = "asexual", False
    else:
        raise ValueError(f"Unknown E13' arm: {arm!r}")

    vir_cfg: dict[str, Any] = {
        "enabled": True,
        "init_infected": init_infected if vir_on else 0,
        "evolution_enabled": True,
        "beta_contact": 0.32 if vir_on else 0.0,
        "env_transmission_enabled": vir_on,
    }
    events = (
        _periodic_reseed_events(horizon, reseed_interval, reseed_count)
        if vir_on
        else []
    )
    cfg = SimConfig(
        sim_seed=seed,
        horizon=horizon,
        map=MapConfig(width=map_size, height=map_size, mode="preset", preset="two_oases"),
        reproduction=ReproductionConfig(mode=repro_mode),
        population=PopulationConfig(initial_count=init_pop, pool_capacity=40_000),
        events=events,
        extensions={"virology": vir_cfg},
    )
    cfg.validate()
    return cfg


def _worker_e13_large(
    args: tuple[str, int, int, int, int, int, int | None, int],
) -> dict[str, Any]:
    arm, seed, horizon, map_size, init_pop, init_infected, reseed_interval, reseed_count = args
    cfg = _build_e13_large_config(
        arm, seed, horizon, map_size, init_pop, init_infected, reseed_interval, reseed_count
    )
    state = create_initial_state(cfg)
    hist = run(state, horizon, stop_on_extinction=True)

    tail_tick = max(1, int(0.75 * horizon))
    tail = [h for h in hist if h.tick >= tail_tick and h.n_alive > 0]
    mean_het = float(np.mean([h.ext_metrics["ext_virology_mhc_het_frac"] for h in tail])) if tail else float("nan")
    mean_ne = float(np.mean([h.ext_metrics["ext_virology_mhc_eff_alleles"] for h in tail])) if tail else float("nan")
    mean_div = float(np.mean([h.ext_metrics["ext_virology_antigen_div"] for h in tail])) if tail else float("nan")
    mean_active_tail = float(np.mean([h.ext_metrics["ext_virology_n_active"] for h in tail])) if tail else 0.0
    ep_persisted = bool(hist and hist[-1].tick >= horizon and int(hist[-1].ext_metrics["ext_virology_n_active"]) > 0)

    tot_deaths = sum(h.deaths_starvation + h.deaths_age + h.deaths_load + h.deaths_ext for h in hist)
    tot_ext = sum(h.deaths_ext for h in hist)
    ext_share = float(tot_ext / tot_deaths) if tot_deaths > 0 else 0.0

    if state.n_alive > 0:
        slots = state.alive_by_id[: state.n_alive]
        n0 = float(np.mean(state.genome[slots, GENE_NEUTRAL_0]))
        n1 = float(np.mean(state.genome[slots, GENE_NEUTRAL_1]))
    else:
        n0 = float("nan")
        n1 = float("nan")

    return {
        "arm": arm,
        "seed": seed,
        "final_pop": int(state.n_alive),
        "extinct": state.n_alive == 0,
        "epidemic_persisted": ep_persisted,
        "mean_active_tail": mean_active_tail,
        "mhc_het_tail": mean_het,
        "mhc_ne_tail": mean_ne,
        "antigen_div_tail": mean_div,
        "deaths_ext": int(tot_ext),
        "ext_death_share": ext_share,
        "mean_neutral_0": n0,
        "mean_neutral_1": n1,
    }


def run_e13_large_red_queen(
    out_dir: str | Path,
    *,
    seeds: list[int] | None = None,
    horizon: int = 2000,
    map_size: int = 128,
    init_pop: int = 800,
    init_infected: int = 30,
    reseed_interval: int | None = None,
    reseed_count: int = 15,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 12.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """E13' (V03-SCI-2): Large-scale 2x2 Red Queen & MHC balancing selection above Bartlett CCS."""
    seeds = seeds if seeds is not None else list(range(30_000, 30_030))
    arms = (
        "sexual_virology_on",
        "sexual_virology_off",
        "asexual_virology_on",
        "asexual_virology_off",
    )
    tasks = [
        (arm, s, horizon, map_size, init_pop, init_infected, reseed_interval, reseed_count)
        for arm in arms
        for s in seeds
    ]
    runner = SeriesRunner(out_dir, cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, table_format=table_format)
    rows, _ = runner.map(_worker_e13_large, tasks)

    by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[int(r["seed"])] = r

    summary: dict[str, Any] = {}
    for arm in arms:
        rlist = [by_arm[arm][s] for s in seeds]
        summary[arm] = {
            "n_seeds": len(rlist),
            "extinction_rate": round(float(np.mean([r["extinct"] for r in rlist])), 4),
            "epidemic_persistence_rate": round(float(np.mean([r["epidemic_persisted"] for r in rlist])), 4),
            "final_pop": bootstrap_ci_json([r["final_pop"] for r in rlist], seed=131),
            "mean_active_tail": bootstrap_ci_json([r["mean_active_tail"] for r in rlist], seed=131),
            "mhc_het_tail": bootstrap_ci_json([r["mhc_het_tail"] for r in rlist], seed=131),
            "mhc_ne_tail": bootstrap_ci_json([r["mhc_ne_tail"] for r in rlist], seed=131),
            "antigen_div_tail": bootstrap_ci_json([r["antigen_div_tail"] for r in rlist], seed=131),
            "ext_death_share": bootstrap_ci_json([r["ext_death_share"] for r in rlist], seed=131),
            "neutral_0_check": neutral_vs_half_test(np.asarray([r["mean_neutral_0"] for r in rlist], dtype=np.float64)),
            "neutral_1_check": neutral_vs_half_test(np.asarray([r["mean_neutral_1"] for r in rlist], dtype=np.float64)),
        }

    sex_on = [by_arm["sexual_virology_on"][s] for s in seeds]
    sex_off = [by_arm["sexual_virology_off"][s] for s in seeds]
    asex_on = [by_arm["asexual_virology_on"][s] for s in seeds]

    test_keys = (
        "sexual_on_vs_off_mhc_het",
        "sexual_on_vs_off_mhc_ne",
        "asexual_vs_sexual_ext_death_share",
        "asexual_vs_sexual_final_pop_on",
    )
    tests: dict[str, Any] = {
        "sexual_on_vs_off_mhc_het": paired_wilcoxon_summary(
            paired_diffs([r["mhc_het_tail"] for r in sex_on], [r["mhc_het_tail"] for r in sex_off])
        ),
        "sexual_on_vs_off_mhc_ne": paired_wilcoxon_summary(
            paired_diffs([r["mhc_ne_tail"] for r in sex_on], [r["mhc_ne_tail"] for r in sex_off])
        ),
        "asexual_vs_sexual_ext_death_share": paired_wilcoxon_summary(
            paired_diffs([r["ext_death_share"] for r in asex_on], [r["ext_death_share"] for r in sex_on])
        ),
        "asexual_vs_sexual_final_pop_on": paired_wilcoxon_summary(
            paired_diffs([r["final_pop"] for r in asex_on], [r["final_pop"] for r in sex_on])
        ),
    }
    tests["holm_bonferroni_alpha001"] = holm_summary(tests, test_keys, alpha=0.01)

    artifacts = runner.save_raw_table(rows)
    report = {
        "experiment": "E13_prime_large_red_queen_mhc",
        "horizon": horizon,
        "map_size": map_size,
        "init_pop": init_pop,
        "init_infected": init_infected,
        "reseed_interval": reseed_interval,
        "reseed_count": reseed_count,
        "artifacts": artifacts,
        "arms": summary,
        "tests": tests,
    }
    runner.save_manifest(report)
    return report


# ---------------------------------------------------------------------------
# E14': Large-scale Anderson-May virulence trade-off (128x128)
# ---------------------------------------------------------------------------


def _build_e14_large_config(
    arm: str,
    seed: int,
    horizon: int,
    map_size: int,
    init_infected: int,
    reseed_interval: int | None,
    reseed_count: int,
) -> SimConfig:
    scale = (map_size / 64.0) ** 2
    if arm == "dense_connected":
        preset = "uniform_control"
        r_mult = 1.25
        init_pop = max(300, int(round(300 * scale)))
    elif arm == "sparse_fragmented":
        preset = "two_oases"
        r_mult = 0.85
        init_pop = max(160, int(round(160 * scale)))
    else:
        raise ValueError(f"Unknown E14' arm: {arm!r}")

    events = _periodic_reseed_events(horizon, reseed_interval, reseed_count, virulence=0.45)
    cfg = SimConfig(
        sim_seed=seed,
        horizon=horizon,
        r_multiplier=r_mult,
        map=MapConfig(width=map_size, height=map_size, mode="preset", preset=preset),
        population=PopulationConfig(initial_count=init_pop, pool_capacity=40_000),
        events=events,
        extensions={
            "virology": {
                "enabled": True,
                "init_infected": init_infected,
                "init_virulence": 0.45,
                "evolution_enabled": True,
            }
        },
    )
    cfg.validate()
    return cfg


def _worker_e14_large(
    args: tuple[str, int, int, int, int, int | None, int],
) -> dict[str, Any]:
    arm, seed, horizon, map_size, init_infected, reseed_interval, reseed_count = args
    cfg = _build_e14_large_config(
        arm, seed, horizon, map_size, init_infected, reseed_interval, reseed_count
    )
    state = create_initial_state(cfg)
    hist = run(state, horizon, stop_on_extinction=True)

    tail_tick = max(1, int(0.75 * horizon))
    tail_len = max(1, horizon - tail_tick + 1)
    tail_hist = [h for h in hist if h.tick >= tail_tick]
    active_tail = [
        float(h.ext_metrics["ext_virology_mean_virulence"])
        for h in tail_hist
        if int(h.ext_metrics["ext_virology_n_active"]) > 0
    ]
    eq_vir = float(np.mean(active_tail)) if active_tail else float("nan")
    mean_active_tail = float(
        sum(int(h.ext_metrics["ext_virology_n_active"]) for h in tail_hist) / float(tail_len)
    )
    ep_persisted = bool(hist and hist[-1].tick >= horizon and int(hist[-1].ext_metrics["ext_virology_n_active"]) > 0)
    mean_pop_tail = float(sum(h.n_alive for h in tail_hist) / float(tail_len))

    tot_deaths = sum(h.deaths_starvation + h.deaths_age + h.deaths_load + h.deaths_ext for h in hist)
    tot_ext = sum(h.deaths_ext for h in hist)
    ext_share = float(tot_ext / tot_deaths) if tot_deaths > 0 else 0.0

    if state.n_alive > 0:
        slots = state.alive_by_id[: state.n_alive]
        n0 = float(np.mean(state.genome[slots, GENE_NEUTRAL_0]))
        n1 = float(np.mean(state.genome[slots, GENE_NEUTRAL_1]))
    else:
        n0 = float("nan")
        n1 = float("nan")

    return {
        "arm": arm,
        "seed": seed,
        "final_pop": int(state.n_alive),
        "mean_pop_tail": mean_pop_tail,
        "mean_active_tail": mean_active_tail,
        "eq_mean_virulence": eq_vir,
        "epidemic_persisted": ep_persisted,
        "ext_death_share": ext_share,
        "cum_infections": int(state.extensions["virology"].meta["cum_infections"]),
        "mean_neutral_0": n0,
        "mean_neutral_1": n1,
    }


def run_e14_large_virulence(
    out_dir: str | Path,
    *,
    seeds: list[int] | None = None,
    horizon: int = 2000,
    map_size: int = 128,
    init_infected: int = 30,
    reseed_interval: int | None = None,
    reseed_count: int = 15,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 12.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """E14' (V03-SCI-2): Virulence evolution trade-off on 128x128 above Bartlett CCS."""
    seeds = seeds if seeds is not None else list(range(31_000, 31_030))
    arms = ("dense_connected", "sparse_fragmented")
    tasks = [
        (arm, s, horizon, map_size, init_infected, reseed_interval, reseed_count)
        for arm in arms
        for s in seeds
    ]
    runner = SeriesRunner(out_dir, cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, table_format=table_format)
    rows, _ = runner.map(_worker_e14_large, tasks)

    by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[int(r["seed"])] = r

    summary: dict[str, Any] = {}
    for arm in arms:
        rlist = [by_arm[arm][s] for s in seeds]
        summary[arm] = {
            "n_seeds": len(rlist),
            "epidemic_persistence_rate": round(float(np.mean([r["epidemic_persisted"] for r in rlist])), 4),
            "mean_pop_tail": bootstrap_ci_json([r["mean_pop_tail"] for r in rlist], seed=141),
            "mean_active_tail": bootstrap_ci_json([r["mean_active_tail"] for r in rlist], seed=141),
            "eq_mean_virulence": bootstrap_ci_json([r["eq_mean_virulence"] for r in rlist], seed=141),
            "ext_death_share": bootstrap_ci_json([r["ext_death_share"] for r in rlist], seed=141),
            "cum_infections": bootstrap_ci_json([r["cum_infections"] for r in rlist], seed=141),
            "neutral_0_check": neutral_vs_half_test(np.asarray([r["mean_neutral_0"] for r in rlist], dtype=np.float64)),
            "neutral_1_check": neutral_vs_half_test(np.asarray([r["mean_neutral_1"] for r in rlist], dtype=np.float64)),
        }

    dense = [by_arm["dense_connected"][s] for s in seeds]
    sparse = [by_arm["sparse_fragmented"][s] for s in seeds]
    test_keys = ("dense_vs_sparse_eq_virulence", "dense_vs_sparse_ext_death_share")
    tests: dict[str, Any] = {
        "dense_vs_sparse_eq_virulence": paired_wilcoxon_summary(
            paired_diffs([r["eq_mean_virulence"] for r in dense], [r["eq_mean_virulence"] for r in sparse])
        ),
        "dense_vs_sparse_ext_death_share": paired_wilcoxon_summary(
            paired_diffs([r["ext_death_share"] for r in dense], [r["ext_death_share"] for r in sparse])
        ),
    }
    tests["holm_bonferroni_alpha001"] = holm_summary(tests, test_keys, alpha=0.01)

    artifacts = runner.save_raw_table(rows)
    report = {
        "experiment": "E14_prime_large_virulence_tradeoff",
        "horizon": horizon,
        "map_size": map_size,
        "init_infected": init_infected,
        "reseed_interval": reseed_interval,
        "reseed_count": reseed_count,
        "artifacts": artifacts,
        "arms": summary,
        "tests": tests,
    }
    runner.save_manifest(report)
    return report


# ---------------------------------------------------------------------------
# E15': Seasonality amplitude sweep A in {0.0, 0.35, 0.50, 0.75}
# ---------------------------------------------------------------------------

_E15_SWEEP_ARMS: tuple[tuple[str, float, float], ...] = (
    ("amp_000", 0.00, 0.0),
    ("amp_035", 0.35, 6.0),
    ("amp_050", 0.50, 6.0),
    ("amp_075", 0.75, 6.0),
)


def _build_e15_sweep_config(arm: str, amp: float, delta_t_season: float, seed: int, horizon: int) -> SimConfig:
    cfg = SimConfig(
        sim_seed=seed,
        horizon=horizon,
        map=MapConfig(width=64, height=64, mode="preset", preset="two_oases"),
        season=SeasonConfig(amplitude=amp, period=100, s_min=0.15),
        population=PopulationConfig(initial_count=200, pool_capacity=20_000),
        extensions={
            "virology": {
                "enabled": True,
                "init_infected": 12,
                "init_latency": 0.25,
                "evolution_enabled": True,
                "latency_enabled": True,
                "erv_enabled": True,
                "delta_t_season": delta_t_season,
            }
        },
    )
    cfg.validate()
    return cfg


def _worker_e15_sweep(args: tuple[str, float, float, int, int]) -> dict[str, Any]:
    arm, amp, delta_t_season, seed, horizon = args
    cfg = _build_e15_sweep_config(arm, amp, delta_t_season, seed, horizon)
    state = create_initial_state(cfg)
    hist = run(state, horizon, stop_on_extinction=True)

    tail_tick = max(1, int(0.75 * horizon))
    lat_vals: list[float] = []
    lat_shares: list[float] = []
    for h in hist:
        if h.tick < tail_tick:
            continue
        na = int(h.ext_metrics["ext_virology_n_active"])
        nl = int(h.ext_metrics["ext_virology_n_latent"])
        tot = na + nl
        if tot > 0:
            lat_vals.append(float(h.ext_metrics["ext_virology_mean_latency"]))
            lat_shares.append(float(nl / tot))

    eq_latency = float(np.mean(lat_vals)) if lat_vals else float("nan")
    latent_share_tail = float(np.mean(lat_shares)) if lat_shares else float("nan")
    reached_horizon = bool(hist and hist[-1].tick >= horizon)
    last_m = hist[-1].ext_metrics if reached_horizon else {}
    n_act_end = int(last_m.get("ext_virology_n_active", 0))
    n_lat_end = int(last_m.get("ext_virology_n_latent", 0))
    n_erv_end = int(last_m.get("ext_virology_n_erv", 0))
    ep_persisted = (n_act_end + n_lat_end) > 0

    if state.n_alive > 0:
        slots = state.alive_by_id[: state.n_alive]
        n0 = float(np.mean(state.genome[slots, GENE_NEUTRAL_0]))
        n1 = float(np.mean(state.genome[slots, GENE_NEUTRAL_1]))
    else:
        n0 = float("nan")
        n1 = float("nan")

    return {
        "arm": arm,
        "amplitude": amp,
        "delta_t_season": delta_t_season,
        "seed": seed,
        "final_pop": int(state.n_alive),
        "extinct": state.n_alive == 0,
        "n_active_final": n_act_end,
        "n_latent_final": n_lat_end,
        "n_erv_final": n_erv_end,
        "cum_erv": int(state.extensions["virology"].meta["cum_erv_integrations"]),
        "epidemic_persisted": ep_persisted,
        "eq_mean_latency": eq_latency,
        "latent_share_tail": latent_share_tail,
        "mean_neutral_0": n0,
        "mean_neutral_1": n1,
    }


def run_e15_seasonality_sweep(
    out_dir: str | Path,
    *,
    seeds: list[int] | None = None,
    horizon: int = 2000,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 12.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """E15' (V03-SCI-2): Seasonality amplitude sweep A in {0.0, 0.35, 0.50, 0.75} for latency & ERV."""
    seeds = seeds if seeds is not None else list(range(32_000, 32_030))
    tasks = [
        (arm, amp, dt, s, horizon)
        for arm, amp, dt in _E15_SWEEP_ARMS
        for s in seeds
    ]
    runner = SeriesRunner(out_dir, cpu_frac=cpu_frac, max_ram_gb=max_ram_gb, table_format=table_format)
    rows, _ = runner.map(_worker_e15_sweep, tasks)

    by_arm: dict[str, dict[int, dict[str, Any]]] = {}
    for r in rows:
        by_arm.setdefault(r["arm"], {})[int(r["seed"])] = r

    summary: dict[str, Any] = {}
    for arm, amp, dt in _E15_SWEEP_ARMS:
        rlist = [by_arm[arm][s] for s in seeds]
        summary[arm] = {
            "amplitude": amp,
            "delta_t_season": dt,
            "n_seeds": len(rlist),
            "extinction_rate": round(float(np.mean([r["extinct"] for r in rlist])), 4),
            "epidemic_persistence_rate": round(float(np.mean([r["epidemic_persisted"] for r in rlist])), 4),
            "final_pop": bootstrap_ci_json([r["final_pop"] for r in rlist], seed=151),
            "eq_mean_latency": bootstrap_ci_json([r["eq_mean_latency"] for r in rlist], seed=151),
            "latent_share_tail": bootstrap_ci_json([r["latent_share_tail"] for r in rlist], seed=151),
            "n_erv_final": bootstrap_ci_json([r["n_erv_final"] for r in rlist], seed=151),
            "cum_erv": bootstrap_ci_json([r["cum_erv"] for r in rlist], seed=151),
            "neutral_0_check": neutral_vs_half_test(np.asarray([r["mean_neutral_0"] for r in rlist], dtype=np.float64)),
            "neutral_1_check": neutral_vs_half_test(np.asarray([r["mean_neutral_1"] for r in rlist], dtype=np.float64)),
        }

    a0 = [by_arm["amp_000"][s] for s in seeds]
    a35 = [by_arm["amp_035"][s] for s in seeds]
    a50 = [by_arm["amp_050"][s] for s in seeds]
    a75 = [by_arm["amp_075"][s] for s in seeds]

    test_keys = (
        "amp_035_vs_000_latency",
        "amp_050_vs_000_latency",
        "amp_075_vs_000_latency",
        "amp_035_vs_000_latent_share",
        "amp_050_vs_000_latent_share",
        "amp_050_vs_075_persistence_mcnemar",
    )
    tests: dict[str, Any] = {
        "amp_035_vs_000_latency": paired_wilcoxon_summary(
            paired_diffs([r["eq_mean_latency"] for r in a35], [r["eq_mean_latency"] for r in a0])
        ),
        "amp_050_vs_000_latency": paired_wilcoxon_summary(
            paired_diffs([r["eq_mean_latency"] for r in a50], [r["eq_mean_latency"] for r in a0])
        ),
        "amp_075_vs_000_latency": paired_wilcoxon_summary(
            paired_diffs([r["eq_mean_latency"] for r in a75], [r["eq_mean_latency"] for r in a0])
        ),
        "amp_035_vs_000_latent_share": paired_wilcoxon_summary(
            paired_diffs([r["latent_share_tail"] for r in a35], [r["latent_share_tail"] for r in a0])
        ),
        "amp_050_vs_000_latent_share": paired_wilcoxon_summary(
            paired_diffs([r["latent_share_tail"] for r in a50], [r["latent_share_tail"] for r in a0])
        ),
        "amp_050_vs_075_persistence_mcnemar": mcnemar_exact(
            [bool(r["epidemic_persisted"]) for r in a75],
            [bool(r["epidemic_persisted"]) for r in a50],
        ),
    }
    tests["holm_bonferroni_alpha001"] = holm_summary(tests, test_keys, alpha=0.01)

    artifacts = runner.save_raw_table(rows)
    report = {
        "experiment": "E15_prime_seasonality_sweep",
        "horizon": horizon,
        "artifacts": artifacts,
        "arms": summary,
        "tests": tests,
    }
    runner.save_manifest(report)
    return report


# ---------------------------------------------------------------------------
# E16': Extended-horizon DFE Purging + Meltdown + Genetic Rescue
# ---------------------------------------------------------------------------


def run_e16_long_dfe_rescue(
    out_dir: str | Path,
    *,
    seeds: list[int] | None = None,
    map_seed: int = 2026,
    horizon: int = 4000,
    branch_tick: int = 2800,
    cpu_frac: float = 0.8,
    max_ram_gb: float = 12.0,
    table_format: str | None = None,
) -> dict[str, Any]:
    """E16' (V03-SCI-2): Extended horizon (branch_tick=2800, horizon=4000) DFE Meltdown & Genetic Rescue."""
    seeds = seeds if seeds is not None else list(range(33_000, 33_030))
    return run_e16_dfe_rescue(
        out_dir,
        seeds=seeds,
        map_seed=map_seed,
        horizon=horizon,
        branch_tick=branch_tick,
        cpu_frac=cpu_frac,
        max_ram_gb=max_ram_gb,
        table_format=table_format,
    )
