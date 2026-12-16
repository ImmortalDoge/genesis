"""Modular Genesis experiment package (ENG-05) with full backward-compatible public API."""

from genesis.experiments.benchmarks import run_benchmarks, run_ext_benchmarks
from genesis.experiments.block_b import run_b1_ablation, run_b2_behavior_sweep
from genesis.experiments.e1_calibration import (
    run_e1_calibration,
    run_e1_extinction_boundary,
)
from genesis.experiments.e2_selection import run_e2_prime_gradient, run_e2_selection
from genesis.experiments.e3_drought import run_e3_drought, run_e3_prime_drought_deep
from genesis.experiments.e4_order import run_e4_order_sensitivity
from genesis.experiments.e8_inbreeding import run_e8_inbreeding
from genesis.experiments.e9_repro_strategy import run_e9_repro_strategy
from genesis.experiments.e10_pheromones import run_e10_pheromones
from genesis.experiments.e11_aging_grandmother import run_e11_aging_grandmother
from genesis.experiments.e12_virology_island import run_e12_virology_island
from genesis.experiments.e13_red_queen_mhc import run_e13_red_queen_mhc
from genesis.experiments.e14_virulence_tradeoff import run_e14_virulence_tradeoff
from genesis.experiments.e15_latency_seasonality import run_e15_latency_seasonality
from genesis.experiments.e16_dfe_rescue import run_e16_dfe_rescue
from genesis.experiments.e17_mullers_ratchet import run_e17_mullers_ratchet
from genesis.experiments.runner import (
    SeriesRunner,
    compute_safe_workers,
    execute_single_run,
)
from genesis.experiments.stats import (
    bootstrap_ci,
    compute_recovery_time,
    holm_bonferroni,
    kaplan_meier_median,
    mcnemar_exact,
    neutral_vs_half_test,
    paired_wilcoxon_summary,
    tost_equivalence,
    within_run_permutation_p,
)
from genesis.experiments.v01b_studies import run_climate_ab, run_isolated_island
from genesis.experiments.v03_followup import (
    run_e13_large_red_queen,
    run_e14_large_virulence,
    run_e15_seasonality_sweep,
    run_e16_long_dfe_rescue,
)

__all__ = [
    "SeriesRunner",
    "bootstrap_ci",
    "compute_recovery_time",
    "compute_safe_workers",
    "execute_single_run",
    "holm_bonferroni",
    "kaplan_meier_median",
    "mcnemar_exact",
    "neutral_vs_half_test",
    "paired_wilcoxon_summary",
    "run_b1_ablation",
    "run_b2_behavior_sweep",
    "run_benchmarks",
    "run_climate_ab",
    "run_e1_calibration",
    "run_e1_extinction_boundary",
    "run_e2_prime_gradient",
    "run_e2_selection",
    "run_e3_drought",
    "run_e3_prime_drought_deep",
    "run_e4_order_sensitivity",
    "run_e8_inbreeding",
    "run_e9_repro_strategy",
    "run_e10_pheromones",
    "run_e11_aging_grandmother",
    "run_e12_virology_island",
    "run_e13_large_red_queen",
    "run_e13_red_queen_mhc",
    "run_e14_large_virulence",
    "run_e14_virulence_tradeoff",
    "run_e15_latency_seasonality",
    "run_e15_seasonality_sweep",
    "run_e16_dfe_rescue",
    "run_e16_long_dfe_rescue",
    "run_e17_mullers_ratchet",
    "run_ext_benchmarks",
    "run_isolated_island",
    "tost_equivalence",
    "within_run_permutation_p",
]
