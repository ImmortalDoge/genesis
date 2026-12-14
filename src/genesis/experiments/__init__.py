"""Modular Genesis experiment package (ENG-05) with full backward-compatible public API."""

from genesis.experiments.benchmarks import run_benchmarks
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
    "run_isolated_island",
    "tost_equivalence",
    "within_run_permutation_p",
]
