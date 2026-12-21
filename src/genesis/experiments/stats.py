"""Epoch 1 statistical helpers: re-exports `genesis.platform.stats` + Epoch-1-specific checks."""

from __future__ import annotations

from typing import Any

from genesis.platform.stats import (
    _standardized_diff,
    _summarize_paired_wilcoxon,
    _trajectory_quantiles,
    bootstrap_ci,
    bootstrap_ci_json,
    compute_recovery_time,
    holm_bonferroni,
    holm_summary,
    kaplan_meier_median,
    mcnemar_exact,
    neutral_vs_half_test,
    paired_diffs,
    paired_wilcoxon_summary,
    tost_equivalence,
    within_run_permutation_p,
)


def _summarize_demographics(hist: list[Any], horizon: int) -> dict[str, Any]:
    tot_births = sum(h.births for h in hist)
    tot_starv = sum(h.deaths_starvation for h in hist)
    tot_age = sum(h.deaths_age for h in hist)
    tot_load = sum(getattr(h, "deaths_load", 0) for h in hist)
    tot_ext = sum(getattr(h, "deaths_ext", 0) for h in hist)
    tot_deaths = tot_starv + tot_age + tot_load + tot_ext
    tot_death_age = sum(h.death_age_sum for h in hist)
    final_gen = hist[-1].mean_generation if hist else 0.0
    return {
        "total_births": tot_births,
        "total_deaths": tot_deaths,
        "starvation_death_share": round(tot_starv / tot_deaths, 4) if tot_deaths > 0 else None,
        "age_death_share": round(tot_age / tot_deaths, 4) if tot_deaths > 0 else None,
        "load_death_share": round(tot_load / tot_deaths, 4) if tot_deaths > 0 else None,
        "ext_death_share": round(tot_ext / tot_deaths, 4) if tot_deaths > 0 else None,
        "mean_age_at_death": round(tot_death_age / tot_deaths, 2) if tot_deaths > 0 else None,
        "final_mean_generation": round(final_gen, 2),
        "mean_generation_time_ticks": round(horizon / final_gen, 2) if final_gen > 0 else None,
    }


def compare_active_extensions(
    manifest_a: dict[str, Any],
    manifest_b: dict[str, Any],
    *,
    check_config_hash: bool = True,
    raise_on_mismatch: bool = True,
) -> dict[str, Any]:
    """Compare ADR-0003 `active_extensions` manifests between two runs/branches (ADR-0003 §3.7)."""
    def _norm(m: dict[str, Any]) -> dict[str, dict[str, Any]]:
        raw = m.get("active_extensions") or []
        return {
            str(item["name"]): {
                "ext_id": int(item["ext_id"]),
                "version": str(item.get("version", "")),
                "state_schema_version": str(item.get("state_schema_version", "")),
                "config_sha256": str(item.get("config_sha256", "")),
            }
            for item in raw
        }

    ext_a = _norm(manifest_a)
    ext_b = _norm(manifest_b)
    only_a = sorted(set(ext_a.keys()) - set(ext_b.keys()))
    only_b = sorted(set(ext_b.keys()) - set(ext_a.keys()))
    differing: list[str] = []
    for name in sorted(set(ext_a.keys()) & set(ext_b.keys())):
        a_info, b_info = ext_a[name], ext_b[name]
        keys_to_check = ("ext_id", "version", "state_schema_version")
        if check_config_hash:
            keys_to_check = (*keys_to_check, "config_sha256")
        if any(a_info[k] != b_info[k] for k in keys_to_check):
            differing.append(name)

    matched = not (only_a or only_b or differing)
    report = {
        "matched": matched,
        "only_in_a": only_a,
        "only_in_b": only_b,
        "differing": differing,
    }
    if not matched and raise_on_mismatch:
        raise ValueError(
            f"Active extensions mismatch between paired runs: "
            f"only_in_a={only_a}, only_in_b={only_b}, differing={differing}."
        )
    return report


__all__ = [
    "_standardized_diff",
    "_summarize_demographics",
    "_summarize_paired_wilcoxon",
    "_trajectory_quantiles",
    "bootstrap_ci",
    "bootstrap_ci_json",
    "compare_active_extensions",
    "compute_recovery_time",
    "holm_bonferroni",
    "holm_summary",
    "kaplan_meier_median",
    "mcnemar_exact",
    "neutral_vs_half_test",
    "paired_diffs",
    "paired_wilcoxon_summary",
    "tost_equivalence",
    "within_run_permutation_p",
]
