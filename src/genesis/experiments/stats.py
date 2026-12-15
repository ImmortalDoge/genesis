"""Statistical hypothesis tests, bootstrap CIs, survival curves, and demographic summaries."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats as sp_stats


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        if val > running_max:
            running_max = val
        adjusted[orig_idx] = running_max
    return adjusted


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the median."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    meds = np.median(arr[idx], axis=1)
    lo, hi = np.quantile(meds, [alpha / 2.0, 1.0 - alpha / 2.0])
    return (float(lo), float(hi))


def mcnemar_exact(extinct_ctrl: list[bool], extinct_shock: list[bool]) -> dict[str, Any]:
    """Exact binomial McNemar test on paired binary extinction outcomes."""
    b = sum(1 for c, s in zip(extinct_ctrl, extinct_shock) if (not c) and s)
    c = sum(1 for c, s in zip(extinct_ctrl, extinct_shock) if c and (not s))
    n_disc = b + c
    if n_disc == 0:
        p = 1.0
    else:
        p = float(sp_stats.binomtest(min(b, c), n_disc, 0.5, alternative="two-sided").pvalue)
    return {
        "b_ctrl_alive_shock_extinct": b,
        "c_ctrl_extinct_shock_alive": c,
        "n_discordant": n_disc,
        "p_value": p,
        "note": "low power when discordant pairs are rare" if n_disc < 10 else "ok",
    }


def compute_recovery_time(
    ctrl_pop: np.ndarray,
    shock_pop: np.ndarray,
    shock_end_idx: int,
    threshold: float = 0.9,
    window: int = 20,
    horizon: int = 500,
) -> dict[str, Any]:
    """Compute censored recovery_time relative to control trajectory."""
    end = min(len(ctrl_pop), len(shock_pop), shock_end_idx + horizon)
    if shock_end_idx >= end:
        return {"status": "invalid", "time": None, "recovered": False}
    if ctrl_pop[end - 1] == 0:
        return {"status": "control_extinct", "time": None, "recovered": False}

    streak = 0
    for i in range(shock_end_idx, end):
        if ctrl_pop[i] > 0 and shock_pop[i] >= threshold * ctrl_pop[i]:
            streak += 1
            if streak >= window:
                rec_t = (i - window + 1) - shock_end_idx
                return {"status": "recovered", "time": int(rec_t), "recovered": True}
        else:
            streak = 0

    return {
        "status": "extinct" if shock_pop[end - 1] == 0 else "censored",
        "time": int(end - shock_end_idx),
        "recovered": False,
    }


def kaplan_meier_median(times: list[int], recovered: list[bool]) -> float | None:
    """Kaplan-Meier median time to recovery with right censoring."""
    if not times:
        return None
    pairs = sorted(zip(times, recovered), key=lambda x: x[0])
    n_at_risk = len(pairs)
    surv = 1.0
    i = 0
    while i < len(pairs):
        t = pairs[i][0]
        d = 0
        c = 0
        while i < len(pairs) and pairs[i][0] == t:
            if pairs[i][1]:
                d += 1
            else:
                c += 1
            i += 1
        if d > 0 and n_at_risk > 0:
            surv *= 1.0 - d / n_at_risk
            if surv <= 0.5:
                return float(t)
        n_at_risk -= d + c
    return None


def tost_equivalence(a: np.ndarray, b: np.ndarray, delta_eq: float) -> dict[str, Any]:
    """Two One-Sided Tests (Welch TOST) for equivalence within [-delta_eq, +delta_eq]."""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    diff = float(np.mean(x) - np.mean(y))
    se = float(np.sqrt(np.var(x, ddof=1) / len(x) + np.var(y, ddof=1) / len(y)))
    if se == 0.0:
        p = 0.0 if abs(diff) < delta_eq else 1.0
        return {
            "diff": diff,
            "ci95_diff": [diff, diff],
            "delta_eq": float(delta_eq),
            "p_tost": p,
            "equivalent": abs(diff) < delta_eq,
        }

    v1 = np.var(x, ddof=1) / len(x)
    v2 = np.var(y, ddof=1) / len(y)
    df = float(((v1 + v2) ** 2) / ((v1**2) / (len(x) - 1) + (v2**2) / (len(y) - 1)))

    t_crit = float(sp_stats.t.ppf(0.975, df))
    ci95 = [round(diff - t_crit * se, 6), round(diff + t_crit * se, 6)]

    t1 = (diff + delta_eq) / se
    t2 = (diff - delta_eq) / se
    p1 = float(sp_stats.t.sf(t1, df))
    p2 = float(sp_stats.t.cdf(t2, df))
    p_tost = max(p1, p2)
    return {
        "diff": round(diff, 6),
        "ci95_diff": ci95,
        "delta_eq": float(delta_eq),
        "p_tost": p_tost,
        "equivalent": p_tost < 0.01,
    }


def neutral_vs_half_test(values: np.ndarray, delta_eq: float = 0.05) -> dict[str, Any]:
    """Test whether per-seed neutral gene means deviate from 0.5 (Wilcoxon + 1-sample TOST)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if arr.size < 3:
        return {"n": int(arr.size), "mean": None, "median": None, "p_wilcoxon_vs_05": None, "p_tost_05": None}
    centered = arr - 0.5
    p_wilc = (
        float(sp_stats.wilcoxon(centered, alternative="two-sided").pvalue)
        if np.any(centered != 0.0)
        else 1.0
    )
    mean_v = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / np.sqrt(arr.size))
    df = arr.size - 1
    if se > 0:
        t1 = (mean_v - 0.5 + delta_eq) / se
        t2 = (mean_v - 0.5 - delta_eq) / se
        p_tost = max(float(sp_stats.t.sf(t1, df)), float(sp_stats.t.cdf(t2, df)))
    else:
        p_tost = 0.0 if abs(mean_v - 0.5) < delta_eq else 1.0
    return {
        "n": int(arr.size),
        "mean": round(mean_v, 4),
        "median": round(float(np.median(arr)), 4),
        "ci95_median": [round(x, 4) for x in bootstrap_ci(arr, n_boot=5000, seed=19)],
        "p_wilcoxon_vs_05": p_wilc,
        "delta_eq": delta_eq,
        "p_tost_05": p_tost,
        "equivalent_to_05": p_tost < 0.01,
    }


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


def _standardized_diff(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    pooled = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    if pooled <= 1e-12:
        return 0.0
    return float((np.mean(b) - np.mean(a)) / pooled)


def within_run_permutation_p(
    values: np.ndarray,
    is_group_b: np.ndarray,
    n_perm: int = 2000,
    seed: int = 0,
) -> float:
    """Two-sided permutation test of standardized difference D = (mean_B - mean_A) / s_pooled."""
    rng = np.random.default_rng(seed)
    obs = _standardized_diff(values[~is_group_b], values[is_group_b])
    if np.isnan(obs):
        return float("nan")
    n = len(values)
    n_b = int(np.sum(is_group_b))
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        d = _standardized_diff(values[perm[n_b:]], values[perm[:n_b]])
        if abs(d) >= abs(obs):
            count += 1
    return (count + 1) / (n_perm + 1)


def _summarize_paired_wilcoxon(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    raw_ps: list[float] = []
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        valid = vals[~np.isnan(vals)]
        if len(valid) >= 3 and np.any(valid != 0.0):
            p = float(sp_stats.wilcoxon(valid, alternative="two-sided").pvalue)
        else:
            p = 1.0
        raw_ps.append(p)
        res[k] = {
            "n_valid": int(len(valid)),
            "median": round(float(np.median(valid)), 5) if len(valid) else None,
            "ci95": [round(x, 5) for x in bootstrap_ci(valid, n_boot=5000, seed=13)] if len(valid) else None,
            "p_raw": p,
        }
    for k, p_adj in zip(keys, holm_bonferroni(raw_ps)):
        res[k]["p_holm"] = p_adj
    return res


def _trajectory_quantiles(mat: np.ndarray, stride: int = 5) -> dict[str, list[float]]:
    sub = mat[:, ::stride]
    return {
        "ticks": [int(401 + i * stride) for i in range(sub.shape[1])],
        "median": [round(float(x), 1) for x in np.median(sub, axis=0)],
        "q25": [round(float(x), 1) for x in np.quantile(sub, 0.25, axis=0)],
        "q75": [round(float(x), 1) for x in np.quantile(sub, 0.75, axis=0)],
    }


def paired_wilcoxon_summary(diffs: list[float], seed: int = 42) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test + bootstrap median 95% CI on paired differences."""
    arr = np.asarray([d for d in diffs if not np.isnan(d)], dtype=np.float64)
    if arr.size < 3:
        return {"n": int(arr.size), "median": None, "mean": None, "ci95_median": None, "p_raw": None}
    p_raw = float(sp_stats.wilcoxon(arr, alternative="two-sided").pvalue) if np.any(arr != 0.0) else 1.0
    ci = bootstrap_ci(arr, n_boot=5000, seed=seed)
    return {
        "n": int(arr.size),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "ci95_median": [round(ci[0], 4), round(ci[1], 4)],
        "p_raw": p_raw,
    }


def bootstrap_ci_json(
    vals: list[float | int],
    *,
    n_boot: int = 5000,
    seed: int = 0,
) -> list[float] | None:
    """JSON-safe rounded 95% bootstrap CI of the median (returns None if no valid finite values)."""
    lo, hi = bootstrap_ci(np.asarray(vals, dtype=np.float64), n_boot=n_boot, seed=seed)
    if np.isnan(lo) or np.isnan(hi):
        return None
    return [round(lo, 4), round(hi, 4)]


def paired_diffs(a: list[float | int], b: list[float | int]) -> list[float]:
    """Element-wise paired differences `a[i] - b[i]` preserving NaN for missing pairs."""
    return [float(x) - float(y) for x, y in zip(a, b)]


def holm_summary(
    tests: dict[str, Any],
    keys: tuple[str, ...],
    *,
    alpha: float = 0.01,
) -> dict[str, Any]:
    """Apply Holm-Bonferroni correction across named test entries containing `p_raw` or `p_value`."""
    raw_ps: list[float] = []
    for k in keys:
        t = tests[k]
        p = t.get("p_raw") if "p_raw" in t else t.get("p_value")
        raw_ps.append(1.0 if (p is None or np.isnan(p)) else float(p))
    adj = holm_bonferroni(raw_ps)
    return {
        "alpha": alpha,
        "adjusted": {k: {"p_holm": round(p, 6), "significant": bool(p < alpha)} for k, p in zip(keys, adj)},
    }
