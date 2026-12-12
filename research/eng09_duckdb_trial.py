"""ENG-09 TRIAL: DuckDB cross-series SQL analytics on runs/*.parquet + scipy.sparse CSR graph eval for v0.2."""

from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order, connected_components

from genesis.analytics import query_parquet_duckdb, write_table_artifacts
from genesis.config import MapConfig, SimConfig
from genesis.experiments import execute_single_run, run_climate_ab, run_isolated_island
from genesis.storage import METRICS_COLUMNS


def _median_ms(fn, repeats: int = 7) -> tuple[float, Any]:
    out = None
    # 1 warmup
    out = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(times), 3), out


def build_real_trial_archive(base_dir: Path) -> dict[str, Any]:
    """Generate real Genesis multi-series Parquet (zstd) + CSV tables via ENG-05 SeriesRunner."""
    base_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Warming (+6C) & Cooling (-6C) paired climate A/B series (10 seeds each, CSV + Parquet)
    seeds_ab = list(range(8000, 8010))
    run_climate_ab(
        base_dir / "climate_warming",
        seeds=seeds_ab,
        delta_t=6.0,
        table_format="both",
    )
    run_climate_ab(
        base_dir / "climate_cooling",
        seeds=seeds_ab,
        delta_t=-6.0,
        table_format="both",
    )

    # 2. Isolated island series (10 seeds, 800 ticks, CSV + Parquet)
    seeds_isl = list(range(8100, 8110))
    run_isolated_island(
        base_dir / "isolated_island",
        seeds=seeds_isl,
        horizon=800,
        table_format="both",
    )

    # 3. 10 full per-tick runs (10 x 1,000 = 10,000 real tick rows, both CSV and Parquet)
    ticks_dir = base_dir / "ticks"
    all_tick_rows: list[dict[str, Any]] = []
    for s in seeds_ab:
        cfg = SimConfig(
            sim_seed=s,
            horizon=1000,
            map=MapConfig(mode="procedural", map_seed=42, width=64, height=64),
        )
        run_out = ticks_dir / f"seed_{s}"
        _, rows, _ = execute_single_run(
            cfg,
            run_dir=run_out,
            experiment_id=f"eng09_seed_{s}",
            output_format="both",
        )
        for r in rows:
            all_tick_rows.append({"seed": s, **r})

    # 4. Write combined 200,000-row archive table (20x replication with distinct run_id) for scale benchmark
    scale_dir = base_dir / "scale_200k"
    scale_dir.mkdir(parents=True, exist_ok=True)
    df_10k = pl.DataFrame(
        [
            {k: (None if v == "" else v) for k, v in r.items()}
            for r in all_tick_rows
        ],
        infer_schema_length=len(all_tick_rows),
    )
    frames_200k = [df_10k.with_columns(pl.lit(rep).alias("replica_id")) for rep in range(20)]
    df_200k = pl.concat(frames_200k)
    pq_200k = scale_dir / "archive_200k.parquet"
    csv_200k = scale_dir / "archive_200k.csv"
    df_200k.write_parquet(pq_200k, compression="zstd")
    df_200k.write_csv(csv_200k)

    # Measure disk sizes
    real_pq_bytes = sum(p.stat().st_size for p in base_dir.rglob("*.parquet") if "scale_200k" not in p.parts)
    real_csv_bytes = sum(p.stat().st_size for p in base_dir.rglob("*.csv") if "scale_200k" not in p.parts)

    return {
        "generation_sec": round(time.perf_counter() - t0, 2),
        "real_archive_parquet_kb": round(real_pq_bytes / 1024.0, 1),
        "real_archive_csv_kb": round(real_csv_bytes / 1024.0, 1),
        "real_compression_ratio": round(real_csv_bytes / max(real_pq_bytes, 1), 2),
        "scale_200k_rows": df_200k.height,
        "scale_200k_parquet_mb": round(pq_200k.stat().st_size / (1024 * 1024), 2),
        "scale_200k_csv_mb": round(csv_200k.stat().st_size / (1024 * 1024), 2),
        "scale_200k_ratio": round(csv_200k.stat().st_size / max(pq_200k.stat().st_size, 1), 2),
    }


def run_duckdb_cross_series_queries(base_dir: Path) -> dict[str, Any]:
    """Execute 4 realistic cross-series SQL queries via DuckDB + benchmark vs Polars & csv.DictReader."""
    b = base_dir.resolve().as_posix()

    # Q1: Cross-series climate A/B symmetry (warming +6C vs cooling -6C in ONE glob query)
    q1_sql = f"""
        SELECT
            CASE
                WHEN delta_t > 0 THEN 'warming_+6C'
                ELSE 'cooling_-6C'
            END AS regime,
            COUNT(*) AS n_seeds,
            ROUND(AVG(delta_pop_shock_end), 2) AS mean_d_pop,
            ROUND(AVG(delta_mean_y_shock_end), 3) AS mean_d_mean_y,
            ROUND(MEDIAN(delta_mean_y_shock_end), 3) AS median_d_mean_y,
            ROUND(AVG(delta_e_max_shock_end), 3) AS mean_d_e_max,
            ROUND(AVG(delta_r_cont_shock_end), 3) AS mean_d_r_cont,
            ROUND(AVG(delta_mobility_shock_end), 4) AS mean_d_mobility,
            SUM(CASE WHEN extinct_shock THEN 1 ELSE 0 END) AS shock_extinct_cnt,
            ROUND(AVG(recovery_time) FILTER (WHERE recovered), 1) AS mean_recovery_ticks
        FROM read_parquet('{b}/climate_*/runs.parquet', filename=true)
        GROUP BY 1
        ORDER BY 1
    """
    q1_ms, q1_rows = _median_ms(lambda: query_parquet_duckdb(q1_sql))

    # Q2: Cross-run seasonal winter trough vs summer peak over 10 per-tick Parquet files (10,000 rows)
    q2_sql = f"""
        WITH tagged AS (
            SELECT
                CASE
                    WHEN (tick % 100) BETWEEN 10 AND 40 THEN 'summer_peak'
                    WHEN (tick % 100) BETWEEN 60 AND 90 THEN 'winter_trough'
                    ELSE 'transition'
                END AS season_phase,
                n_alive,
                total_food,
                act_forage,
                act_move,
                act_reproduce,
                act_rest,
                (act_forage + act_move + act_reproduce + act_rest) AS act_tot
            FROM read_parquet('{b}/ticks/*/metrics.parquet', filename=true)
            WHERE tick >= 200
        )
        SELECT
            season_phase,
            COUNT(*) AS n_tick_rows,
            ROUND(AVG(n_alive), 1) AS mean_pop,
            ROUND(AVG(total_food), 1) AS mean_food,
            ROUND(100.0 * SUM(act_forage) / NULLIF(SUM(act_tot), 0), 2) AS pct_forage,
            ROUND(100.0 * SUM(act_move) / NULLIF(SUM(act_tot), 0), 2) AS pct_move,
            ROUND(100.0 * SUM(act_reproduce) / NULLIF(SUM(act_tot), 0), 2) AS pct_repro,
            ROUND(100.0 * SUM(act_rest) / NULLIF(SUM(act_tot), 0), 2) AS pct_rest
        FROM tagged
        WHERE season_phase != 'transition'
        GROUP BY 1
        ORDER BY 1
    """
    q2_ms, q2_rows = _median_ms(lambda: query_parquet_duckdb(q2_sql))

    # Q3: Isolated island divergence + window-function ranking of top-3 extreme drift seeds
    q3_sql = f"""
        WITH ranked AS (
            SELECT
                seed,
                mainland_pop,
                island_pop,
                cross_migrations,
                ROUND(mainland_e_max, 2) AS mainland_e_max,
                ROUND(island_e_max, 2) AS island_e_max,
                ROUND(ABS(delta_e_max), 3) AS abs_d_e_max,
                ROUND(ABS(delta_r_cont), 3) AS abs_d_r_cont,
                ROUND(ABS(delta_mobility), 4) AS abs_d_mobility,
                RANK() OVER (ORDER BY ABS(delta_e_max) DESC) AS rnk_e_max
            FROM read_parquet('{b}/isolated_island/runs.parquet')
            WHERE mainland_pop > 0 AND island_pop > 0
        )
        SELECT * FROM ranked WHERE rnk_e_max <= 3 ORDER BY rnk_e_max
    """
    q3_ms, q3_rows = _median_ms(lambda: query_parquet_duckdb(q3_sql))

    # Q4: Cross-table JOIN between climate_warming per-run summary and per-tick baseline trajectory
    q4_sql = f"""
        WITH base_traj AS (
            SELECT
                CAST(regexp_extract(filename, 'seed_([0-9]+)', 1) AS BIGINT) AS seed,
                MIN(n_alive) AS min_pop_baseline,
                MAX(n_alive) AS max_pop_baseline,
                ROUND(AVG(n_alive), 1) AS avg_pop_baseline
            FROM read_parquet('{b}/ticks/*/metrics.parquet', filename=true)
            WHERE tick >= 400
            GROUP BY 1
        )
        SELECT
            c.seed,
            b.avg_pop_baseline,
            b.min_pop_baseline,
            c.delta_pop_shock_end AS warming_d_pop,
            ROUND(c.delta_mean_y_shock_end, 3) AS warming_d_mean_y
        FROM read_parquet('{b}/climate_warming/runs.parquet') c
        JOIN base_traj b ON c.seed = b.seed
        ORDER BY c.delta_mean_y_shock_end ASC
        LIMIT 5
    """
    q4_ms, q4_rows = _median_ms(lambda: query_parquet_duckdb(q4_sql))

    # Scale benchmark (200,000 rows): DuckDB Parquet vs Polars Lazy Parquet vs Polars CSV vs Python csv.DictReader
    pq_200k = (base_dir / "scale_200k" / "archive_200k.parquet").resolve().as_posix()
    csv_200k = (base_dir / "scale_200k" / "archive_200k.csv").resolve()

    bench_sql = f"""
        SELECT
            seed,
            COUNT(*) AS n_rows,
            AVG(n_alive) AS mean_pop,
            AVG(mean_storage) AS mean_storage,
            AVG(total_food) AS mean_food
        FROM read_parquet('{pq_200k}')
        WHERE tick >= 400 AND n_alive > 0
        GROUP BY seed
        ORDER BY seed
    """
    duck_200k_ms, duck_res = _median_ms(lambda: query_parquet_duckdb(bench_sql))

    def _polars_pq():
        return (
            pl.scan_parquet(pq_200k)
            .filter((pl.col("tick") >= 400) & (pl.col("n_alive") > 0))
            .group_by("seed")
            .agg(
                pl.len().alias("n_rows"),
                pl.col("n_alive").mean().alias("mean_pop"),
                pl.col("mean_storage").mean().alias("mean_storage"),
                pl.col("total_food").mean().alias("mean_food"),
            )
            .sort("seed")
            .collect()
        )

    def _polars_csv():
        return (
            pl.scan_csv(csv_200k)
            .filter((pl.col("tick") >= 400) & (pl.col("n_alive") > 0))
            .group_by("seed")
            .agg(
                pl.len().alias("n_rows"),
                pl.col("n_alive").mean().alias("mean_pop"),
                pl.col("mean_storage").mean().alias("mean_storage"),
                pl.col("total_food").mean().alias("mean_food"),
            )
            .sort("seed")
            .collect()
        )

    def _python_csv():
        acc: dict[int, list[float]] = {}
        with open(csv_200k, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                t = int(row["tick"])
                na = int(row["n_alive"])
                if t >= 400 and na > 0:
                    s = int(row["seed"])
                    st = acc.setdefault(s, [0.0, 0.0, 0.0, 0.0])
                    st[0] += 1.0
                    st[1] += na
                    ms = row["mean_storage"]
                    st[2] += float(ms) if ms else 0.0
                    st[3] += float(row["total_food"])
        return {s: (v[0], v[1] / v[0], v[2] / v[0], v[3] / v[0]) for s, v in sorted(acc.items())}

    pl_pq_ms, pl_pq_df = _median_ms(_polars_pq)
    pl_csv_ms, _ = _median_ms(_polars_csv)
    py_csv_ms, _ = _median_ms(_python_csv, repeats=3)

    # Sanity consistency check between DuckDB and Polars
    assert len(duck_res) == pl_pq_df.height == 10
    assert abs(duck_res[0]["mean_pop"] - float(pl_pq_df["mean_pop"][0])) < 1e-6

    return {
        "q1_climate_symmetry": {"median_ms": q1_ms, "rows": q1_rows},
        "q2_seasonal_trough": {"median_ms": q2_ms, "rows": q2_rows},
        "q3_island_ranking": {"median_ms": q3_ms, "rows": q3_rows},
        "q4_cross_table_join": {"median_ms": q4_ms, "rows": q4_rows},
        "scale_200k_benchmark_ms": {
            "duckdb_parquet": duck_200k_ms,
            "polars_lazy_parquet": pl_pq_ms,
            "polars_lazy_csv": pl_csv_ms,
            "python_csv_dictreader": py_csv_ms,
            "duckdb_vs_py_csv_speedup": round(py_csv_ms / max(duck_200k_ms, 0.01), 1),
            "duckdb_vs_polars_csv_speedup": round(pl_csv_ms / max(duck_200k_ms, 0.01), 1),
        },
    }


def benchmark_scipy_sparse_csr_for_v02() -> list[dict[str, Any]]:
    """ENG-09 Part 2: Evaluate scipy.sparse CSR for v0.2 IBD pedigree DAG & Epoch 2 trade/trust graphs."""
    rng = np.random.default_rng(42)
    results = []
    for n in (1_000, 10_000, 50_000):
        # 1. Realistic trade/kin graph (average degree ~6)
        deg = 6
        m_edges = n * deg
        src = rng.integers(0, n, size=m_edges, dtype=np.int32)
        dst = rng.integers(0, n, size=m_edges, dtype=np.int32)
        w = rng.random(m_edges, dtype=np.float64)

        build_ms, csr = _median_ms(lambda: sp.csr_matrix((w, (src, dst)), shape=(n, n)), repeats=5)
        vec = rng.random(n, dtype=np.float64)
        matvec_ms, _ = _median_ms(lambda: csr @ vec, repeats=7)
        cc_ms, (n_cc, _) = _median_ms(lambda: connected_components(csr, directed=False), repeats=5)

        # 2. Realistic sexual-reproduction pedigree DAG (2 parents per agent after founders)
        founders = max(100, n // 50)
        child_ids = np.arange(founders, n, dtype=np.int32)
        p_a = rng.integers(0, child_ids, dtype=np.int32)
        p_b = rng.integers(0, child_ids, dtype=np.int32)
        ped_rows = np.concatenate([child_ids, child_ids])
        ped_cols = np.concatenate([p_a, p_b])
        ped_data = np.full(ped_rows.shape[0], 0.5, dtype=np.float64)
        ped_csr = sp.csr_matrix((ped_data, (ped_rows, ped_cols)), shape=(n, n))

        # 100 ancestor-BFS queries (e.g. computing local IBD kinship for 100 mating pairs)
        sample_nodes = rng.integers(founders, n, size=100, dtype=np.int32)

        def _batch_bfs_ancestors():
            tot = 0
            for u in sample_nodes:
                order = breadth_first_order(ped_csr, int(u), directed=True, return_predecessors=False)
                tot += order.size
            return tot

        bfs100_ms, tot_anc = _median_ms(_batch_bfs_ancestors, repeats=3)
        csr_ram_mb = (csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes) / (1024 * 1024)
        ped_ram_mb = (ped_csr.data.nbytes + ped_csr.indices.nbytes + ped_csr.indptr.nbytes) / (1024 * 1024)

        results.append(
            {
                "n_agents": n,
                "trade_edges": m_edges,
                "csr_ram_mb": round(csr_ram_mb, 3),
                "csr_build_ms": build_ms,
                "csr_matvec_ms": matvec_ms,
                "csgraph_cc_ms": cc_ms,
                "n_components": int(n_cc),
                "pedigree_ram_mb": round(ped_ram_mb, 3),
                "bfs_100_ancestors_ms": bfs100_ms,
                "mean_ancestors_visited": round(tot_anc / 100.0, 1),
            }
        )
    return results


def main() -> None:
    out_dir = Path("runs/eng09_duckdb_trial")
    archive_info = build_real_trial_archive(out_dir)
    duckdb_info = run_duckdb_cross_series_queries(out_dir)
    sparse_info = benchmark_scipy_sparse_csr_for_v02()

    payload = {
        "polars_version": pl.__version__,
        "duckdb_version": __import__("duckdb").__version__,
        "scipy_version": __import__("scipy").__version__,
        "archive": archive_info,
        "duckdb_trial": duckdb_info,
        "scipy_sparse_eval": sparse_info,
    }
    res_path = out_dir / "eng09_trial_results.json"
    res_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
