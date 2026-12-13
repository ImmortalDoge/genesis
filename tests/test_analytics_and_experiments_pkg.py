"""ENG-05 tests: modular genesis.experiments package, ADR-0001 C4 dependency boundary, CSV & Parquet/DuckDB paths."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from genesis import SCHEMA_VERSION, SEMANTICS_VERSION
from genesis.analytics import (
    duckdb_session,
    has_duckdb,
    has_polars,
    query_parquet_duckdb,
    read_table,
    write_table_artifacts,
    write_table_csv,
    write_table_parquet,
)
from genesis.config import SimConfig
from genesis.experiments import (
    SeriesRunner,
    execute_single_run,
    run_climate_ab,
    run_isolated_island,
)


def test_core_never_imports_analytics_optional_deps() -> None:
    """ADR-0001 C4 architectural guard: src/genesis/core/ must never import analytics or optional deps."""
    forbidden = {"polars", "duckdb", "pyarrow", "pandas", "mesa", "simpy"}
    core_dir = Path(__file__).resolve().parents[1] / "src" / "genesis" / "core"
    py_files = sorted(core_dir.glob("*.py"))
    assert py_files, f"Expected core Python modules in {core_dir}"
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden, f"{py_file} imports forbidden dep {root!r}"
                    assert alias.name != "genesis.analytics", f"{py_file} imports genesis.analytics"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden, f"{py_file} imports forbidden dep {root!r}"
                assert not node.module.startswith("genesis.analytics"), f"{py_file} imports {node.module!r}"
                if node.module == "genesis":
                    for alias in node.names:
                        assert alias.name != "analytics", f"{py_file} imports genesis.analytics"


def test_csv_default_and_auto_fallback_without_polars(tmp_path: Path) -> None:
    rows = [
        {"seed": 1, "pop": 100, "mean_vision": 0.52},
        {"seed": 2, "pop": 0, "mean_vision": ""},
    ]
    w_csv = write_table_artifacts(rows, tmp_path / "csv_only", stem="runs", fmt="csv")
    assert w_csv == {"csv": "runs.csv"}
    loaded = read_table(tmp_path / "csv_only" / "runs.csv")
    assert len(loaded) == 2
    assert loaded[0]["seed"] == "1"

    # When Polars is unavailable: `auto` cleanly writes CSV only; `parquet`/`both` raise clear ImportError
    with patch("genesis.analytics.has_polars", return_value=False):
        w_auto = write_table_artifacts(rows, tmp_path / "auto_no_pl", stem="runs", fmt="auto")
        assert w_auto == {"csv": "runs.csv"}
        assert not (tmp_path / "auto_no_pl" / "runs.parquet").exists()

    with patch("genesis.analytics._require_polars", side_effect=ImportError("Install genesis[analytics]")):
        with pytest.raises(ImportError, match="genesis\\[analytics\\]"):
            write_table_artifacts(rows, tmp_path / "pq_fail", stem="runs", fmt="parquet")
        both_dir = tmp_path / "both_fail"
        with pytest.raises(ImportError, match="genesis\\[analytics\\]"):
            write_table_artifacts(rows, both_dir, stem="runs", fmt="both")
        # Must fail atomically before writing any partial CSV
        assert not (both_dir / "runs.csv").exists()

        # SeriesRunner and execute_single_run must fail fast before creating dirs / running simulation
        with pytest.raises(ImportError, match="genesis\\[analytics\\]"):
            SeriesRunner(tmp_path / "sr_fail", table_format="parquet")
        assert not (tmp_path / "sr_fail").exists()

        with pytest.raises(ImportError, match="genesis\\[analytics\\]"):
            execute_single_run(SimConfig(horizon=100), tmp_path / "run_fail", "fail", output_format="both")
        assert not (tmp_path / "run_fail").exists()

    with patch("genesis.analytics._require_duckdb", side_effect=ImportError("Install genesis[analytics]")):
        with pytest.raises(ImportError, match="genesis\\[analytics\\]"):
            query_parquet_duckdb("SELECT 1")


def test_parquet_and_duckdb_code_paths_with_mock_or_real(tmp_path: Path) -> None:
    """Test Parquet write/read and DuckDB query paths (real if installed, mocked otherwise)."""
    rows = [
        {"seed": 10, "pop": 120, "mean_vision": 0.45},
        {"seed": 11, "pop": 0, "mean_vision": ""},
    ]
    if has_polars():
        written = write_table_artifacts(rows, tmp_path / "real_both", stem="runs", fmt="both")
        assert written == {"csv": "runs.csv", "parquet": "runs.parquet"}
        pq_path = tmp_path / "real_both" / "runs.parquet"
        assert pq_path.is_file() and pq_path.stat().st_size > 0
        loaded = read_table(pq_path)
        assert len(loaded) == 2
        assert loaded[0]["seed"] == 10
        assert loaded[1]["mean_vision"] is None
        if has_duckdb():
            res = query_parquet_duckdb(
                f"SELECT COUNT(*) AS n, SUM(pop) AS s FROM read_parquet('{pq_path.as_posix()}')"
            )
            assert res == [{"n": 2, "s": 120}]
    else:
        # Exercise full Polars/DuckDB wiring even in minimal base .venv
        captured: dict[str, object] = {}

        class _FakeDF:
            def __init__(self, data, infer_schema_length=None):
                captured["data"] = data
                self.columns = list(data[0].keys()) if isinstance(data, list) and data else []

            def select(self, cols):
                captured["selected"] = cols
                return self

            def write_parquet(self, path, compression="zstd"):
                captured["compression"] = compression
                Path(path).write_bytes(b"FAKE_PARQUET")

            def to_dicts(self):
                return captured["data"]

        fake_pl = SimpleNamespace(DataFrame=_FakeDF, read_parquet=lambda p: _FakeDF(captured["data"]))
        with (
            patch("genesis.analytics._require_polars", return_value=fake_pl),
            patch("genesis.analytics.has_polars", return_value=True),
        ):
            written = write_table_artifacts(rows, tmp_path / "mock_both", stem="runs", fmt="both")
            assert written == {"csv": "runs.csv", "parquet": "runs.parquet"}
            assert captured["compression"] == "zstd"
            assert captured["data"][1]["mean_vision"] is None
            assert read_table(tmp_path / "mock_both" / "runs.parquet")[0]["seed"] == 10

        class _FakeRel:
            description = [("n",), ("s",)]

            def fetchall(self):
                return [(2, 120)]

        class _FakeCon:
            def execute(self, sql, params=None):
                captured["sql"] = sql
                return _FakeRel()

            def close(self):
                captured["closed"] = True

        fake_duck = SimpleNamespace(connect=lambda database=":memory:": _FakeCon())
        with patch("genesis.analytics._require_duckdb", return_value=fake_duck):
            res = query_parquet_duckdb("SELECT COUNT(*) AS n, SUM(pop) AS s FROM t")
            assert res == [{"n": 2, "s": 120}]
            assert captured["closed"] is True


def test_series_runner_and_v01b_study_runners(tmp_path: Path) -> None:
    """Verify SeriesRunner, execute_single_run, run_climate_ab, and run_isolated_island produce raw tables."""
    # 1. Single run with format='csv'
    cfg = SimConfig(sim_seed=7, horizon=20)
    _, rows, manifest = execute_single_run(cfg, tmp_path / "single", "eng05_single", output_format="csv")
    assert len(rows) == 20
    assert (tmp_path / "single" / "metrics.csv").is_file()
    assert manifest["artifacts"]["metrics_csv"] == "metrics.csv"

    # 2. SeriesRunner directly
    runner = SeriesRunner(tmp_path / "sr", n_workers=1, table_format="csv")
    res, elapsed = runner.map(lambda x: {"seed": x, "val": x * 2}, [1, 2, 3])
    assert elapsed >= 0.0
    arts = runner.save_raw_table(res, stem="runs")
    assert arts == {"csv": "runs.csv"}
    mp = runner.save_manifest({"experiment": "unit", "artifacts": arts})
    meta = json.loads(mp.read_text(encoding="utf-8"))
    assert meta["semantics_version"] == SEMANTICS_VERSION
    assert meta["schema_version"] == SCHEMA_VERSION

    # 3. Smoke test run_climate_ab (2 seeds, short horizon)
    rep_c = run_climate_ab(
        tmp_path / "clim_ab",
        seeds=[1, 2],
        map_seed=42,
        delta_t=6.0,
        fork_tick=15,
        shock_duration=15,
        post_ticks=15,
        ramp_ticks=5,
        n_workers=1,
        table_format="csv",
    )
    assert rep_c["experiment"] == "climate_ab"
    assert (tmp_path / "clim_ab" / "runs.csv").is_file()
    assert (tmp_path / "clim_ab" / "series_manifest.json").is_file()

    # 4. Smoke test run_isolated_island (2 seeds, short horizon)
    rep_i = run_isolated_island(
        tmp_path / "isl_ab",
        seeds=[1, 2],
        map_seed=101,
        width=48,
        height=48,
        horizon=30,
        n_workers=1,
        table_format="csv",
    )
    assert rep_i["experiment"] == "isolated_island"
    assert rep_i["total_cross_migrations"] == 0
    assert (tmp_path / "isl_ab" / "runs.csv").is_file()
    assert (tmp_path / "isl_ab" / "series_manifest.json").is_file()


def test_parquet_fieldnames_alignment_and_cli_plot_parquet(tmp_path: Path) -> None:
    """Verify write_table_parquet preserves missing fieldnames as None and `genesis plot` reads metrics.parquet."""
    from genesis.cli import main as cli_main

    captured: dict[str, object] = {}

    class _FakeDF:
        def __init__(self, data, infer_schema_length=None):
            captured["data"] = data
            self.columns = list(data[0].keys()) if isinstance(data, list) and data else []

        def select(self, cols):
            captured["selected"] = list(cols)
            return self

        def write_parquet(self, path, compression="zstd"):
            Path(path).write_bytes(b"FAKE_PARQUET")

        def to_dicts(self):
            return captured["data"]

    fake_pl = SimpleNamespace(DataFrame=_FakeDF, read_parquet=lambda p: _FakeDF(captured["data"]))
    with patch("genesis.analytics._require_polars", return_value=fake_pl):
        pq = write_table_parquet(
            [{"seed": 1, "pop": 50}],
            tmp_path / "aligned.parquet",
            fieldnames=["seed", "pop", "missing_col"],
        )
        assert pq.is_file()
        assert captured["selected"] == ["seed", "pop", "missing_col"]
        assert captured["data"] == [{"seed": 1, "pop": 50, "missing_col": None}]

    # Simulate a parquet-only run directory and verify `genesis plot` renders PNG via read_table
    run_dir = tmp_path / "pq_only_run"
    run_dir.mkdir()
    (run_dir / "metrics.parquet").write_bytes(b"FAKE_PARQUET")
    fake_rows = [
        {"tick": 1, "n_alive": 100, "total_food": 500.0, "mean_vision": 0.5, "mean_storage": 0.5, "mean_mobility": 0.5},
        {"tick": 2, "n_alive": 0, "total_food": 480.0, "mean_vision": None, "mean_storage": None, "mean_mobility": None},
    ]
    with patch("genesis.cli.read_table", return_value=fake_rows):
        cli_main(["plot", str(run_dir)])
    out_png = run_dir / "summary.png"
    assert out_png.is_file() and out_png.stat().st_size > 1_000


def test_duckdb_session_and_cli_query(capsys: pytest.CaptureFixture[str]) -> None:
    """ENG-09: Verify reusable duckdb_session() and `genesis query` CLI (real or mocked)."""
    from genesis.cli import main as cli_main

    if has_duckdb():
        with duckdb_session() as con:
            r1 = query_parquet_duckdb("SELECT 40 + 2 AS ans", con=con)
            r2 = query_parquet_duckdb("SELECT 'ok' AS status, 7 AS n", con=con)
        assert r1 == [{"ans": 42}]
        assert r2 == [{"status": "ok", "n": 7}]

        cli_main(["query", "SELECT 1 AS a, 'x' AS b", "--format", "json"])
        out_json = json.loads(capsys.readouterr().out)
        assert out_json == [{"a": 1, "b": "x"}]

        cli_main(["query", "SELECT 1 AS a, 'x' AS b", "--format", "table"])
        out_tbl = capsys.readouterr().out
        assert "a | b" in out_tbl and "1 | x" in out_tbl
    else:
        with patch("genesis.cli.query_parquet_duckdb", return_value=[{"regime": "warm", "n": 10}]):
            cli_main(["query", "SELECT 1", "--format", "json"])
            assert json.loads(capsys.readouterr().out) == [{"regime": "warm", "n": 10}]

            cli_main(["query", "SELECT 1", "--format", "csv"])
            out_csv = capsys.readouterr().out
            assert "regime,n" in out_csv and "warm,10" in out_csv

            cli_main(["query", "SELECT 1", "--format", "table"])
            out_tbl = capsys.readouterr().out
            assert "regime | n" in out_tbl and "warm" in out_tbl
