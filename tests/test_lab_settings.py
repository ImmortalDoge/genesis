"""Tests for LabSettings (configs/lab_settings.yaml), CLI precedence, config_hash invariance, and /api/capabilities."""

from __future__ import annotations

import http.client
import json
import threading
from pathlib import Path

import pytest

from genesis.cli import main as cli_main
from genesis.config import MapConfig, SimConfig
from genesis.experiments.runner import execute_single_run
from genesis.settings import LabSettings, load_lab_settings, runtime_capabilities
from genesis.viewer.server import create_viewer_server


def test_load_default_workspace_lab_settings() -> None:
    lab = load_lab_settings()
    assert lab.tools.table_format == "csv"
    assert lab.tools.record_replay is False
    assert lab.tools.replay_stride == 1
    assert lab.tools.decisions_format == "bin"
    assert lab.tools.sql_engine == "duckdb"


def test_lab_settings_strict_unknown_key_and_value_validation(tmp_path: Path) -> None:
    bad_key = tmp_path / "bad_key.yaml"
    bad_key.write_text("tools:\n  table_format: csv\n  typo_option: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown key"):
        LabSettings.from_yaml(bad_key)

    bad_val = tmp_path / "bad_val.yaml"
    bad_val.write_text("tools:\n  sql_engine: sqlite\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sql_engine"):
        LabSettings.from_yaml(bad_val)

    with pytest.raises(FileNotFoundError):
        load_lab_settings(tmp_path / "does_not_exist.yaml")


def test_cli_precedence_and_config_hash_invariance(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Priority: CLI flags > lab_settings.yaml > built-in defaults; config_hash_sha256 never changes."""
    settings_yaml = tmp_path / "custom_lab.yaml"
    settings_yaml.write_text(
        "tools:\n"
        "  table_format: auto\n"
        "  record_replay: true\n"
        "  replay_stride: 5\n"
        "  decisions_format: jsonl\n"
        "  track_auto: sample:4\n"
        "  sql_engine: disabled\n",
        encoding="utf-8",
    )

    # 1. `genesis settings` prints active capabilities and tools
    cli_main(["settings", "--settings", str(settings_yaml)])
    caps = json.loads(capsys.readouterr().out)
    assert caps["tools"]["record_replay"] is True
    assert caps["tools"]["replay_stride"] == 5
    assert caps["tools"]["decisions_format"] == "jsonl"
    assert caps["sql_enabled"] is False

    # 2. `genesis query` respects `sql_engine: disabled`
    with pytest.raises(RuntimeError, match="disabled"):
        cli_main(["query", "SELECT 1", "--settings", str(settings_yaml)])

    # 3. `genesis run` inherits record_replay=true, stride=5, decisions_format=jsonl from lab_settings.yaml
    out_from_settings = tmp_path / "run_settings"
    cli_main(["run", "--seed", "1", "--ticks", "15", "--settings", str(settings_yaml), "--out", str(out_from_settings)])
    meta = json.loads((out_from_settings / "replay" / "replay_meta.json").read_text(encoding="utf-8"))
    assert meta["replay_stride"] == 5
    assert meta["decisions_format"] == "jsonl"
    assert (out_from_settings / "replay" / "decisions.jsonl").is_file()

    # 4. Explicit CLI flags override lab_settings.yaml (`--no-record-replay`) AND keep identical config_hash_sha256!
    out_override = tmp_path / "run_override"
    cli_main(
        [
            "run",
            "--seed",
            "1",
            "--ticks",
            "15",
            "--settings",
            str(settings_yaml),
            "--no-record-replay",
            "--out",
            str(out_override),
        ]
    )
    assert not (out_override / "replay").exists()

    m1 = json.loads((out_from_settings / "manifest.json").read_text(encoding="utf-8"))
    m2 = json.loads((out_override / "manifest.json").read_text(encoding="utf-8"))
    assert m1["config_hash_sha256"] == m2["config_hash_sha256"]


def test_viewer_server_exposes_capabilities_endpoint(tmp_path: Path) -> None:
    cfg = SimConfig(sim_seed=1, horizon=10, map=MapConfig(mode="preset", preset="two_oases", width=32, height=32))
    run_dir = tmp_path / "cap_run"
    execute_single_run(cfg, run_dir, "cap", record_replay=True)

    srv = create_viewer_server(run_dir, host="127.0.0.1", port=0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    host, port = srv.server_address[:2]
    try:
        conn = http.client.HTTPConnection(host, port, timeout=5)
        conn.request("GET", "/api/capabilities")
        resp = conn.getresponse()
        body = resp.read()
        conn.close()
        assert resp.status == 200
        assert resp.getheader("Cache-Control") == "no-store"
        data = json.loads(body)
        assert data == runtime_capabilities()
        assert "has_polars" in data and "has_duckdb" in data and "tools" in data
    finally:
        srv.shutdown()
        srv.server_close()


def test_local_lab_settings_override_and_parquet_duckdb_only_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify configs/lab_settings.local.yaml overrides default and drives Parquet-only + DuckDB runs."""
    import genesis.settings as settings_mod
    from genesis.analytics import has_duckdb, has_polars
    from genesis.experiments.runner import SeriesRunner
    from genesis.viewer.server import load_columnar_metrics_json_bytes

    local_yaml = tmp_path / "lab_settings.local.yaml"
    local_yaml.write_text("tools:\n  table_format: parquet\n  sql_engine: duckdb\n", encoding="utf-8")

    monkeypatch.delenv(settings_mod.ENV_LAB_SETTINGS_PATH, raising=False)
    monkeypatch.setattr(settings_mod, "LOCAL_LAB_SETTINGS_PATH", local_yaml)

    lab = load_lab_settings()
    assert lab.source_path == str(local_yaml)
    assert lab.tools.table_format == "parquet"
    assert lab.tools.sql_engine == "duckdb"

    if not (has_polars() and has_duckdb()):
        return

    # 1. SeriesRunner inherits table_format='parquet' from lab_settings.local.yaml (no CSV written)
    sr = SeriesRunner(tmp_path / "sr_pq", n_workers=1)
    assert sr.table_format == "parquet"
    arts = sr.save_raw_table([{"seed": 1, "pop": 42}, {"seed": 2, "pop": 58}], stem="runs")
    assert arts == {"parquet": "runs.parquet"}
    assert (tmp_path / "sr_pq" / "runs.parquet").is_file()
    assert not (tmp_path / "sr_pq" / "runs.csv").exists()

    # 2. execute_single_run inherits output_format='parquet' (no CSV written)
    cfg = SimConfig(sim_seed=1, horizon=12, map=MapConfig(mode="preset", preset="two_oases", width=32, height=32))
    run_dir = tmp_path / "run_pq"
    _, _, manifest = execute_single_run(cfg, run_dir, "pq_local")
    assert manifest["artifacts"]["metrics"] == "metrics.parquet"
    assert (run_dir / "metrics.parquet").is_file()
    assert not (run_dir / "metrics.csv").exists()

    # 3. Viewer metrics loader reads Parquet-only runs cleanly
    metrics_payload = json.loads(load_columnar_metrics_json_bytes(run_dir))
    assert len(metrics_payload["tick"]) == 12

    # 4. `genesis query` queries the Parquet output via DuckDB
    pq_glob = (run_dir / "metrics.parquet").as_posix()
    cli_main(
        [
            "query",
            "--format",
            "json",
            f"SELECT COUNT(*) AS n_ticks, MAX(tick) AS last_tick FROM read_parquet('{pq_glob}')",
        ]
    )
    q_rows = json.loads(capsys.readouterr().out)
    assert q_rows == [{"n_ticks": 12, "last_tick": 12}]
