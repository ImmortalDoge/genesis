"""Tests for read-only Offline Web Viewer HTTP server (Accept-Encoding, MIME, security, CSV/Parquet)."""

from __future__ import annotations

import gzip
import http.client
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from genesis.analytics import has_polars
from genesis.config import MapConfig, PopulationConfig, SimConfig
from genesis.experiments.runner import execute_single_run
from genesis.viewer.server import create_viewer_server


def _start_bg_server(run_a: Path, run_b: Path | None = None):
    srv = create_viewer_server(run_a, run_b, host="127.0.0.1", port=0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th


def _raw_http_request(host: str, port: int, method: str, path: str, headers: dict[str, str] | None = None):
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request(method, path, headers=headers or {})
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, dict(resp.getheaders()), body
    finally:
        conn.close()


def test_viewer_server_single_compare_gzip_mime_jsonl_and_security(tmp_path: Path) -> None:
    cfg_a = SimConfig(sim_seed=1, horizon=25, map=MapConfig(mode="preset", preset="two_oases", width=32, height=32))
    cfg_b = SimConfig(sim_seed=2, horizon=25, map=MapConfig(mode="preset", preset="two_oases", width=32, height=32))

    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    execute_single_run(cfg_a, run_a, "a", branch_name="control", record_replay=True, replay_stride=1, decisions_format="bin")
    execute_single_run(cfg_b, run_b, "b", branch_name="shock", record_replay=True, replay_stride=1, decisions_format="jsonl")

    srv, _ = _start_bg_server(run_a, run_b)
    host, port = srv.server_address[:2]
    try:
        # 1. Static HTML & JS explicit MIME types
        st, hdrs, body = _raw_http_request(host, port, "GET", "/")
        assert st == 200
        assert "text/html" in hdrs.get("Content-Type", "")
        assert b"GENESIS" in body

        st, hdrs, _ = _raw_http_request(host, port, "GET", "/js/main.js")
        assert st == 200
        assert "text/javascript" in hdrs.get("Content-Type", "")

        # 2. /api/config & /api/runs/a/meta.json (Cache-Control: no-store)
        st, hdrs, body = _raw_http_request(host, port, "GET", "/api/config")
        assert st == 200
        assert hdrs.get("Cache-Control") == "no-store"
        cfg_json = json.loads(body)
        assert cfg_json["mode"] == "compare"
        assert set(cfg_json["runs"].keys()) == {"a", "b"}

        st, hdrs, body = _raw_http_request(host, port, "GET", "/api/runs/a/meta.json")
        assert st == 200
        assert hdrs.get("Cache-Control") == "no-store"
        assert json.loads(body)["replay_format_version"] == "2.0"

        # 3. RFC Accept-Encoding negotiation on frames.bin
        st, hdrs, gz_body = _raw_http_request(
            host, port, "GET", "/api/runs/a/frames.bin", {"Accept-Encoding": "gzip, deflate"}
        )
        assert st == 200
        assert hdrs.get("Content-Encoding") == "gzip"
        assert gzip.decompress(gz_body)[:4] == b"GNF2"

        st, hdrs, raw_body = _raw_http_request(
            host, port, "GET", "/api/runs/a/frames.bin", {"Accept-Encoding": "identity"}
        )
        assert st == 200
        assert "Content-Encoding" not in hdrs
        assert raw_body[:4] == b"GNF2"

        # 4. Decisions: bin on slot A, jsonl on slot B
        st, _, dec_raw = _raw_http_request(host, port, "GET", "/api/runs/a/decisions.bin", {"Accept-Encoding": "identity"})
        assert st == 200 and dec_raw[:4] == b"GND2"

        st, hdrs, dec_txt = _raw_http_request(host, port, "GET", "/api/runs/b/decisions.jsonl")
        assert st == 200
        assert "ndjson" in hdrs.get("Content-Type", "")
        first_line = json.loads(dec_txt.decode("utf-8").splitlines()[0])
        assert "u_forage" in first_line and "move_reason" in first_line

        # 5. Metrics JSON & chronicle
        st, _, m_body = _raw_http_request(host, port, "GET", "/api/runs/a/metrics.json")
        assert st == 200
        m_json = json.loads(m_body)
        assert len(m_json["tick"]) == 25

        st, _, _ = _raw_http_request(host, port, "GET", "/api/runs/a/chronicle.jsonl")
        assert st == 200

        # 6. Security: path traversal & write methods rejected
        for bad_path in ("/../../etc/passwd", "/js/%2e%2e/%2e%2e/server.py", "/api/runs/a/../../config.yaml"):
            st, _, _ = _raw_http_request(host, port, "GET", bad_path)
            assert st in (403, 404), f"Expected 403/404 for {bad_path}, got {st}"

        for write_method in ("POST", "PUT", "DELETE", "PATCH"):
            st, hdrs, _ = _raw_http_request(host, port, write_method, "/api/runs/a/meta.json")
            assert st == 405
            assert "GET" in hdrs.get("Allow", "")
    finally:
        srv.shutdown()
        srv.server_close()


def test_viewer_server_extinction_metrics_null_and_empty_decisions(tmp_path: Path) -> None:
    """Verify allow_nan=False metrics JSON emits JSON null after extinction, and D == 0 decisions returns 200."""
    cfg = SimConfig(
        sim_seed=1,
        horizon=12,
        map=MapConfig(
            mode="preset",
            preset="uniform_control",
            width=16,
            height=16,
            biome_overrides={"plains": {"k_base": 0.0, "r_base": 0.0}},
        ),
        population=PopulationConfig(initial_count=4, pool_capacity=16, init_energy_frac=0.02),
    )
    run_dir = tmp_path / "ext_srv"
    execute_single_run(
        cfg,
        run_dir,
        "ext",
        record_replay=True,
        replay_stride=1,
        track_auto="none",
        output_format="parquet" if has_polars() else "csv",
    )
    srv, _ = _start_bg_server(run_dir)
    host, port = srv.server_address[:2]
    try:
        st, _, m_body = _raw_http_request(host, port, "GET", "/api/runs/a/metrics.json")
        assert st == 200
        assert b"NaN" not in m_body
        m_json = json.loads(m_body)
        # After extinction, mean_vision entries become JSON null (None in Python)
        assert any(v is None for v in m_json["mean_vision"])

        st, _, dec_raw = _raw_http_request(host, port, "GET", "/api/runs/a/decisions.bin", {"Accept-Encoding": "identity"})
        assert st == 200
        assert dec_raw[:4] == b"GND2"
    finally:
        srv.shutdown()
        srv.server_close()


def test_viewer_missing_replay_gives_helpful_error(tmp_path: Path) -> None:
    plain_dir = tmp_path / "no_replay"
    plain_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="--record-replay"):
        create_viewer_server(plain_dir)
