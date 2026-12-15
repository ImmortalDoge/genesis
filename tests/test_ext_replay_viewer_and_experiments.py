"""Tests for ADR-0003 ext_replay (GNE1) sidecar, viewer server ext_replay endpoint, configs, and E12-E17 runners."""

from __future__ import annotations

import gzip
import http.client
import json
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest

from genesis.config import MapConfig, PopulationConfig, SimConfig
from genesis.core.engine import step
from genesis.core.state import create_initial_state
from genesis.experiments import (
    execute_single_run,
    run_e12_virology_island,
    run_e13_red_queen_mhc,
    run_e14_virulence_tradeoff,
    run_e15_latency_seasonality,
    run_e16_dfe_rescue,
    run_e17_mullers_ratchet,
)
from genesis.replay import ReplayReader, ReplayRecorder
from genesis.viewer.server import create_viewer_server


def _raw_http_request(host: str, port: int, method: str, path: str, headers: dict[str, str] | None = None):
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request(method, path, headers=headers or {})
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, dict(resp.getheaders()), body
    finally:
        conn.close()


def test_ext_replay_gne1_sidecar_roundtrip_and_clean_v02_absence(tmp_path: Path) -> None:
    """Clean v0.2 produces no ext_replay; virology produces 4B-aligned GNE1 aligned 1:1 with GNF2."""
    # 1. Clean v0.2 run must NOT emit ext_replay.bin.gz
    clean_cfg = SimConfig(
        sim_seed=11,
        horizon=10,
        map=MapConfig(width=24, height=24, mode="preset", preset="two_oases"),
        population=PopulationConfig(initial_count=40, pool_capacity=2000),
    )
    clean_dir = tmp_path / "clean_run"
    execute_single_run(clean_cfg, clean_dir, "clean", record_replay=True, replay_stride=2, output_format="csv")
    assert not (clean_dir / "replay" / "ext_replay.bin.gz").exists()
    clean_reader = ReplayReader(clean_dir)
    assert "ext_replay" not in clean_reader.meta["files"]
    assert "ext_overlays" not in clean_reader.meta
    assert clean_reader.read_ext_replay() is None

    # 2. Virology run emits ext_replay.bin.gz with env_virion, inf_state, mhc_het
    vir_cfg = SimConfig(
        sim_seed=42,
        horizon=16,
        map=MapConfig(width=24, height=24, mode="preset", preset="two_oases"),
        population=PopulationConfig(initial_count=60, pool_capacity=2000),
        extensions={"virology": {"enabled": True, "init_infected": 10, "evolution_enabled": True}},
    )
    vir_dir = tmp_path / "vir_run"
    st_final, _, _ = execute_single_run(
        vir_cfg, vir_dir, "vir", record_replay=True, replay_stride=2, output_format="csv"
    )
    ext_path = vir_dir / "replay" / "ext_replay.bin.gz"
    assert ext_path.is_file()

    reader = ReplayReader(vir_dir)
    assert reader.meta["files"]["ext_replay"] == "ext_replay.bin.gz"
    assert "active_extensions" in reader.meta
    frames = reader.read_frames()
    ext_rep = reader.read_ext_replay()
    assert ext_rep is not None
    assert ext_rep["n_frames"] == frames["n_frames"]
    assert np.array_equal(ext_rep["frame_ticks"], frames["frame_ticks"])

    last_f = ext_rep["frames"][-1]
    assert last_f["tick"] == st_final.tick
    assert last_f["n_alive"] == st_final.n_alive
    env_grid = last_f["grids"]["virology.env_virion"]
    assert env_grid.shape == (24, 24) and env_grid.dtype == np.float32
    assert np.allclose(env_grid, st_final.extensions["virology"].arrays["env_virion"].astype(np.float32))

    inf_arr = last_f["agents"]["virology.inf_state"]
    mhc_arr = last_f["agents"]["virology.mhc_het"]
    assert inf_arr.shape == (st_final.n_alive,) and inf_arr.dtype == np.uint8
    assert mhc_arr.shape == (st_final.n_alive,) and mhc_arr.dtype == np.uint8
    slots = st_final.alive_by_id[: st_final.n_alive]
    arr = st_final.extensions["virology"].arrays
    assert np.array_equal(inf_arr, arr["inf_state"][slots])
    assert np.array_equal(mhc_arr, (arr["mhc_a"][slots] != arr["mhc_b"][slots]).astype(np.uint8))

    # 3. Verify ReplayRecorder.close(state=None) does not raise AttributeError
    rec_dir = tmp_path / "rec_close_none"
    st_r = create_initial_state(vir_cfg)
    rec = ReplayRecorder(rec_dir, st_r, vir_cfg, experiment_id="close_none", replay_stride=1)
    step(st_r)
    rec.on_tick_complete(st_r)
    meta_none = rec.close(state=None)
    assert "active_extensions" in meta_none
    assert meta_none["files"]["ext_replay"] == "ext_replay.bin.gz"


def test_viewer_server_serves_ext_replay_and_js_codec_parity(tmp_path: Path) -> None:
    """Viewer HTTP server serves /api/runs/a/ext_replay.bin (gzip/identity) & JS codec decodes GNE1 identically."""
    cfg = SimConfig(
        sim_seed=21,
        horizon=10,
        map=MapConfig(width=20, height=20, mode="preset", preset="two_oases"),
        population=PopulationConfig(initial_count=40, pool_capacity=2000),
        extensions={"virology": {"enabled": True, "init_infected": 8}},
    )
    run_dir = tmp_path / "vir_view"
    execute_single_run(cfg, run_dir, "vir_view", record_replay=True, replay_stride=2, output_format="csv")

    srv = create_viewer_server(run_dir, host="127.0.0.1", port=0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    host, port = srv.server_address[:2]
    try:
        st, hdrs, gz_body = _raw_http_request(
            host, port, "GET", "/api/runs/a/ext_replay.bin", {"Accept-Encoding": "gzip"}
        )
        assert st == 200
        assert hdrs.get("Content-Encoding") == "gzip"
        raw = gzip.decompress(gz_body)
        assert raw[:4] == b"GNE1"

        st, hdrs, raw_id = _raw_http_request(
            host, port, "GET", "/api/runs/a/ext_replay.bin", {"Accept-Encoding": "identity"}
        )
        assert st == 200
        assert "Content-Encoding" not in hdrs
        assert raw_id == raw

        st, _, m_body = _raw_http_request(host, port, "GET", "/api/runs/a/metrics.json")
        assert st == 200
        m_json = json.loads(m_body)
        assert "ext_virology_n_active" in m_json
        assert "deaths_ext" in m_json
        assert isinstance(m_json["ext_virology_n_active"][0], int)
    finally:
        srv.shutdown()
        srv.server_close()

    # Optional Node.js binary_codec.js parity check (runs automatically if node is installed)
    node_bin = shutil.which("node")
    if node_bin is not None:
        raw_bin_path = tmp_path / "ext_replay_raw.bin"
        raw_bin_path.write_bytes(raw)
        codec_path = Path("src/genesis/viewer/static/js/binary_codec.js").resolve()
        js_script = f"""
        import fs from "node:fs";
        import {{ decodeExtReplayIndex, decodeExtFrame }} from {json.dumps(codec_path.as_uri())};
        const buf = fs.readFileSync({json.dumps(str(raw_bin_path))});
        const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
        const idx = decodeExtReplayIndex(ab);
        const last = decodeExtFrame(idx, idx.nFrames - 1);
        console.log(JSON.stringify({{
          nFrames: idx.nFrames,
          width: idx.width,
          height: idx.height,
          lastTick: last.tick,
          lastNAlive: last.nAlive,
          gridKeys: Object.keys(last.grids),
          agentKeys: Object.keys(last.agents),
          envLen: last.grids["virology.env_virion"].length,
          infLen: last.agents["virology.inf_state"].length
        }}));
        """
        out = subprocess.check_output([node_bin, "--input-type=module", "-e", js_script], text=True)
        parsed = json.loads(out)
        py_ext = ReplayReader(run_dir).read_ext_replay()
        assert py_ext is not None
        assert parsed["nFrames"] == py_ext["n_frames"]
        assert parsed["lastTick"] == py_ext["frames"][-1]["tick"]
        assert parsed["lastNAlive"] == py_ext["frames"][-1]["n_alive"]
        assert parsed["envLen"] == 20 * 20
        assert parsed["infLen"] == py_ext["frames"][-1]["n_alive"]


def test_example_extension_configs_validate() -> None:
    """Example configs/advanced_virology.yaml and advanced_genetics_dfe.yaml load and validate cleanly."""
    for path in ("configs/advanced_virology.yaml", "configs/advanced_genetics_dfe.yaml"):
        cfg = SimConfig.from_yaml(path)
        cfg.validate()
        assert cfg.has_active_extensions()


def test_e12_to_e17_experiment_runners_smoke(tmp_path: Path) -> None:
    """Fast 2-seed smoke tests verifying all 6 ADR-0003 scientific experiment suites (E12-E17)."""
    kw = {"seeds": [1, 2], "table_format": "csv", "cpu_frac": 0.5}

    rep12 = run_e12_virology_island(
        tmp_path / "e12", horizon=30, branch_tick=10, outbreak_tick=15, **kw
    )
    assert rep12["experiment"] == "E12_virology_island_genetic_rescue"
    assert set(rep12["arms"].keys()) == {"no_rescue", "genetic_rescue", "avoid_close_kin"}
    assert "holm_bonferroni_alpha001" in rep12["tests"]

    rep13 = run_e13_red_queen_mhc(tmp_path / "e13", horizon=30, **kw)
    assert rep13["experiment"] == "E13_red_queen_mhc_overdominance"
    assert len(rep13["arms"]) == 4

    rep14 = run_e14_virulence_tradeoff(tmp_path / "e14", horizon=30, **kw)
    assert rep14["experiment"] == "E14_virulence_evolution_tradeoff"
    assert set(rep14["arms"].keys()) == {"dense_connected", "sparse_fragmented"}

    rep15 = run_e15_latency_seasonality(tmp_path / "e15", horizon=30, **kw)
    assert rep15["experiment"] == "E15_latency_erv_seasonality"
    assert set(rep15["arms"].keys()) == {"seasonal_full", "seasonal_food_only", "perpetual_summer"}

    rep16 = run_e16_dfe_rescue(tmp_path / "e16", horizon=30, branch_tick=15, **kw)
    assert rep16["experiment"] == "E16_dfe_purging_meltdown_genetic_rescue"
    assert set(rep16["arms"].keys()) == {"isolation_control", "genetic_rescue"}

    rep17 = run_e17_mullers_ratchet(tmp_path / "e17", horizon=30, **kw)
    assert rep17["experiment"] == "E17_mullers_ratchet_dfe"
    assert rep17["arms"]["asexual"]["total_ratchet_violations"] == 0
    assert "rescue_vs_no_rescue_island_deaths_ext" in rep12["tests"]
    assert "avoid_close_kin_vs_no_rescue_island_min_pop" in rep12["tests"]


def test_gne1_extinction_frame_roundtrip_python_and_js(tmp_path: Path) -> None:
    """Regression: GNE1 sidecar handles n_alive == 0 extinction frames identically in Python & JS codec."""
    cfg = SimConfig(
        sim_seed=7,
        horizon=4,
        map=MapConfig(width=16, height=16, mode="preset", preset="two_oases"),
        population=PopulationConfig(initial_count=20, pool_capacity=500),
        extensions={
            "virology": {
                "enabled": True,
                "init_infected": 20,
                "v_symp": 0.0,
                "k_mort": 500.0,
                "k_rep_drain": 500.0,
            }
        },
    )
    run_dir = tmp_path / "vir_extinct"
    st_final, _, _ = execute_single_run(
        cfg, run_dir, "vir_extinct", record_replay=True, replay_stride=1, output_format="csv"
    )
    assert st_final.n_alive == 0
    reader = ReplayReader(run_dir)
    ext_rep = reader.read_ext_replay()
    assert ext_rep is not None
    last_f = ext_rep["frames"][-1]
    assert last_f["n_alive"] == 0
    assert last_f["grids"]["virology.env_virion"].shape == (16, 16)
    assert last_f["agents"]["virology.inf_state"].shape == (0,)
    assert last_f["agents"]["virology.mhc_het"].shape == (0,)

    node_bin = shutil.which("node")
    if node_bin is not None:
        raw_bytes = gzip.decompress((run_dir / "replay" / "ext_replay.bin.gz").read_bytes())
        raw_path = tmp_path / "ext_extinct.bin"
        raw_path.write_bytes(raw_bytes)
        codec_path = Path("src/genesis/viewer/static/js/binary_codec.js").resolve()
        js_script = f"""
        import fs from "node:fs";
        import {{ decodeExtReplayIndex, decodeExtFrame }} from {json.dumps(codec_path.as_uri())};
        const buf = fs.readFileSync({json.dumps(str(raw_path))});
        const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
        const idx = decodeExtReplayIndex(ab);
        const last = decodeExtFrame(idx, idx.nFrames - 1);
        console.log(JSON.stringify({{
          nAlive: last.nAlive,
          envLen: last.grids["virology.env_virion"].length,
          infLen: last.agents["virology.inf_state"].length,
          mhcLen: last.agents["virology.mhc_het"].length
        }}));
        """
        out = subprocess.check_output([node_bin, "--input-type=module", "-e", js_script], text=True)
        parsed = json.loads(out)
        assert parsed == {"nAlive": 0, "envLen": 256, "infLen": 0, "mhcLen": 0}


def test_experiments_regressions_validation_nan_extinct_and_10k_benchmark_gate(tmp_path: Path) -> None:
    """Regressions: E12/E16 horizon validation, E16 NaN fixed_mild on extinct island, E13-E15 tail, local parquet default, C2-ext 10k gate."""
    import math
    from genesis.analytics import has_polars
    from genesis.experiments.benchmarks import _ext_bench_subprocess_worker
    from genesis.experiments.e16_dfe_rescue import _build_e16_config, _component_dfe_stats
    from genesis.settings import LOCAL_LAB_SETTINGS_PATH, load_lab_settings

    # 1. E12 / E16 reject horizon <= branch_tick / outbreak_tick
    with pytest.raises(ValueError, match="outbreak_tick"):
        run_e12_virology_island(tmp_path / "bad_e12", seeds=[1], horizon=200, branch_tick=400, outbreak_tick=501, table_format="csv")
    with pytest.raises(ValueError, match="branch_tick"):
        run_e16_dfe_rescue(tmp_path / "bad_e16", seeds=[1], horizon=500, branch_tick=1500, table_format="csv")

    # 2. E16 extinct island must return NaN (not 0) for fixed_mild / fixed_lethal
    cfg16 = _build_e16_config(1, 2026, 20)
    st16 = create_initial_state(cfg16)
    empty_mask = np.zeros((st16.height, st16.width), dtype=np.bool_)
    stats_empty = _component_dfe_stats(st16, empty_mask)
    assert stats_empty["pop"] == 0
    assert math.isnan(float(stats_empty["fixed_mild"]))
    assert math.isnan(float(stats_empty["fixed_lethal"]))

    # 3. Default table_format=None respects local lab_settings.local.yaml (parquet locally)
    if LOCAL_LAB_SETTINGS_PATH.is_file() and has_polars():
        expected_fmt = load_lab_settings().tools.table_format
        rep_local = run_e17_mullers_ratchet(tmp_path / "e17_local_fmt", seeds=[1], horizon=15, cpu_frac=0.5)
        if expected_fmt == "parquet":
            assert "parquet" in rep_local["artifacts"]
            assert (tmp_path / "e17_local_fmt" / rep_local["artifacts"]["parquet"]).is_file()

    # 4. C2-ext benchmark worker reports 10k-normalized TPS and checks gate on 10k-normalized lower CI
    b_res = _ext_bench_subprocess_worker(("tiny_check", {"noop": {"enabled": True}}, "recessive_load", 100, 5, 2))
    assert "ticks_per_sec_10k_mean" in b_res
    assert "ticks_per_sec_10k_ci95" in b_res
    assert b_res["passes_c2_ext_gate_15tps"] == bool(b_res["ticks_per_sec_10k_ci95"][0] >= 15.0)
