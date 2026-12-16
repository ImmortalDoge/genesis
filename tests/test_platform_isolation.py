"""Architectural isolation and unit tests for the shared `genesis.platform` layer."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

FORBIDDEN_PLATFORM_IMPORTS = (
    "genesis.core",
    "genesis.worldgen",
    "genesis.extensions",
    "genesis.replay",
    "genesis.viewer",
    "genesis.config",
    "genesis.storage",
    "genesis.events",
    "genesis.experiments",
    "genesis.handover",
    "genesis.plots",
    "genesis.cli",
    "numba",
)


def _toy_worker(task: tuple[int, float]) -> dict[str, float | int]:
    seed, shock = task
    from genesis.platform.rng import spawn_numpy_rngs

    (rng,) = spawn_numpy_rngs(seed, 1)
    loss = float(shock * (0.8 + 0.4 * rng.random()))
    return {"seed": seed, "shock": shock, "loss": round(loss, 6)}


def test_platform_ast_has_zero_epoch1_or_numba_imports() -> None:
    plat_dir = Path("src/genesis/platform")
    py_files = sorted(plat_dir.glob("*.py"))
    assert len(py_files) >= 6

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in FORBIDDEN_PLATFORM_IMPORTS:
                        assert alias.name != bad and not alias.name.startswith(f"{bad}."), (
                            f"{py_file} imports forbidden module {alias.name!r}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in FORBIDDEN_PLATFORM_IMPORTS:
                    assert node.module != bad and not node.module.startswith(f"{bad}."), (
                        f"{py_file} imports from forbidden module {node.module!r}"
                    )


def test_core_does_not_import_platform_analytics() -> None:
    core_dir = Path("src/genesis/core")
    for py_file in sorted(core_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("genesis.platform.analytics")
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("genesis.platform.analytics")


def test_fresh_subprocess_import_platform_loads_no_epoch1_or_numba() -> None:
    code = (
        "import json, sys, genesis.platform; "
        "loaded = sorted(m for m in sys.modules if m.startswith('genesis.') or m == 'numba'); "
        "print(json.dumps(loaded))"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    loaded = json.loads(out)
    for bad in FORBIDDEN_PLATFORM_IMPORTS:
        offending = [m for m in loaded if m == bad or m.startswith(f"{bad}.")]
        assert not offending, f"Importing genesis.platform unexpectedly loaded: {offending}"


def test_analytics_module_alias_identity() -> None:
    import genesis.analytics as legacy_analytics
    import genesis.platform.analytics as plat_analytics

    assert legacy_analytics is plat_analytics


def test_platform_rng_splitmix64_matches_epoch1_njit() -> None:
    from genesis.core.rng import splitmix64
    from genesis.platform.rng import (
        rng_states_from_json_strings,
        rng_states_to_json_strings,
        spawn_numpy_rngs,
        spawn_xoshiro_streams,
        splitmix64_u64,
    )

    for x in (0, 1, 42, 0xDEADBEEFCAFEBABE, (1 << 64) - 1):
        assert splitmix64_u64(x) == int(splitmix64(np.uint64(x)))

    st = spawn_xoshiro_streams(1234, 3)
    assert st.shape == (3, 4) and st.dtype == np.uint64
    rt = rng_states_from_json_strings(rng_states_to_json_strings(st), expected_streams=3)
    assert np.array_equal(st, rt)

    r1, r2 = spawn_numpy_rngs(99, 2)
    r1_b, r2_b = spawn_numpy_rngs(99, 2)
    assert r1.random() == r1_b.random()
    assert r2.random() == r2_b.random()
    assert r1.random() != r2.random()


def test_platform_settings_ignores_epoch1_extra_keys(tmp_path: Path) -> None:
    from genesis.platform.settings import load_platform_settings, platform_capabilities

    cfg_path = tmp_path / "lab.yaml"
    cfg_path.write_text(
        "tools:\n"
        "  table_format: csv\n"
        "  sql_engine: disabled\n"
        "  record_replay: true\n"
        "  decisions_format: jsonl\n",
        encoding="utf-8",
    )
    settings = load_platform_settings(cfg_path)
    assert settings.tools.table_format == "csv"
    assert settings.tools.sql_engine == "disabled"
    caps = platform_capabilities(settings)
    assert caps["sql_enabled"] is False
    assert caps["tools"] == {"table_format": "csv", "sql_engine": "disabled"}


def test_platform_synthetic_second_kernel_end_to_end(tmp_path: Path) -> None:
    from genesis.platform import (
        SeriesRunner,
        build_manifest,
        canonical_config_hash,
        holm_summary,
        paired_diffs,
        paired_wilcoxon_summary,
    )

    runner = SeriesRunner(
        tmp_path / "toy_epoch5",
        n_workers=2,
        table_format="csv",
        model_id="genesis-epoch5-pilot",
        schema_version="1.0",
        semantics_version="1.0",
    )
    seeds = list(range(100, 110))
    tasks = [(s, 0.2) for s in seeds] + [(s, 0.6) for s in seeds]
    rows, elapsed = runner.map(_toy_worker, tasks)
    assert len(rows) == 20
    assert elapsed >= 0.0

    low = [r["loss"] for r in rows[:10]]
    high = [r["loss"] for r in rows[10:]]
    tests = {"high_vs_low": paired_wilcoxon_summary(paired_diffs(high, low))}
    tests["holm"] = holm_summary(tests, ("high_vs_low",), alpha=0.01)
    assert tests["holm"]["adjusted"]["high_vs_low"]["significant"] is True

    arts = runner.save_raw_table(rows, stem="runs")
    assert arts == {"csv": "runs.csv"}
    manifest_path = runner.save_manifest({"experiment": "toy_shock", "artifacts": arts, "tests": tests})
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved["model_id"] == "genesis-epoch5-pilot"
    assert saved["schema_version"] == "1.0"
    assert saved["semantics_version"] == "1.0"
    assert "git_commit" in saved

    cfg_hash = canonical_config_hash({"b": 2, "a": 1})
    assert cfg_hash == canonical_config_hash({"a": 1, "b": 2})
    m = build_manifest(
        model_id="genesis-epoch5-pilot",
        schema_version="1.0",
        semantics_version="1.0",
        experiment_id="exp_01",
        config_hash_sha256=cfg_hash,
        seeds={"sim_seed": 42},
        limitations=["synthetic network"],
    )
    assert m["model_id"] == "genesis-epoch5-pilot"
    assert m["config_hash_sha256"] == cfg_hash
    assert m["env"]["python"]
