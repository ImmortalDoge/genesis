"""Single-run executor and resource-bounded SeriesRunner with C4 CSV/Parquet table persistence."""

from __future__ import annotations

import copy
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from genesis import MODEL_ID, SCHEMA_VERSION, SEMANTICS_VERSION
from genesis.analytics import validate_table_format, write_table_artifacts
from genesis.config import SimConfig
from genesis.core.chronicle import Chronicle
from genesis.core.decision_log import (
    VALID_DECISIONS_FORMATS,
    DecisionTracker,
    write_decisions_bin,
    write_decisions_jsonl,
)
from genesis.core.engine import step
from genesis.core.state import WorldState, build_kernel_params, create_initial_state
from genesis.events import EventEngine
from genesis.experiments.stats import compare_active_extensions
from genesis.platform.runner import (
    _EST_WORKER_RAM_MB,
    SeriesRunner as _PlatformSeriesRunner,
    _worker_process_init,
    compute_safe_workers,
)
from genesis.replay import ReplayRecorder
from genesis.settings import load_lab_settings
from genesis.storage import (
    METRICS_COLUMNS,
    build_run_manifest,
    extract_metrics_row,
    load_snapshot,
    save_json,
    save_snapshot,
)


@dataclass
class SeriesRunner(_PlatformSeriesRunner):
    """Epoch 1 SeriesRunner built on `genesis.platform.runner.SeriesRunner`."""

    model_id: str | None = MODEL_ID
    schema_version: str | None = SCHEMA_VERSION
    semantics_version: str | None = SEMANTICS_VERSION

    def _resolve_default_table_format(self) -> str:
        return load_lab_settings().tools.table_format


def execute_single_run(
    config: SimConfig,
    run_dir: str | Path,
    experiment_id: str,
    branch_name: str = "main",
    snapshot_ticks: list[int] | None = None,
    parent_snapshot_prefix: str | Path | None = None,
    output_format: str | None = None,
    *,
    record_replay: bool = False,
    replay_stride: int = 1,
    track_agents: Sequence[int] | None = None,
    track_auto: str | None = None,
    track_descendants: bool = False,
    max_tracked: int = 64,
    track_all: bool = False,
    decisions_format: str = "bin",
    allow_large_replay: bool = False,
) -> tuple[WorldState, list[dict[str, Any]], dict[str, Any]]:
    """Run a single simulation, saving config, manifest, CSV/Parquet metrics, chronicle, snapshots, and optional replay."""
    if output_format is None:
        output_format = load_lab_settings().tools.table_format
    validate_table_format(output_format)
    if replay_stride < 1:
        raise ValueError(f"replay_stride must be >= 1, got {replay_stride}.")
    if decisions_format not in VALID_DECISIONS_FORMATS:
        raise ValueError(
            f"Unsupported decisions_format {decisions_format!r}; expected one of {VALID_DECISIONS_FORMATS}."
        )

    decision_tracker = DecisionTracker.from_cli_and_config(
        config_tracked_ids=config.tracked_agent_ids,
        record_replay=record_replay,
        cli_track_agents=track_agents,
        cli_track_auto=track_auto,
        track_descendants=track_descendants,
        max_tracked=max_tracked,
        track_all=track_all,
    )
    if (
        decision_tracker is not None
        and decisions_format == "jsonl"
        and (track_all or max_tracked >= 256)
    ):
        warnings.warn(
            "Using `--decisions-format jsonl` with `--track-all` or `--max-tracked >= 256` may produce "
            "a very large text file and slow browser loading. Prefer `--decisions-format bin`.",
            UserWarning,
            stacklevel=2,
        )

    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    snap_set = set(snapshot_ticks or [])

    parent_snap_id: str | None = None
    parent_snap_sha: str | None = None
    if parent_snapshot_prefix is not None:
        state = load_snapshot(parent_snapshot_prefix)
        state.config = copy.deepcopy(config)
        if state.extensions or config.has_active_extensions():
            from genesis.extensions.registry import reconcile_extensions

            reconcile_extensions(state)
        parent_snap_id = str(parent_snapshot_prefix)
        meta_path = Path(f"{parent_snapshot_prefix}.json")
        if meta_path.is_file():
            with open(meta_path, "r", encoding="utf-8") as f:
                parent_snap_sha = json.load(f).get("state_hash_sha256")
    else:
        state = create_initial_state(config)

    # Save unmutated config so CLI tracking/replay flags never alter config_hash_sha256
    config.to_yaml(out / "config.yaml")
    manifest = build_run_manifest(
        experiment_id=experiment_id,
        branch_name=branch_name,
        config=config,
        parent_snapshot_id=parent_snap_id,
        parent_snapshot_sha256=parent_snap_sha,
    )
    save_json(manifest, out / "manifest.json")

    chronicle = Chronicle(window=config.chronicle_window, drop_frac=config.chronicle_drop_frac)
    chronicle.initialize(state)
    ev_engine = EventEngine(config.events, state.width, state.height)

    rows: list[dict[str, Any]] = []
    extinction_tick: int | None = None
    ticks_to_run = max(0, config.horizon - state.tick)

    replay_recorder: ReplayRecorder | None = None
    if record_replay:
        replay_recorder = ReplayRecorder(
            run_dir=out,
            state=state,
            config=config,
            experiment_id=experiment_id,
            branch_name=branch_name,
            parent_snapshot_id=parent_snap_id,
            replay_stride=replay_stride,
            decisions_format=decisions_format,
            decision_tracker=decision_tracker,
            allow_large_replay=allow_large_replay,
            ticks_to_run=ticks_to_run,
        )
    elif decision_tracker is not None:
        decision_tracker.initialize_from_state(state)

    params = build_kernel_params(state.config)
    for _ in range(ticks_to_run):
        stats = step(
            state,
            event_engine=ev_engine,
            chronicle=chronicle,
            collect_gene_stats=True,
            params=params,
            decision_tracker=decision_tracker,
        )
        rows.append(extract_metrics_row(state, stats))
        if replay_recorder is not None:
            replay_recorder.on_tick_complete(state, event_engine=ev_engine)
        if state.tick in snap_set:
            save_snapshot(state, out / "snapshots" / f"tick_{state.tick:06d}")
        if stats.n_alive == 0 and extinction_tick is None:
            extinction_tick = stats.tick

    ext_cols: tuple[str, ...] = ()
    if state._ext_runtime is not None and state._ext_runtime.active:
        ext_cols = ("deaths_ext", "ext_energy_drain") + state._ext_runtime.metric_column_names()
    written_metrics = write_table_artifacts(
        rows=rows,
        out_dir=out,
        stem="metrics",
        fmt=output_format,
        fieldnames=METRICS_COLUMNS + ext_cols,
    )
    chronicle.save_jsonl(out / "chronicle.jsonl")

    artifacts: dict[str, Any] = {
        "metrics": written_metrics.get("csv") or written_metrics.get("parquet"),
        **({"metrics_csv": written_metrics["csv"]} if "csv" in written_metrics else {}),
        **({"metrics_parquet": written_metrics["parquet"]} if "parquet" in written_metrics else {}),
        "chronicle": "chronicle.jsonl",
    }

    if replay_recorder is not None:
        replay_recorder.close(state=state, event_engine=ev_engine)
        artifacts["replay"] = "replay/replay_meta.json"
    elif decision_tracker is not None and decision_tracker.total_records > 0:
        soa = decision_tracker.collect_soa()
        if decisions_format == "jsonl":
            write_decisions_jsonl(soa, out / "decisions.jsonl")
            artifacts["decisions"] = "decisions.jsonl"
        else:
            write_decisions_bin(soa, out / "decisions.bin.gz")
            artifacts["decisions"] = "decisions.bin.gz"

    manifest["artifacts"] = artifacts
    manifest["result"] = {
        "status": "completed",
        "final_tick": state.tick,
        "extinct": state.n_alive == 0,
        "extinction_tick": extinction_tick,
    }
    save_json(manifest, out / "manifest.json")
    return state, rows, manifest


def verify_paired_manifests_extensions(
    manifest_a: dict[str, Any],
    manifest_b: dict[str, Any],
    *,
    check_config_hash: bool = True,
    raise_on_mismatch: bool = True,
) -> dict[str, Any]:
    """Check ADR-0003 `active_extensions` compatibility between paired A/B manifests."""
    return compare_active_extensions(
        manifest_a,
        manifest_b,
        check_config_hash=check_config_hash,
        raise_on_mismatch=raise_on_mismatch,
    )
