"""CLI entry point for Genesis Epoch 1 v0.2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genesis.analytics import VALID_TABLE_FORMATS, query_parquet_duckdb, read_table
from genesis.config import EventSpec, SimConfig
from genesis.core.decision_log import VALID_DECISIONS_FORMATS
from genesis.settings import LabSettings, load_lab_settings, runtime_capabilities
from genesis.experiments import (
    execute_single_run,
    run_b1_ablation,
    run_b2_behavior_sweep,
    run_benchmarks,
    run_climate_ab,
    run_e1_calibration,
    run_e1_extinction_boundary,
    run_e2_prime_gradient,
    run_e2_selection,
    run_e3_drought,
    run_e3_prime_drought_deep,
    run_e4_order_sensitivity,
    run_e8_inbreeding,
    run_e9_repro_strategy,
    run_e10_pheromones,
    run_e11_aging_grandmother,
    run_e12_virology_island,
    run_e13_large_red_queen,
    run_e13_red_queen_mhc,
    run_e14_large_virulence,
    run_e14_virulence_tradeoff,
    run_e15_latency_seasonality,
    run_e15_seasonality_sweep,
    run_e16_dfe_rescue,
    run_e16_long_dfe_rescue,
    run_e17_mullers_ratchet,
    run_ext_benchmarks,
    run_isolated_island,
)
from genesis.handover import export_handover_1_to_2
from genesis.storage import load_snapshot
from genesis.worldgen.preview import render_config_map_preview


def _parse_agent_ids(raw: str | None) -> list[int] | None:
    if raw is None or not raw.strip():
        return None
    out: list[int] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        try:
            out.append(int(s))
        except ValueError as exc:
            raise ValueError(f"Invalid agent ID {s!r} in --track-agents.") from exc
    return out


def _add_settings_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--settings",
        type=str,
        default=None,
        help="Path to lab_settings.yaml (default: GENESIS_SETTINGS env > configs/lab_settings.local.yaml > configs/lab_settings.yaml)",
    )


def _resolve_settings(args: argparse.Namespace) -> LabSettings:
    explicit = getattr(args, "settings", None)
    if explicit is None:
        explicit = getattr(args, "global_settings", None)
    return load_lab_settings(explicit)


def _add_replay_and_tracking_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--record-replay",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Record compact offline replay into <out>/replay/ (overrides lab_settings.yaml)",
    )
    p.add_argument("--replay-stride", type=int, default=None, help="Record frame every N ticks (default: 1)")
    p.add_argument(
        "--allow-large-replay",
        action="store_true",
        help="Override the 4 GB uncompressed replay safety refusal",
    )
    p.add_argument("--track-agents", type=str, default=None, help="Comma-separated agent IDs for ENG-07 logging")
    p.add_argument(
        "--track-auto",
        type=str,
        default=None,
        help="Auto-select agents for ENG-07: 'none' or 'sample:K' (default with --record-replay: sample:12)",
    )
    p.add_argument(
        "--track-descendants",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enroll offspring of tracked agents up to --max-tracked live agents",
    )
    p.add_argument(
        "--max-tracked",
        type=int,
        default=None,
        help="Maximum simultaneously alive tracked agents when --track-descendants is enabled (default: 64)",
    )
    p.add_argument("--track-all", action="store_true", help="Track ENG-07 Utility AI decisions for all alive agents")
    p.add_argument(
        "--decisions-format",
        type=str,
        choices=VALID_DECISIONS_FORMATS,
        default=None,
        help="ENG-07 decision log format: compact binary 'bin' (default) or text 'jsonl'",
    )


def _cmd_run(args: argparse.Namespace) -> None:
    lab = _resolve_settings(args)
    tools = lab.tools
    cfg = SimConfig.from_yaml(args.config) if args.config else SimConfig()
    if args.seed is not None:
        cfg.sim_seed = args.seed
    if args.ticks is not None:
        cfg.horizon = args.ticks
    snaps = [int(x) for x in args.snapshot_at] if args.snapshot_at else None
    out_dir = Path(args.out)

    output_format = args.format if args.format is not None else tools.table_format
    record_replay = args.record_replay if args.record_replay is not None else tools.record_replay
    replay_stride = args.replay_stride if args.replay_stride is not None else tools.replay_stride
    track_auto = args.track_auto if args.track_auto is not None else tools.track_auto
    track_descendants = (
        args.track_descendants if args.track_descendants is not None else tools.track_descendants
    )
    max_tracked = args.max_tracked if args.max_tracked is not None else tools.max_tracked
    decisions_format = (
        args.decisions_format if args.decisions_format is not None else tools.decisions_format
    )

    state, rows, manifest = execute_single_run(
        cfg,
        run_dir=out_dir,
        experiment_id=out_dir.name,
        snapshot_ticks=snaps,
        output_format=output_format,
        record_replay=record_replay,
        replay_stride=replay_stride,
        track_agents=_parse_agent_ids(args.track_agents),
        track_auto=track_auto,
        track_descendants=track_descendants,
        max_tracked=max_tracked,
        track_all=args.track_all,
        decisions_format=decisions_format,
        allow_large_replay=args.allow_large_replay,
    )
    replay_note = " +replay" if record_replay else ""
    print(
        f"Done: tick={state.tick}, n_alive={state.n_alive}, "
        f"food={state.total_food():.1f}, out={out_dir}{replay_note}"
    )


def _cmd_branch(args: argparse.Namespace) -> None:
    lab = _resolve_settings(args)
    tools = lab.tools
    cfg = SimConfig.from_yaml(args.config) if args.config else SimConfig()
    if args.ticks is not None:
        cfg.horizon = args.ticks
    if args.drought:
        cfg.events.append(
            EventSpec(
                id="drought_branch",
                type="drought",
                start_tick=args.drought_start,
                duration=args.drought_duration,
                region={"kind": "circle", "cx": 18, "cy": 32, "radius": 10},
                params={"m_r": 0.3, "m_K": 0.6},
            )
        )
    out_dir = Path(args.out)

    output_format = args.format if args.format is not None else tools.table_format
    record_replay = args.record_replay if args.record_replay is not None else tools.record_replay
    replay_stride = args.replay_stride if args.replay_stride is not None else tools.replay_stride
    track_auto = args.track_auto if args.track_auto is not None else tools.track_auto
    track_descendants = (
        args.track_descendants if args.track_descendants is not None else tools.track_descendants
    )
    max_tracked = args.max_tracked if args.max_tracked is not None else tools.max_tracked
    decisions_format = (
        args.decisions_format if args.decisions_format is not None else tools.decisions_format
    )

    state, _, _ = execute_single_run(
        cfg,
        run_dir=out_dir,
        experiment_id=out_dir.name,
        branch_name=args.name,
        parent_snapshot_prefix=args.parent_snapshot,
        output_format=output_format,
        record_replay=record_replay,
        replay_stride=replay_stride,
        track_agents=_parse_agent_ids(args.track_agents),
        track_auto=track_auto,
        track_descendants=track_descendants,
        max_tracked=max_tracked,
        track_all=args.track_all,
        decisions_format=decisions_format,
        allow_large_replay=args.allow_large_replay,
    )
    replay_note = " +replay" if record_replay else ""
    print(
        f"Branch '{args.name}' finished: tick={state.tick}, "
        f"n_alive={state.n_alive}, out={out_dir}{replay_note}"
    )


def _cmd_view(args: argparse.Namespace) -> None:
    from genesis.viewer.server import serve_viewer

    serve_viewer(
        run_a=args.run_dir,
        run_b=args.compare,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )


def _cmd_map_preview(args: argparse.Namespace) -> None:
    cfg = SimConfig.from_yaml(args.config) if args.config else SimConfig()
    if args.mode is not None:
        cfg.map.mode = args.mode
    if args.preset is not None:
        cfg.map.preset = args.preset
    if args.archetype is not None:
        cfg.map.procedural.world_archetype = args.archetype
    if args.seed is not None:
        cfg.map.map_seed = args.seed
    if args.size is not None:
        cfg.map.width = args.size
        cfg.map.height = args.size
    cfg.validate()

    out_path, m = render_config_map_preview(
        cfg,
        args.out,
        delta_t=args.delta_t,
        delta_m=args.delta_m,
    )
    print(
        f"Saved map preview to {out_path} "
        f"(mode={cfg.map.mode}, archetype={cfg.map.procedural.world_archetype}, "
        f"components={m.metadata.get('n_components')}, has_island_spawn={m.metadata.get('has_island_spawn')})"
    )


def _cmd_benchmark(args: argparse.Namespace) -> None:
    if args.extensions:
        res = run_ext_benchmarks(ticks=args.ticks, n_seeds=args.n_seeds)
    else:
        res = run_benchmarks(ticks=args.ticks, n_seeds=args.n_seeds)
    print(json.dumps(res, indent=2))


def _cmd_experiment(args: argparse.Namespace) -> None:
    lab = _resolve_settings(args)
    out_dir = Path(args.out)
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds)) if args.n_seeds else None
    table_fmt = args.format if args.format is not None else lab.tools.table_format
    kw = {
        "cpu_frac": args.max_cpu_frac,
        "max_ram_gb": args.max_ram_gb,
        "table_format": table_fmt,
    }
    if args.exp == "e1":
        rep = run_e1_calibration(out_dir, seeds=seeds, horizon=args.ticks or 1000, **kw)
    elif args.exp == "e1_boundary":
        rep = run_e1_extinction_boundary(out_dir, seeds=seeds, horizon=args.ticks or 1000, **kw)
    elif args.exp == "e2":
        rep = run_e2_selection(out_dir, seeds=seeds, horizon=args.ticks or 2000, **kw)
    elif args.exp == "e2_prime":
        rep = run_e2_prime_gradient(out_dir, seeds=seeds, horizon=args.ticks or 2000, **kw)
    elif args.exp == "e3":
        rep = run_e3_drought(out_dir, seeds=seeds, **kw)
    elif args.exp == "e3_prime":
        rep = run_e3_prime_drought_deep(out_dir, seeds=seeds, **kw)
    elif args.exp == "e4":
        rep = run_e4_order_sensitivity(out_dir, seeds=seeds, horizon=args.ticks or 2000, **kw)
    elif args.exp == "b1_ablation":
        rep = run_b1_ablation(out_dir, seeds=seeds, **kw)
    elif args.exp == "b2_behavior":
        rep = run_b2_behavior_sweep(out_dir, seeds=seeds, horizon=args.ticks or 2000, **kw)
    elif args.exp == "climate_ab":
        rep = run_climate_ab(out_dir, seeds=seeds, delta_t=args.delta_t, delta_m=args.delta_m, **kw)
    elif args.exp == "isolated_island":
        rep = run_isolated_island(out_dir, seeds=seeds, horizon=args.ticks or 1200, **kw)
    elif args.exp == "e8":
        rep = run_e8_inbreeding(out_dir, seeds=seeds, horizon=args.ticks or 2500, **kw)
    elif args.exp == "e9":
        rep = run_e9_repro_strategy(out_dir, seeds=seeds, horizon=args.ticks or 2000, **kw)
    elif args.exp == "e10":
        rep = run_e10_pheromones(out_dir, seeds=seeds, **kw)
    elif args.exp == "e11":
        rep = run_e11_aging_grandmother(out_dir, seeds=seeds, horizon=args.ticks or 1500, **kw)
    elif args.exp == "e12":
        rep = run_e12_virology_island(out_dir, seeds=seeds, horizon=args.ticks or 2000, **kw)
    elif args.exp == "e13":
        rep = run_e13_red_queen_mhc(out_dir, seeds=seeds, horizon=args.ticks or 2000, **kw)
    elif args.exp == "e14":
        rep = run_e14_virulence_tradeoff(out_dir, seeds=seeds, horizon=args.ticks or 2000, **kw)
    elif args.exp == "e15":
        rep = run_e15_latency_seasonality(out_dir, seeds=seeds, horizon=args.ticks or 2000, **kw)
    elif args.exp == "e16":
        rep = run_e16_dfe_rescue(out_dir, seeds=seeds, horizon=args.ticks or 2500, **kw)
    elif args.exp == "e17":
        rep = run_e17_mullers_ratchet(out_dir, seeds=seeds, horizon=args.ticks or 2000, **kw)
    elif args.exp == "e13_large":
        rep = run_e13_large_red_queen(
            out_dir,
            seeds=seeds,
            horizon=args.ticks or 2000,
            reseed_interval=args.reseed_interval,
            reseed_count=args.reseed_count,
            **kw,
        )
    elif args.exp == "e14_large":
        rep = run_e14_large_virulence(
            out_dir,
            seeds=seeds,
            horizon=args.ticks or 2000,
            reseed_interval=args.reseed_interval,
            reseed_count=args.reseed_count,
            **kw,
        )
    elif args.exp == "e15_sweep":
        rep = run_e15_seasonality_sweep(out_dir, seeds=seeds, horizon=args.ticks or 2000, **kw)
    elif args.exp == "e16_long":
        rep = run_e16_long_dfe_rescue(
            out_dir,
            seeds=seeds,
            horizon=args.ticks or 4000,
            branch_tick=args.branch_tick or 2800,
            **kw,
        )
    else:
        raise ValueError(f"Unknown experiment: {args.exp}")
    print(json.dumps(rep, indent=2, ensure_ascii=False))


def _cmd_handover(args: argparse.Namespace) -> None:
    state = load_snapshot(args.snapshot)
    meta = export_handover_1_to_2(state, args.out, r_min=args.r_min)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def _cmd_query(args: argparse.Namespace) -> None:
    lab = _resolve_settings(args)
    if lab.tools.sql_engine == "disabled":
        raise RuntimeError(
            "SQL queries are disabled by lab_settings.yaml (`tools.sql_engine: disabled`). "
            "Set `tools.sql_engine: duckdb` to enable `genesis query`."
        )
    rows = query_parquet_duckdb(args.sql)
    if args.format == "json":
        print(json.dumps(rows, indent=2, ensure_ascii=False, default=str))
        return
    if args.format == "csv":
        import csv as _csv
        import io

        if not rows:
            return
        buf = io.StringIO()
        w = _csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
        print(buf.getvalue(), end="")
        return
    # Compact aligned text table
    if not rows:
        print("(0 rows)")
        return
    cols = list(rows[0].keys())
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    header = " | ".join(c.ljust(widths[c]) for c in cols)
    sep = "-+-".join("-" * widths[c] for c in cols)
    print(header)
    print(sep)
    for r in rows:
        print(" | ".join(str(r.get(c, "")).ljust(widths[c]) for c in cols))


def _cmd_settings(args: argparse.Namespace) -> None:
    lab = _resolve_settings(args)
    print(json.dumps(runtime_capabilities(lab), indent=2, ensure_ascii=False))


def _cmd_plot(args: argparse.Namespace) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_path = Path(args.run_dir)
    pq_path = run_path / "metrics.parquet"
    csv_path = run_path / "metrics.csv"
    if pq_path.is_file():
        metrics_path = pq_path
    elif csv_path.is_file():
        metrics_path = csv_path
    else:
        raise FileNotFoundError(
            f"Neither metrics.csv nor metrics.parquet found in {run_path}."
        )

    ticks, pop, food, g_v, g_s, g_m = [], [], [], [], [], []
    for row in read_table(metrics_path):
        ticks.append(int(row["tick"]))
        pop.append(int(row["n_alive"]))
        food.append(float(row["total_food"]))
        mv, ms, mm = row.get("mean_vision"), row.get("mean_storage"), row.get("mean_mobility")
        g_v.append(float(mv) if mv not in ("", None) else float("nan"))
        g_s.append(float(ms) if ms not in ("", None) else float("nan"))
        g_m.append(float(mm) if mm not in ("", None) else float("nan"))

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(ticks, pop, label="Population")
    axes[0].set_ylabel("Agents")
    axes[0].legend()
    axes[1].plot(ticks, food, color="green", label="Total Food")
    axes[1].set_ylabel("Food")
    axes[1].legend()
    axes[2].plot(ticks, g_v, label="vision")
    axes[2].plot(ticks, g_s, label="storage")
    axes[2].plot(ticks, g_m, label="mobility")
    axes[2].set_ylabel("Mean Gene")
    axes[2].set_xlabel("Tick")
    axes[2].legend()
    fig.tight_layout()
    out_png = Path(args.out) if args.out else run_path / "summary.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"Saved plot to {out_png}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="genesis", description="Genesis Epoch 1 v0.2 CLI")
    parser.add_argument(
        "--settings",
        dest="global_settings",
        type=str,
        default=None,
        help="Path to lab_settings.yaml (default: GENESIS_SETTINGS env > configs/lab_settings.local.yaml > configs/lab_settings.yaml)",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Execute a single simulation run")
    p_run.add_argument("--config", type=str, default=None)
    p_run.add_argument("--seed", type=int, default=None)
    p_run.add_argument("--ticks", type=int, default=None)
    p_run.add_argument("--snapshot-at", nargs="*", default=[])
    p_run.add_argument("--format", type=str, choices=VALID_TABLE_FORMATS, default=None)
    _add_settings_arg(p_run)
    _add_replay_and_tracking_args(p_run)
    p_run.add_argument("--out", type=str, required=True)
    p_run.set_defaults(func=_cmd_run)

    p_br = sub.add_parser("branch", help="Fork a branch from a saved snapshot")
    p_br.add_argument("--parent-snapshot", type=str, required=True)
    p_br.add_argument("--config", type=str, default=None)
    p_br.add_argument("--name", type=str, default="branch")
    p_br.add_argument("--ticks", type=int, default=None)
    p_br.add_argument("--drought", action="store_true")
    p_br.add_argument("--drought-start", type=int, default=401)
    p_br.add_argument("--drought-duration", type=int, default=150)
    p_br.add_argument("--format", type=str, choices=VALID_TABLE_FORMATS, default=None)
    _add_settings_arg(p_br)
    _add_replay_and_tracking_args(p_br)
    p_br.add_argument("--out", type=str, required=True)
    p_br.set_defaults(func=_cmd_branch)

    p_view = sub.add_parser("view", help="Launch offline read-only HTML5 Canvas web viewer")
    p_view.add_argument("run_dir", type=str, help="Run directory containing replay/replay_meta.json")
    p_view.add_argument("--compare", type=str, default=None, help="Optional second run directory for A/B compare")
    p_view.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_view.add_argument("--port", type=int, default=0, help="Bind port (default: 0 = auto free port)")
    p_view.add_argument("--no-browser", action="store_true", help="Do not automatically open web browser")
    p_view.set_defaults(func=_cmd_view)

    p_mp = sub.add_parser("map-preview", help="Render 4/5-panel PNG preview of a worldgen map")
    p_mp.add_argument("--config", type=str, default=None)
    p_mp.add_argument("--mode", type=str, choices=["preset", "procedural", "hybrid"], default=None)
    p_mp.add_argument("--preset", type=str, default=None)
    p_mp.add_argument("--archetype", type=str, choices=["natural", "isolated_island"], default=None)
    p_mp.add_argument("--seed", type=int, default=None)
    p_mp.add_argument("--size", type=int, default=None)
    p_mp.add_argument("--delta-t", type=float, default=0.0)
    p_mp.add_argument("--delta-m", type=float, default=0.0)
    p_mp.add_argument("--out", type=str, required=True)
    p_mp.set_defaults(func=_cmd_map_preview)

    p_bench = sub.add_parser("benchmark", help="Run active-biology 100 / 1,000 / 10,000 agent benchmarks (95%% CI, us/agent)")
    p_bench.add_argument("--ticks", type=int, default=60)
    p_bench.add_argument("--n-seeds", type=int, default=5)
    p_bench.add_argument(
        "--extensions",
        action="store_true",
        help="Run ADR-0003 C2-ext 10k-agent extension throughput benchmarks (clean, noop, virology, genetics_ext, joint)",
    )
    p_bench.set_defaults(func=_cmd_benchmark)

    p_exp = sub.add_parser(
        "experiment",
        help="Run E1..E4, E2', E3', B1_ablation, B2_behavior, climate_ab, isolated_island, E8..E11, or E12..E17",
    )
    p_exp.add_argument(
        "exp",
        choices=[
            "e1",
            "e1_boundary",
            "e2",
            "e2_prime",
            "e3",
            "e3_prime",
            "e4",
            "b1_ablation",
            "b2_behavior",
            "climate_ab",
            "isolated_island",
            "e8",
            "e9",
            "e10",
            "e11",
            "e12",
            "e13",
            "e14",
            "e15",
            "e16",
            "e17",
            "e13_large",
            "e14_large",
            "e15_sweep",
            "e16_long",
        ],
    )
    p_exp.add_argument("--out", type=str, required=True)
    p_exp.add_argument("--n-seeds", type=int, default=None)
    p_exp.add_argument("--seed-start", type=int, default=0)
    p_exp.add_argument("--ticks", type=int, default=None)
    p_exp.add_argument("--branch-tick", type=int, default=None)
    p_exp.add_argument("--reseed-interval", type=int, default=None)
    p_exp.add_argument("--reseed-count", type=int, default=15)
    p_exp.add_argument("--delta-t", type=float, default=6.0)
    p_exp.add_argument("--delta-m", type=float, default=0.0)
    p_exp.add_argument("--format", type=str, choices=VALID_TABLE_FORMATS, default=None)
    _add_settings_arg(p_exp)
    p_exp.add_argument("--max-cpu-frac", type=float, default=0.8)
    p_exp.add_argument("--max-ram-gb", type=float, default=8.0)
    p_exp.set_defaults(func=_cmd_experiment)

    p_plot = sub.add_parser("plot", help="Plot summary PNG from a run directory")
    p_plot.add_argument("run_dir", type=str)
    p_plot.add_argument("--out", type=str, default=None)
    p_plot.set_defaults(func=_cmd_plot)

    p_query = sub.add_parser("query", help="Run ad-hoc DuckDB SQL query over runs/*.parquet (requires genesis[analytics])")
    p_query.add_argument("sql", type=str, help="SQL query (e.g. SELECT * FROM read_parquet('runs/**/runs.parquet'))")
    p_query.add_argument("--format", type=str, choices=["table", "json", "csv"], default="table")
    _add_settings_arg(p_query)
    p_query.set_defaults(func=_cmd_query)

    p_hand = sub.add_parser("handover", help="Export Epoch 1 -> Epoch 2 Handover bundle from a snapshot")
    p_hand.add_argument("--snapshot", type=str, required=True, help="Snapshot prefix (without .npz/.json)")
    p_hand.add_argument("--out", type=str, required=True, help="Output directory for Handover 1->2 bundle")
    p_hand.add_argument("--r-min", type=float, default=None, help="Minimum Wright relatedness r for alive_kinship_csr")
    p_hand.set_defaults(func=_cmd_handover)

    p_set = sub.add_parser("settings", help="Inspect effective lab_settings.yaml and installed tool capabilities")
    _add_settings_arg(p_set)
    p_set.set_defaults(func=_cmd_settings)

    parsed = parser.parse_args(argv)
    parsed.func(parsed)


if __name__ == "__main__":
    main()
