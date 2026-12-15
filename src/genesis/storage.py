"""Compressed full snapshots (.npz + .json), manifests with semantics_version, and CSV metrics storage."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numba
import numpy as np
import scipy

from genesis import MODEL_ID, SCHEMA_VERSION, SEMANTICS_VERSION
from genesis.config import SimConfig
from genesis.core.genetics import GENE_NAMES
from genesis.core.pedigree import IBD_BUF_CAP
from genesis.core.rng import rng_states_from_json_strings, rng_states_to_json_strings
from genesis.core.state import (
    EnergyLedger,
    FoodLedger,
    TickStats,
    WorldState,
    compute_state_hash,
    rebuild_bookkeeping,
)


class IncompatibleSnapshotError(ValueError):
    """Raised when loading a snapshot with a mismatched schema_version."""


def save_snapshot(state: WorldState, prefix: str | Path) -> tuple[Path, Path, str]:
    """Save complete WorldState (including all static map layers) to `<prefix>.npz` and `<prefix>.json`.

    Returns (npz_path, json_path, state_hash_sha256).
    """
    p = Path(prefix)
    p.parent.mkdir(parents=True, exist_ok=True)
    npz_path = Path(f"{p}.npz")
    json_path = Path(f"{p}.json")

    if (
        state._bookkeeping_n_alive != state.n_alive
        or state._bookkeeping_next_agent_id != state.next_agent_id
    ):
        rebuild_bookkeeping(state)

    state_hash = compute_state_hash(state)

    has_ext = bool(state.extensions)
    npz_payload: dict[str, np.ndarray] = {
        # Full static map layers (ENG-03, C3 #2/#3)
        "biome_id": state.biome_id,
        "k_base": state.k_base,
        "r_base": state.r_base,
        "max_density": state.max_density,
        "move_cost_mult": state.move_cost_mult,
        "passable": state.passable,
        "elevation": state.elevation,
        "temperature_base": state.temperature_base,
        "moisture": state.moisture,
        "river_mask": state.river_mask,
        "component_id": state.component_id,
        # Dynamic map layers
        "food": state.food,
        "k_eff": state.k_eff,
        "r_eff": state.r_eff,
        "agent_count": state.agent_count,
        "trail": state.trail,
        # Agent SoA pool
        "agent_id": state.agent_id,
        "alive": state.alive,
        "x": state.x,
        "y": state.y,
        "energy": state.energy,
        "age": state.age,
        "last_action": state.last_action,
        "heading": state.heading,
        "mem_x": state.mem_x,
        "mem_y": state.mem_y,
        "mem_food": state.mem_food,
        "mem_tick": state.mem_tick,
        "genome": state.genome,
        "sex": state.sex,
        "repro_cooldown": state.repro_cooldown,
        "temperament": state.temperament,
        "lineage_id": state.lineage_id,
        "parent_a_id": state.parent_a_id,
        "parent_b_id": state.parent_b_id,
        "inbreeding_f": state.inbreeding_f,
        "chrom_a": state.chrom_a,
        "chrom_b": state.chrom_b,
        "generation": state.generation,
        "birth_tick": state.birth_tick,
        "birth_x": state.birth_x,
        "birth_y": state.birth_y,
        "birth_biome": state.birth_biome,
        # PedigreeTable strictly [:next_agent_id] (§3.2)
        "ped_parent_a": state.ped_parent_a[: state.next_agent_id],
        "ped_parent_b": state.ped_parent_b[: state.next_agent_id],
        "ped_f": state.ped_f[: state.next_agent_id],
        # Pool & lineage bookkeeping + PRNG
        "free_slots": state.free_slots,
        "alive_by_id": state.alive_by_id[: state.n_alive],
        "lineage_counts": state.lineage_counts,
        "rng_states": state.rng_states,
    }
    ext_meta_block: dict[str, Any] = {}
    if has_ext:
        for name in sorted(state.extensions.keys()):
            ext_state = state.extensions[name]
            array_keys = sorted(ext_state.arrays.keys())
            for k in array_keys:
                if "__" in k:
                    raise ValueError(f"Extension {name!r} array key must not contain '__': {k!r}")
                npz_payload[f"ext__{name}__{k}"] = ext_state.arrays[k]
            ext_meta_block[name] = {
                "name": ext_state.name,
                "ext_id": int(ext_state.ext_id),
                "version": str(ext_state.version),
                "state_schema_version": str(ext_state.state_schema_version),
                "array_keys": array_keys,
                "meta": dict(ext_state.meta),
            }

    np.savez_compressed(npz_path, **npz_payload)

    meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "semantics_version": SEMANTICS_VERSION,
        "model_id": MODEL_ID,
        "tick": int(state.tick),
        "width": int(state.width),
        "height": int(state.height),
        "n_free": int(state.n_free),
        "n_alive": int(state.n_alive),
        "active_lineages": int(state.active_lineages),
        "next_agent_id": int(state.next_agent_id),
        "initial_food_total": float(state.initial_food_total),
        "config": state.config.to_dict(),
        "rng_states": rng_states_to_json_strings(state.rng_states),
        "applied_one_shot_events": list(state.applied_one_shot_events),
        "food_ledger": state.food_ledger.to_dict(include_ext=has_ext),
        "energy_ledger": state.energy_ledger.to_dict(include_ext=has_ext),
        "state_hash_sha256": state_hash,
    }
    if has_ext:
        meta["extensions"] = ext_meta_block
        if state._ext_runtime is not None:
            meta["active_extensions"] = state._ext_runtime.active_extensions_manifest()
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, allow_nan=False)

    return npz_path, json_path, state_hash


def load_snapshot(prefix: str | Path) -> WorldState:
    """Load complete WorldState directly from `<prefix>.npz` and `<prefix>.json` (preserving modified map layers)."""
    p = Path(prefix)
    npz_path = Path(f"{p}.npz")
    json_path = Path(f"{p}.json")

    with open(json_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    ver = meta.get("schema_version")
    if ver != SCHEMA_VERSION:
        raise IncompatibleSnapshotError(
            f"Snapshot schema_version {ver!r} != current {SCHEMA_VERSION!r}."
        )

    cfg = SimConfig.from_dict(meta["config"], validate_extensions=False)

    with np.load(npz_path) as data:
        rng_npz = data["rng_states"].astype(np.uint64).copy()
        rng_json = rng_states_from_json_strings(meta["rng_states"])
        if not np.array_equal(rng_npz, rng_json):
            raise ValueError("Snapshot RNG state mismatch between .npz and .json!")

        biome_id = data["biome_id"].copy()
        h, w = biome_id.shape
        alive = data["alive"].copy()
        cap = int(alive.shape[0])
        n_alive = int(meta["n_alive"])

        alive_by_id = np.empty(cap, dtype=np.int32)
        has_alive_by_id = "alive_by_id" in data
        if has_alive_by_id and n_alive > 0:
            alive_by_id[:n_alive] = data["alive_by_id"].astype(np.int32)

        lineage_counts = data["lineage_counts"].astype(np.int32).copy()
        active_lineages = int(meta.get("active_lineages", int(np.count_nonzero(lineage_counts))))
        next_aid = int(meta["next_agent_id"])

        ped_cap = max(65_536, next_aid + n_alive + 256)
        ped_pa = np.full(ped_cap, -1, dtype=np.int32)
        ped_pb = np.full(ped_cap, -1, dtype=np.int32)
        ped_f = np.zeros(ped_cap, dtype=np.float32)
        if next_aid > 0:
            ped_pa[:next_aid] = data["ped_parent_a"].astype(np.int32)
            ped_pb[:next_aid] = data["ped_parent_b"].astype(np.int32)
            ped_f[:next_aid] = data["ped_f"].astype(np.float32)

        state = WorldState(
            config=cfg,
            tick=int(meta["tick"]),
            width=int(w),
            height=int(h),
            biome_id=biome_id,
            k_base=data["k_base"].copy(),
            r_base=data["r_base"].copy(),
            max_density=data["max_density"].copy(),
            move_cost_mult=data["move_cost_mult"].copy(),
            passable=data["passable"].copy(),
            elevation=data["elevation"].copy(),
            temperature_base=data["temperature_base"].copy(),
            moisture=data["moisture"].copy(),
            river_mask=data["river_mask"].copy(),
            component_id=data["component_id"].copy(),
            food=data["food"].copy(),
            k_eff=data["k_eff"].copy(),
            r_eff=data["r_eff"].copy(),
            agent_count=data["agent_count"].copy(),
            trail=data["trail"].copy(),
            agent_id=data["agent_id"].copy(),
            alive=alive,
            x=data["x"].copy(),
            y=data["y"].copy(),
            energy=data["energy"].copy(),
            age=data["age"].copy(),
            last_action=data["last_action"].copy(),
            heading=data["heading"].copy(),
            mem_x=data["mem_x"].copy(),
            mem_y=data["mem_y"].copy(),
            mem_food=data["mem_food"].copy(),
            mem_tick=data["mem_tick"].copy(),
            genome=data["genome"].copy(),
            sex=data["sex"].copy(),
            repro_cooldown=data["repro_cooldown"].copy(),
            temperament=data["temperament"].copy(),
            lineage_id=data["lineage_id"].copy(),
            parent_a_id=data["parent_a_id"].copy(),
            parent_b_id=data["parent_b_id"].copy(),
            inbreeding_f=data["inbreeding_f"].copy(),
            chrom_a=data["chrom_a"].copy(),
            chrom_b=data["chrom_b"].copy(),
            generation=data["generation"].copy(),
            birth_tick=data["birth_tick"].copy(),
            birth_x=data["birth_x"].copy(),
            birth_y=data["birth_y"].copy(),
            birth_biome=data["birth_biome"].copy(),
            ped_parent_a=ped_pa,
            ped_parent_b=ped_pb,
            ped_f=ped_f,
            free_slots=data["free_slots"].copy(),
            n_free=int(meta["n_free"]),
            n_alive=n_alive,
            next_agent_id=next_aid,
            rng_states=rng_npz,
            alive_by_id=alive_by_id,
            order_buf=np.empty(cap, dtype=np.int32),
            lineage_counts=lineage_counts,
            trail_tmp=np.zeros((int(h), int(w)), dtype=np.float64),
            cell_head=np.full(int(h) * int(w), -1, dtype=np.int32),
            agent_next=np.full(cap, -1, dtype=np.int32),
            mate_slot=np.full(cap, -1, dtype=np.int32),
            mate_ready=np.zeros(cap, dtype=np.bool_),
            repro_paired_done=np.zeros(cap, dtype=np.bool_),
            ibd_nodes=np.empty(IBD_BUF_CAP, dtype=np.int32),
            ibd_phi=np.empty((IBD_BUF_CAP, IBD_BUF_CAP), dtype=np.float64),
            active_lineages=active_lineages,
            food_ledger=FoodLedger(**meta["food_ledger"]),
            energy_ledger=EnergyLedger(**meta["energy_ledger"]),
            applied_one_shot_events=list(meta.get("applied_one_shot_events", [])),
            initial_food_total=float(meta["initial_food_total"]),
            _bookkeeping_n_alive=n_alive,
            _bookkeeping_next_agent_id=int(meta["next_agent_id"]),
        )
        if not has_alive_by_id and n_alive > 0:
            rebuild_bookkeeping(state)

        # ADR-0003 §3.6: restore extension states and validate ext_id / state_schema_version
        ext_meta_map = meta.get("extensions")
        if ext_meta_map:
            from genesis.extensions.registry import REGISTRY, build_extension_runtime

            raw_exts = cfg.extensions or {}
            for name in sorted(ext_meta_map.keys()):
                em = ext_meta_map[name]
                raw_cfg = raw_exts.get(name, {}) if isinstance(raw_exts, dict) else {}
                class_path = raw_cfg.get("class_path") if isinstance(raw_cfg, dict) else None
                try:
                    ext = REGISTRY.get(name, class_path=class_path)
                except ValueError as exc:
                    raise IncompatibleSnapshotError(
                        f"Snapshot requires unregistered extension {name!r}: {exc}"
                    ) from exc
                snap_ext_id = int(em["ext_id"])
                snap_schema = str(em["state_schema_version"])
                if snap_ext_id != int(ext.ext_id):
                    raise IncompatibleSnapshotError(
                        f"Snapshot extension {name!r} ext_id={snap_ext_id} != runtime ext_id={ext.ext_id}."
                    )
                if snap_schema != str(ext.state_schema_version):
                    raise IncompatibleSnapshotError(
                        f"Snapshot extension {name!r} state_schema_version={snap_schema!r} "
                        f"!= runtime {ext.state_schema_version!r}."
                    )
                cfg_body = (
                    {k: v for k, v in raw_cfg.items() if k not in ("enabled", "class_path")}
                    if isinstance(raw_cfg, dict)
                    else {}
                )
                ext_cfg = ext.parse_config(cfg_body)
                ext_state = ext.create_state(state, ext_cfg)
                ext_state.version = str(em.get("version", ext.version))
                ext_state.meta = dict(em.get("meta", {}))
                ext_state.arrays = {}
                prefix_str = f"ext__{name}__"
                array_keys = em.get("array_keys")
                if array_keys is None:
                    array_keys = sorted(
                        k[len(prefix_str) :] for k in data.files if k.startswith(prefix_str)
                    )
                for ak in array_keys:
                    npz_key = f"{prefix_str}{ak}"
                    if npz_key not in data:
                        raise IncompatibleSnapshotError(
                            f"Snapshot missing extension array {npz_key!r} for extension {name!r}."
                        )
                    ext_state.arrays[ak] = data[npz_key].copy()
                for req_k in ext_state.agent_array_defaults:
                    if req_k not in ext_state.arrays:
                        raise IncompatibleSnapshotError(
                            f"Snapshot extension {name!r} missing required agent array {req_k!r}."
                        )
                try:
                    ext_state.validate_agent_lengths(state.cap)
                except ValueError as exc:
                    raise IncompatibleSnapshotError(str(exc)) from exc
                ext.restore_scratch(state, ext_state, ext_cfg)
                state.extensions[name] = ext_state
            try:
                cfg.validate(validate_extensions=True)
            except ValueError as exc:
                raise IncompatibleSnapshotError(
                    f"Snapshot extension configuration is incompatible with current runtime: {exc}"
                ) from exc
            if cfg.has_active_extensions():
                state._ext_runtime = build_extension_runtime(state)
        elif cfg.extensions:
            try:
                cfg.validate(validate_extensions=True)
            except ValueError as exc:
                raise IncompatibleSnapshotError(
                    f"Snapshot extension configuration is incompatible with current runtime: {exc}"
                ) from exc

    expected_hash = meta.get("state_hash_sha256")
    actual_hash = compute_state_hash(state)
    if expected_hash is not None and actual_hash != expected_hash:
        raise ValueError(
            f"Loaded snapshot hash mismatch: expected {expected_hash}, got {actual_hash}."
        )
    return state


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "not-a-git-repo"


def file_sha256(path: str | Path) -> str | None:
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def runtime_env_info() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "scipy": scipy.__version__,
        "platform": f"{sys.platform}-{platform.machine()}",
    }


def build_run_manifest(
    experiment_id: str,
    branch_name: str,
    config: SimConfig,
    parent_snapshot_id: str | None = None,
    parent_snapshot_sha256: str | None = None,
    lockfile_path: str | Path = "requirements.lock",
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "semantics_version": SEMANTICS_VERSION,
        "model_id": MODEL_ID,
        "experiment_id": experiment_id,
        "branch_name": branch_name,
        "parent_snapshot_id": parent_snapshot_id,
        "parent_snapshot_sha256": parent_snapshot_sha256,
        "git_commit": get_git_commit(),
        "lockfile_sha256": file_sha256(lockfile_path),
        "env": runtime_env_info(),
        "seeds": {
            "map_seed": config.map.map_seed,
            "sim_seed": config.sim_seed,
        },
        "horizon": config.horizon,
        "config_hash_sha256": config.config_hash_sha256(),
        "config_path": "config.yaml",
        "interventions": [
            {
                "id": ev.id,
                "type": ev.type,
                "start_tick": ev.start_tick,
                "duration": ev.duration,
                "region": ev.region,
                "params": ev.params,
            }
            for ev in config.events
        ],
        "artifacts": {
            "metrics": "metrics.csv",
            "chronicle": "chronicle.jsonl",
        },
        "result": {
            "status": "running",
            "final_tick": 0,
            "extinct": False,
            "extinction_tick": None,
        },
        "limitations": [
            "fixed utility weights",
            "static biome_id during climate_shift (only K_eff and r_eff respond)",
        ],
    }
    if config.has_active_extensions():
        from genesis.extensions.base import ExtensionRuntime
        from genesis.extensions.registry import REGISTRY

        entries = REGISTRY.resolve_active_entries(config, validate_cross=False)
        tmp_rt = ExtensionRuntime(entries=entries, height=1, width=1, cap=1)
        manifest["active_extensions"] = tmp_rt.active_extensions_manifest()
    return manifest


def save_json(data: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


METRICS_COLUMNS: tuple[str, ...] = (
    "tick",
    "n_alive",
    "births",
    "deaths_starvation",
    "deaths_age",
    "deaths_load",
    "act_forage",
    "act_move",
    "act_reproduce",
    "act_share",
    "act_rest",
    "share_events",
    "share_energy_total",
    "share_loss",
    "total_food",
    "total_energy",
    "mean_energy",
    "mean_age",
    "mean_generation",
    "death_age_sum",
    "active_lineages",
    "mean_delta_t",
    "sex_ratio_f",
    "mate_pairs",
    "mean_inbreeding_f",
    "mean_n_hom",
    "mean_n_het",
    "mean_trail",
    "max_trail",
    "regen",
    "harvested",
    "cap_clip_loss",
    "shock_loss",
    *[f"mean_{name}" for name in GENE_NAMES],
    *[f"std_{name}" for name in GENE_NAMES],
)


def extract_metrics_row(state: WorldState, stats: TickStats) -> dict[str, Any]:
    row: dict[str, Any] = {
        "tick": stats.tick,
        "n_alive": stats.n_alive,
        "births": stats.births,
        "deaths_starvation": stats.deaths_starvation,
        "deaths_age": stats.deaths_age,
        "deaths_load": stats.deaths_load,
        "act_forage": stats.act_forage,
        "act_move": stats.act_move,
        "act_reproduce": stats.act_reproduce,
        "act_share": stats.act_share,
        "act_rest": stats.act_rest,
        "share_events": stats.share_events,
        "share_energy_total": round(stats.share_energy_total, 6),
        "share_loss": round(stats.share_loss, 6),
        "total_food": round(stats.total_food, 6),
        "total_energy": round(stats.total_energy, 6),
        "mean_energy": round(stats.mean_energy, 6),
        "mean_age": round(stats.mean_age, 4),
        "mean_generation": round(stats.mean_generation, 4),
        "death_age_sum": stats.death_age_sum,
        "active_lineages": stats.active_lineages,
        "mean_delta_t": round(stats.mean_delta_t, 4),
        "sex_ratio_f": round(stats.sex_ratio_f, 4),
        "mate_pairs": stats.mate_pairs,
        "mean_inbreeding_f": round(stats.mean_inbreeding_f, 6),
        "mean_n_hom": round(stats.mean_n_hom, 4),
        "mean_n_het": round(stats.mean_n_het, 4),
        "mean_trail": round(stats.mean_trail, 6),
        "max_trail": round(stats.max_trail, 6),
        "regen": round(state.food_ledger.tick_regen, 6),
        "harvested": round(state.food_ledger.tick_harvested, 6),
        "cap_clip_loss": round(state.food_ledger.tick_cap_clip_loss, 6),
        "shock_loss": round(state.food_ledger.tick_shock_loss, 6),
    }
    if state.n_alive > 0:
        if stats.mean_genes is not None and stats.std_genes is not None:
            for k, name in enumerate(GENE_NAMES):
                row[f"mean_{name}"] = round(float(stats.mean_genes[k]), 6)
                row[f"std_{name}"] = round(float(stats.std_genes[k]), 6)
        else:
            g = state.genome[state.alive]
            means = np.mean(g, axis=0)
            stds = np.std(g, axis=0)
            for k, name in enumerate(GENE_NAMES):
                row[f"mean_{name}"] = round(float(means[k]), 6)
                row[f"std_{name}"] = round(float(stds[k]), 6)
    else:
        for name in GENE_NAMES:
            row[f"mean_{name}"] = ""
            row[f"std_{name}"] = ""
    if state.extensions or stats.ext_metrics:
        row["deaths_ext"] = int(stats.deaths_ext)
        row["ext_energy_drain"] = round(float(stats.ext_energy_drain), 6)
        for k, v in stats.ext_metrics.items():
            row[k] = round(float(v), 6) if isinstance(v, float) else v
    return row


def write_metrics_csv(
    rows: list[dict[str, Any]],
    path: str | Path,
    fieldnames: Sequence[str] | None = None,
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cols = list(METRICS_COLUMNS) if fieldnames is None else list(fieldnames)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
