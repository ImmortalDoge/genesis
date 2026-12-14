"""Compact offline binary replay format (GNS2/GNR2/GNF2 + ENG-07 GND2/JSONL) for Genesis v0.2."""

from __future__ import annotations

import gzip
import json
import math
import struct
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from genesis import MODEL_ID, REPLAY_FORMAT_VERSION, SCHEMA_VERSION, SEMANTICS_VERSION
from genesis.config import SimConfig
from genesis.core.decision_log import (
    VALID_DECISIONS_FORMATS,
    DecisionTracker,
    empty_decisions_soa,
    load_decision_log,
    write_decisions_bin,
    write_decisions_jsonl,
)
from genesis.core.recessive_load import count_hom_het
from genesis.core.state import WorldState
from genesis.events import EventEngine
from genesis.worldgen.biomes import BIOME_NAMES
from genesis.worldgen.preview import BIOME_RGB

STATIC_MAGIC = b"GNS2"
STATIC_VERSION = 2

ROSTER_MAGIC = b"GNR2"
ROSTER_VERSION = 2

FRAMES_MAGIC = b"GNF2"
FRAMES_VERSION = 2

FRAME_FLAG_HAS_K_EFF = 1 << 0
FRAME_FLAG_HAS_CLIMATE_MAPS = 1 << 1
FRAME_FLAG_HAS_TRAIL = 1 << 2

GZIP_COMPRESSLEVEL = 3
LARGE_REPLAY_WARN_BYTES = 512 * 1024 * 1024
LARGE_REPLAY_HARD_BYTES = 3_800_000_000  # Safely below 4 GB uint32 frame_offsets ceiling


class IncompatibleReplayError(ValueError):
    """Raised when loading a replay with an unsupported replay_format_version or corrupt header."""


class LargeReplayError(ValueError):
    """Raised when estimated uncompressed frames size exceeds the 4 GB uint32 offset guard."""


def _pad4_len(nbytes: int) -> int:
    return (4 - (nbytes & 3)) & 3


def _pad4_bytes(nbytes: int) -> bytes:
    p = _pad4_len(nbytes)
    return b"\x00" * p if p else b""


def compute_season_multiplier(tick: int, cfg: SimConfig) -> float:
    s = cfg.season
    val = 1.0 + s.amplitude * math.sin(2.0 * math.pi * tick / s.period)
    return float(s.s_min if val < s.s_min else val)


def compute_food_scale(state: WorldState, cfg: SimConfig) -> float:
    """Compute dynamic uint16 quantization ceiling for food & k_eff without overflow."""
    k_max = float(np.max(state.k_base)) if state.k_base.size > 0 else 0.0
    f_max = float(np.max(state.food)) if state.food.size > 0 else 0.0
    clim_boost = max(1.0, float(cfg.climate.m_max) ** float(cfg.climate.alpha_k))
    return max(k_max * clim_boost, f_max, 1.0) * 1.05


def estimate_replay_uncompressed_bytes(
    width: int,
    height: int,
    est_n_alive: int,
    ticks_to_run: int,
    stride: int,
    has_trail: bool = True,
) -> int:
    """Estimate uncompressed frames.bin byte size for large-replay pre-flight guard (GNF2)."""
    if stride < 1:
        raise ValueError(f"replay_stride must be >= 1, got {stride}.")
    n_frames = max(1, (max(0, ticks_to_run) // stride) + 2)
    n_grid_u16 = 2 if has_trail else 1  # uint16 food_q (+ optional uint16 trail_q)
    grid_bytes = width * height * 2 * n_grid_u16
    grid_bytes += _pad4_len(grid_bytes)
    agent_bytes = max(0, est_n_alive) * 28
    agent_bytes += _pad4_len(agent_bytes)
    frame_bytes = 16 + grid_bytes + agent_bytes
    return 28 + 8 * n_frames + n_frames * frame_bytes


def check_large_replay_guard(
    *,
    width: int,
    height: int,
    est_n_alive: int,
    ticks_to_run: int,
    stride: int,
    allow_large_replay: bool = False,
    has_trail: bool = True,
) -> int:
    """Emit warning above 512 MB and raise LargeReplayError near 4 GB unless allow_large_replay=True."""
    est = estimate_replay_uncompressed_bytes(
        width, height, est_n_alive, ticks_to_run, stride, has_trail=has_trail
    )
    if est >= LARGE_REPLAY_HARD_BYTES and not allow_large_replay:
        rec_stride = max(stride + 1, int(math.ceil(stride * (est / (256 * 1024 * 1024)))))
        raise LargeReplayError(
            f"Estimated uncompressed replay size is {est / (1024**3):.2f} GB "
            f"(near the 4 GB uint32 frame offset limit). "
            f"Use `--replay-stride {rec_stride}` or pass `--allow-large-replay` to override."
        )
    if est >= LARGE_REPLAY_WARN_BYTES:
        rec_stride = max(stride + 1, int(math.ceil(stride * (est / (256 * 1024 * 1024)))))
        warnings.warn(
            f"Estimated uncompressed replay size is {est / (1024**2):.0f} MB "
            f"(stride={stride}, ticks={ticks_to_run}). Consider `--replay-stride {rec_stride}`.",
            UserWarning,
            stacklevel=2,
        )
    return est


def encode_static_bytes(state: WorldState) -> bytes:
    """Encode static map layers into Little-Endian GNS2 binary format."""
    h, w = int(state.height), int(state.width)
    parts: list[bytes] = [
        struct.pack("<4sHHII", STATIC_MAGIC, STATIC_VERSION, 0, w, h),
        np.ascontiguousarray(state.elevation, dtype="<f4").tobytes(),
        np.ascontiguousarray(state.temperature_base, dtype="<f4").tobytes(),
        np.ascontiguousarray(state.moisture, dtype="<f4").tobytes(),
        np.ascontiguousarray(state.k_base, dtype="<f4").tobytes(),
        np.ascontiguousarray(state.r_base, dtype="<f4").tobytes(),
        np.ascontiguousarray(np.clip(state.component_id, -32768, 32767), dtype="<i2").tobytes(),
        np.ascontiguousarray(np.clip(state.max_density, 0, 65535), dtype="<u2").tobytes(),
        np.ascontiguousarray(state.biome_id, dtype="u1").tobytes(),
        np.ascontiguousarray(state.river_mask.astype(np.uint8), dtype="u1").tobytes(),
    ]
    total = sum(len(p) for p in parts)
    pad = _pad4_bytes(total)
    if pad:
        parts.append(pad)
    return b"".join(parts)


def decode_static_bytes(raw: bytes | memoryview) -> dict[str, Any]:
    """Decode Little-Endian GNS2 binary bytes into 2D numpy arrays."""
    mv = memoryview(raw)
    if len(mv) < 16:
        raise IncompatibleReplayError("Invalid GNS2 payload: shorter than 16 bytes.")
    magic, ver, _flags, w, h = struct.unpack_from("<4sHHII", mv, 0)
    if magic != STATIC_MAGIC:
        raise IncompatibleReplayError(f"Invalid static magic {magic!r}, expected {STATIC_MAGIC!r}.")
    if ver != STATIC_VERSION:
        raise IncompatibleReplayError(f"Unsupported GNS2 version {ver}, expected {STATIC_VERSION}.")

    c = w * h
    off = 16
    out: dict[str, Any] = {"width": int(w), "height": int(h)}
    specs = (
        ("elevation", np.dtype("<f4")),
        ("temperature_base", np.dtype("<f4")),
        ("moisture", np.dtype("<f4")),
        ("k_base", np.dtype("<f4")),
        ("r_base", np.dtype("<f4")),
        ("component_id", np.dtype("<i2")),
        ("max_density", np.dtype("<u2")),
        ("biome_id", np.dtype("u1")),
        ("river_mask", np.dtype("u1")),
    )
    for name, dt in specs:
        if off % dt.itemsize != 0:
            raise IncompatibleReplayError(f"Unaligned GNS2 offset {off} for {name!r}.")
        nbytes = c * dt.itemsize
        if off + nbytes > len(mv):
            raise IncompatibleReplayError(f"Truncated GNS2 payload at {name!r}.")
        arr = np.frombuffer(mv[off : off + nbytes], dtype=dt).reshape((h, w)).copy()
        out[name] = arr
        off += nbytes
    return out


def _read_maybe_gzip(path: Path) -> bytes:
    with open(path, "rb") as f:
        head = f.read(2)
    if head == b"\x1f\x8b":
        with gzip.open(path, "rb") as f:
            return f.read()
    return path.read_bytes()


def encode_roster_bytes(
    roster_rows: dict[int, tuple[int, ...]]
) -> tuple[np.ndarray, bytes]:
    """Encode sorted roster dict into Little-Endian GNR2 binary format (7 genes, 2 parents, F, sex, n_hom, n_het).

    Returns (sorted_agent_ids_u32, raw_bytes).
    """
    sorted_aids = np.array(sorted(roster_rows.keys()), dtype="<u4")
    m = int(sorted_aids.shape[0])
    if m == 0:
        hdr = struct.pack("<4sHHII", ROSTER_MAGIC, ROSTER_VERSION, 0, 0, 0)
        return sorted_aids, hdr

    lineage_id = np.empty(m, dtype="<u4")
    parent_a_id = np.empty(m, dtype="<i4")
    parent_b_id = np.empty(m, dtype="<i4")
    birth_tick = np.empty(m, dtype="<u4")
    generation = np.empty(m, dtype="<u4")
    birth_x = np.empty(m, dtype="<i2")
    birth_y = np.empty(m, dtype="<i2")
    g_cols = [np.empty(m, dtype="<u2") for _ in range(7)]
    inbreeding_f_q = np.empty(m, dtype="<u2")
    birth_biome = np.empty(m, dtype="u1")
    sex = np.empty(m, dtype="u1")
    n_hom = np.empty(m, dtype="u1")
    n_het = np.empty(m, dtype="u1")

    for i, aid in enumerate(sorted_aids):
        row = roster_rows[int(aid)]
        (
            lid, pa, pb, bt, gen, bx, by,
            q0, q1, q2, q3, q4, q5, q6, fq,
            bb, sx, nh, nht,
        ) = row
        lineage_id[i] = lid
        parent_a_id[i] = pa
        parent_b_id[i] = pb
        birth_tick[i] = bt
        generation[i] = gen
        birth_x[i] = bx
        birth_y[i] = by
        g_cols[0][i] = q0
        g_cols[1][i] = q1
        g_cols[2][i] = q2
        g_cols[3][i] = q3
        g_cols[4][i] = q4
        g_cols[5][i] = q5
        g_cols[6][i] = q6
        inbreeding_f_q[i] = fq
        birth_biome[i] = bb
        sex[i] = sx
        n_hom[i] = nh
        n_het[i] = nht

    parts: list[bytes] = [
        struct.pack("<4sHHII", ROSTER_MAGIC, ROSTER_VERSION, 0, m, 0),
        sorted_aids.tobytes(),
        lineage_id.tobytes(),
        parent_a_id.tobytes(),
        parent_b_id.tobytes(),
        birth_tick.tobytes(),
        generation.tobytes(),
        birth_x.tobytes(),
        birth_y.tobytes(),
        *[col.tobytes() for col in g_cols],
        inbreeding_f_q.tobytes(),
        birth_biome.tobytes(),
        sex.tobytes(),
        n_hom.tobytes(),
        n_het.tobytes(),
    ]
    total = sum(len(p) for p in parts)
    pad = _pad4_bytes(total)
    if pad:
        parts.append(pad)
    return sorted_aids, b"".join(parts)


def decode_roster_bytes(raw: bytes | memoryview) -> dict[str, np.ndarray]:
    """Decode Little-Endian GNR2 binary bytes into columnar roster arrays."""
    mv = memoryview(raw)
    if len(mv) < 16:
        raise IncompatibleReplayError("Invalid GNR2 payload: shorter than 16 bytes.")
    magic, ver, _flags, m, _res = struct.unpack_from("<4sHHII", mv, 0)
    if magic != ROSTER_MAGIC:
        raise IncompatibleReplayError(f"Invalid roster magic {magic!r}, expected {ROSTER_MAGIC!r}.")
    if ver != ROSTER_VERSION:
        raise IncompatibleReplayError(f"Unsupported GNR2 version {ver}, expected {ROSTER_VERSION}.")

    specs = (
        ("agent_id", np.dtype("<u4")),
        ("lineage_id", np.dtype("<u4")),
        ("parent_a_id", np.dtype("<i4")),
        ("parent_b_id", np.dtype("<i4")),
        ("birth_tick", np.dtype("<u4")),
        ("generation", np.dtype("<u4")),
        ("birth_x", np.dtype("<i2")),
        ("birth_y", np.dtype("<i2")),
        ("genome_q_0", np.dtype("<u2")),
        ("genome_q_1", np.dtype("<u2")),
        ("genome_q_2", np.dtype("<u2")),
        ("genome_q_3", np.dtype("<u2")),
        ("genome_q_4", np.dtype("<u2")),
        ("genome_q_5", np.dtype("<u2")),
        ("genome_q_6", np.dtype("<u2")),
        ("inbreeding_f_q", np.dtype("<u2")),
        ("birth_biome", np.dtype("u1")),
        ("sex", np.dtype("u1")),
        ("n_hom", np.dtype("u1")),
        ("n_het", np.dtype("u1")),
    )
    if m == 0:
        return {name: np.empty(0, dtype=dt) for name, dt in specs}

    off = 16
    out: dict[str, np.ndarray] = {}
    for name, dt in specs:
        if off % dt.itemsize != 0:
            raise IncompatibleReplayError(f"Unaligned GNR2 offset {off} for {name!r}.")
        nbytes = m * dt.itemsize
        if off + nbytes > len(mv):
            raise IncompatibleReplayError(f"Truncated GNR2 payload at {name!r}.")
        out[name] = np.frombuffer(mv[off : off + nbytes], dtype=dt).copy()
        off += nbytes
    return out


def decode_frames_bytes(raw: bytes | memoryview) -> dict[str, Any]:
    """Decode Little-Endian GNF2 binary bytes into header, index tables, and list of frame dicts."""
    mv = memoryview(raw)
    if len(mv) < 28:
        raise IncompatibleReplayError("Invalid GNF2 payload: shorter than 28 bytes.")
    magic, ver, flags, n_frames, w, h, food_scale, trail_scale = struct.unpack_from(
        "<4sHHIIIff", mv, 0
    )
    if magic != FRAMES_MAGIC:
        raise IncompatibleReplayError(f"Invalid frames magic {magic!r}, expected {FRAMES_MAGIC!r}.")
    if ver != FRAMES_VERSION:
        raise IncompatibleReplayError(f"Unsupported GNF2 version {ver}, expected {FRAMES_VERSION}.")

    off = 28
    ticks_bytes = n_frames * 4
    offsets_bytes = n_frames * 4
    if off + ticks_bytes + offsets_bytes > len(mv):
        raise IncompatibleReplayError("Truncated GNF2 index table.")
    frame_ticks = np.frombuffer(mv[off : off + ticks_bytes], dtype="<i4").copy()
    off += ticks_bytes
    frame_offsets = np.frombuffer(mv[off : off + offsets_bytes], dtype="<u4").copy()
    off += offsets_bytes

    c = w * h
    frames: list[dict[str, Any]] = []
    for k in range(n_frames):
        foff = int(frame_offsets[k])
        if foff % 4 != 0:
            raise IncompatibleReplayError(f"Unaligned GNF2 frame {k} offset {foff}.")
        if foff + 16 > len(mv):
            raise IncompatibleReplayError(f"Truncated GNF2 frame {k} header.")
        tick, n_alive, fflags, ev_mask, season_s_t = struct.unpack_from("<iIHHf", mv, foff)
        pos = foff + 16

        # Dynamic grid layers
        grid_nbytes = c * 2
        if pos % 2 != 0:
            raise IncompatibleReplayError(f"Unaligned food_q at frame {k}.")
        food_q = np.frombuffer(mv[pos : pos + grid_nbytes], dtype="<u2").reshape((h, w)).copy()
        pos += grid_nbytes

        k_eff_q = None
        if fflags & FRAME_FLAG_HAS_K_EFF:
            k_eff_q = np.frombuffer(mv[pos : pos + grid_nbytes], dtype="<u2").reshape((h, w)).copy()
            pos += grid_nbytes

        delta_t_q = None
        m_r_clim_q = None
        if fflags & FRAME_FLAG_HAS_CLIMATE_MAPS:
            delta_t_q = np.frombuffer(mv[pos : pos + grid_nbytes], dtype="<i2").reshape((h, w)).copy()
            pos += grid_nbytes
            m_r_clim_q = np.frombuffer(mv[pos : pos + grid_nbytes], dtype="<u2").reshape((h, w)).copy()
            pos += grid_nbytes

        trail_q = None
        if fflags & FRAME_FLAG_HAS_TRAIL:
            trail_q = np.frombuffer(mv[pos : pos + grid_nbytes], dtype="<u2").reshape((h, w)).copy()
            pos += grid_nbytes

        pos += _pad4_len(pos - foff)

        # Dynamic agent SoA (4 B -> 2 B -> 1 B + pad4)
        agent_specs = (
            ("roster_idx", np.dtype("<u4")),
            ("energy", np.dtype("<f4")),
            ("mem_food", np.dtype("<f4")),
            ("mem_tick", np.dtype("<i4")),
            ("x", np.dtype("<i2")),
            ("y", np.dtype("<i2")),
            ("age", np.dtype("<u2")),
            ("mem_x", np.dtype("<i2")),
            ("mem_y", np.dtype("<i2")),
            ("last_action", np.dtype("u1")),
            ("heading", np.dtype("i1")),
        )
        agents: dict[str, np.ndarray] = {}
        if n_alive == 0:
            for name, dt in agent_specs:
                agents[name] = np.empty(0, dtype=dt)
        else:
            for name, dt in agent_specs:
                if pos % dt.itemsize != 0:
                    raise IncompatibleReplayError(
                        f"Unaligned GNF2 agent column {name!r} at frame {k}, offset {pos}."
                    )
                nbytes = n_alive * dt.itemsize
                if pos + nbytes > len(mv):
                    raise IncompatibleReplayError(
                        f"Truncated GNF2 agent column {name!r} at frame {k}."
                    )
                agents[name] = np.frombuffer(mv[pos : pos + nbytes], dtype=dt).copy()
                pos += nbytes

        frames.append(
            {
                "tick": int(tick),
                "n_alive": int(n_alive),
                "frame_flags": int(fflags),
                "active_event_mask": int(ev_mask),
                "season_s_t": float(season_s_t),
                "food_q": food_q,
                "k_eff_q": k_eff_q,
                "delta_t_q": delta_t_q,
                "m_r_clim_q": m_r_clim_q,
                "trail_q": trail_q,
                "agents": agents,
            }
        )

    return {
        "version": int(ver),
        "flags": int(flags),
        "n_frames": int(n_frames),
        "width": int(w),
        "height": int(h),
        "food_scale": float(food_scale),
        "trail_scale": float(trail_scale),
        "frame_ticks": frame_ticks,
        "frame_offsets": frame_offsets,
        "frames": frames,
    }


def _frame_body_size(c: int, n_alive: int, fflags: int) -> int:
    """Compute exact 4-byte-aligned byte length of one encoded GNF2 frame."""
    n_grid_u16 = 1
    if fflags & FRAME_FLAG_HAS_K_EFF:
        n_grid_u16 += 1
    if fflags & FRAME_FLAG_HAS_CLIMATE_MAPS:
        n_grid_u16 += 2
    if fflags & FRAME_FLAG_HAS_TRAIL:
        n_grid_u16 += 1
    grid_bytes = n_grid_u16 * c * 2
    grid_bytes += _pad4_len(grid_bytes)
    agent_bytes = n_alive * 28
    agent_bytes += _pad4_len(agent_bytes)
    return 16 + grid_bytes + agent_bytes


class ReplayRecorder:
    """Streams compact replay frames to a temporary spool and writes GNS2/GNR2/GNF2 + ENG-07 GND2 on close()."""

    def __init__(
        self,
        run_dir: str | Path,
        state: WorldState,
        config: SimConfig,
        *,
        experiment_id: str,
        branch_name: str = "main",
        parent_snapshot_id: str | None = None,
        replay_stride: int = 1,
        decisions_format: str = "bin",
        decision_tracker: DecisionTracker | None = None,
        allow_large_replay: bool = False,
        ticks_to_run: int | None = None,
    ) -> None:
        if replay_stride < 1:
            raise ValueError(f"replay_stride must be >= 1, got {replay_stride}.")
        if decisions_format not in VALID_DECISIONS_FORMATS:
            raise ValueError(
                f"Unsupported decisions_format {decisions_format!r}; expected one of {VALID_DECISIONS_FORMATS}."
            )

        self.run_dir = Path(run_dir)
        self.replay_dir = self.run_dir / "replay"
        self.replay_dir.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.experiment_id = experiment_id
        self.branch_name = branch_name
        self.parent_snapshot_id = parent_snapshot_id
        self.replay_stride = int(replay_stride)
        self.decisions_format = decisions_format
        self.decision_tracker = decision_tracker
        self.allow_large_replay = bool(allow_large_replay)

        self.width = int(state.width)
        self.height = int(state.height)
        self.start_tick = int(state.tick)
        self.final_tick = int(state.tick)
        self.food_scale = compute_food_scale(state, config)
        self.trail_scale = float(max(config.pheromones.trail_max, 1.0))

        est_ticks = ticks_to_run if ticks_to_run is not None else max(0, config.horizon - state.tick)
        check_large_replay_guard(
            width=self.width,
            height=self.height,
            est_n_alive=max(int(state.n_alive), int(config.population.initial_count)),
            ticks_to_run=est_ticks,
            stride=self.replay_stride,
            allow_large_replay=self.allow_large_replay,
            has_trail=bool(config.pheromones.enabled),
        )

        # Write static.bin.gz immediately (once per run)
        static_raw = encode_static_bytes(state)
        with gzip.open(self.replay_dir / "static.bin.gz", "wb", compresslevel=GZIP_COMPRESSLEVEL) as f:
            f.write(static_raw)

        # Roster map: agent_id -> (lid, pa, pb, bt, gen, bx, by, q0..q6, fq, bb, sex, n_hom, n_het)
        self._roster_rows: dict[int, tuple[int, ...]] = {}
        self._frame_ticks: list[int] = []
        self._frame_metas: list[tuple[int, int, int, int, float]] = []  # (tick, n_alive, fflags, ev_mask, s_t)
        self._last_recorded_tick: int = -1
        self._closed = False

        # Spool temporary file for raw frame bodies (agent_id stored before final roster_idx remap)
        self._spool_path = self.replay_dir / ".frames.spool.tmp"
        self._spool_fh = open(self._spool_path, "wb")

        # Always capture initial start_tick frame + initial tracked roster entries
        if self.decision_tracker is not None:
            self.decision_tracker.initialize_from_state(state)
            self.register_tracked_agents(state, self.decision_tracker, is_initial=True)
        self.record_frame(state, event_engine=None, is_start_frame=True)

    def _register_slot(self, state: WorldState, slot: int) -> int:
        aid = int(state.agent_id[slot])
        if aid not in self._roster_rows:
            g = state.genome[slot]
            qs = [int(round(min(1.0, max(0.0, float(g[k]))) * 65535.0)) for k in range(7)]
            fq = int(round(min(1.0, max(0.0, float(state.inbreeding_f[slot]))) * 65535.0))
            nh, nht = count_hom_het(state.chrom_a[slot], state.chrom_b[slot])
            self._roster_rows[aid] = (
                int(state.lineage_id[slot]),
                int(state.parent_a_id[slot]),
                int(state.parent_b_id[slot]),
                int(state.birth_tick[slot]),
                int(state.generation[slot]),
                int(state.birth_x[slot]),
                int(state.birth_y[slot]),
                qs[0],
                qs[1],
                qs[2],
                qs[3],
                qs[4],
                qs[5],
                qs[6],
                fq,
                int(state.birth_biome[slot]),
                int(state.sex[slot]),
                int(nh),
                int(nht),
            )
        return aid

    def register_tracked_agents(
        self,
        state: WorldState,
        tracker: DecisionTracker,
        *,
        is_initial: bool = False,
    ) -> None:
        """Ensure every ENG-07 tracked agent has a roster entry even if born & died between strided frames."""
        n = int(state.n_alive)
        if n == 0:
            return
        alive_slots = state.alive_by_id[:n]
        if tracker.track_all:
            if is_initial:
                for s in alive_slots:
                    self._register_slot(state, int(s))
            else:
                cur_tick = int(state.tick)
                idx = n - 1
                while idx >= 0:
                    slot = int(alive_slots[idx])
                    if int(state.birth_tick[slot]) != cur_tick:
                        break
                    self._register_slot(state, slot)
                    idx -= 1
            return

        if not tracker._active_set:
            return
        if is_initial:
            for s in alive_slots:
                si = int(s)
                if int(state.agent_id[si]) in tracker._active_set:
                    self._register_slot(state, si)
        else:
            cur_tick = int(state.tick)
            idx = n - 1
            while idx >= 0:
                slot = int(alive_slots[idx])
                if int(state.birth_tick[slot]) != cur_tick:
                    break
                if int(state.agent_id[slot]) in tracker._active_set:
                    self._register_slot(state, slot)
                idx -= 1

    def should_record_tick(
        self,
        tick: int,
        event_engine: EventEngine | None = None,
        *,
        force: bool = False,
    ) -> bool:
        if tick == self._last_recorded_tick:
            return False
        if force:
            return True
        if (tick - self.start_tick) % self.replay_stride == 0:
            return True
        if event_engine is not None:
            started, ended = event_engine.last_event_transitions
            if started or ended:
                return True
        return False

    def on_tick_complete(
        self,
        state: WorldState,
        event_engine: EventEngine | None = None,
        *,
        force: bool = False,
    ) -> None:
        """Hook called after each simulation step(state) to register tracked newborns and spool frames."""
        self.final_tick = int(state.tick)
        if self.decision_tracker is not None:
            self.register_tracked_agents(state, self.decision_tracker, is_initial=False)
        if self.should_record_tick(int(state.tick), event_engine=event_engine, force=force):
            self.record_frame(state, event_engine=event_engine, is_start_frame=False)

    def record_frame(
        self,
        state: WorldState,
        event_engine: EventEngine | None = None,
        *,
        is_start_frame: bool = False,
    ) -> None:
        """Spool one frame (dynamic grids + strictly sorted alive agents) to temporary file."""
        tick = int(state.tick)
        if tick == self._last_recorded_tick:
            return
        self._last_recorded_tick = tick
        self.final_tick = tick

        fflags = 0
        ev_mask = 0
        delta_t_buf: np.ndarray | None = None
        m_r_clim_buf: np.ndarray | None = None

        if is_start_frame:
            if not np.array_equal(state.k_eff, state.k_base):
                fflags |= FRAME_FLAG_HAS_K_EFF
        elif event_engine is not None:
            has_clim, has_k_mod, dt_buf, mr_buf, active_mask = event_engine.last_climate_maps
            ev_mask = int(active_mask) & 0xFFFF
            if has_k_mod:
                fflags |= FRAME_FLAG_HAS_K_EFF
            if has_clim:
                fflags |= FRAME_FLAG_HAS_CLIMATE_MAPS
                delta_t_buf = dt_buf
                m_r_clim_buf = mr_buf

        if self.config.pheromones.enabled:
            fflags |= FRAME_FLAG_HAS_TRAIL

        season_s_t = compute_season_multiplier(tick, self.config)
        n_alive = int(state.n_alive)

        # Quantize grid layers with mandatory clamping
        inv_scale = 65535.0 / self.food_scale
        food_q = np.rint(np.clip(state.food * inv_scale, 0.0, 65535.0)).astype("<u2")
        grid_parts = [food_q.tobytes()]

        if fflags & FRAME_FLAG_HAS_K_EFF:
            k_eff_q = np.rint(np.clip(state.k_eff * inv_scale, 0.0, 65535.0)).astype("<u2")
            grid_parts.append(k_eff_q.tobytes())

        if (fflags & FRAME_FLAG_HAS_CLIMATE_MAPS) and delta_t_buf is not None and m_r_clim_buf is not None:
            dt_q = np.rint(np.clip(delta_t_buf * 100.0, -32768.0, 32767.0)).astype("<i2")
            mr_q = np.rint(np.clip(m_r_clim_buf * 10000.0, 0.0, 65535.0)).astype("<u2")
            grid_parts.append(dt_q.tobytes())
            grid_parts.append(mr_q.tobytes())

        if fflags & FRAME_FLAG_HAS_TRAIL:
            inv_t_scale = 65535.0 / self.trail_scale
            trail_q = np.rint(np.clip(state.trail * inv_t_scale, 0.0, 65535.0)).astype("<u2")
            grid_parts.append(trail_q.tobytes())

        grid_blob = b"".join(grid_parts)
        grid_pad = _pad4_bytes(len(grid_blob))

        # Dynamic agent SoA in strictly ascending agent_id order (via alive_by_id[:n_alive])
        if n_alive > 0:
            slots = state.alive_by_id[:n_alive]
            aids = np.empty(n_alive, dtype="<u4")
            for i in range(n_alive):
                aids[i] = self._register_slot(state, int(slots[i]))
            energy = np.ascontiguousarray(state.energy[slots], dtype="<f4")
            mem_food = np.ascontiguousarray(state.mem_food[slots], dtype="<f4")
            mem_tick = np.ascontiguousarray(state.mem_tick[slots], dtype="<i4")
            ax = np.ascontiguousarray(state.x[slots], dtype="<i2")
            ay = np.ascontiguousarray(state.y[slots], dtype="<i2")
            age = np.minimum(state.age[slots], 65535).astype("<u2")
            mem_x = np.ascontiguousarray(state.mem_x[slots], dtype="<i2")
            mem_y = np.ascontiguousarray(state.mem_y[slots], dtype="<i2")
            last_act = np.ascontiguousarray(state.last_action[slots], dtype="u1")
            heading = np.ascontiguousarray(state.heading[slots], dtype="i1")

            agent_tail = b"".join(
                [
                    energy.tobytes(),
                    mem_food.tobytes(),
                    mem_tick.tobytes(),
                    ax.tobytes(),
                    ay.tobytes(),
                    age.tobytes(),
                    mem_x.tobytes(),
                    mem_y.tobytes(),
                    last_act.tobytes(),
                    heading.tobytes(),
                ]
            )
            agent_pad = _pad4_bytes(n_alive * 28)
            aids_bytes = aids.tobytes()
        else:
            aids_bytes = b""
            agent_tail = b""
            agent_pad = b""

        # Spool raw frame: grid_blob + grid_pad + aids_bytes + agent_tail + agent_pad
        self._spool_fh.write(grid_blob)
        if grid_pad:
            self._spool_fh.write(grid_pad)
        if aids_bytes:
            self._spool_fh.write(aids_bytes)
            self._spool_fh.write(agent_tail)
            if agent_pad:
                self._spool_fh.write(agent_pad)

        self._frame_ticks.append(tick)
        self._frame_metas.append((tick, n_alive, fflags, ev_mask, season_s_t))

    def close(self, state: WorldState | None = None, event_engine: EventEngine | None = None) -> dict[str, Any]:
        """Finalize spool, remap agent_id -> sorted roster_idx, write GNR2/GNF2/ENG-07 & replay_meta.json."""
        if self._closed:
            meta_path = self.replay_dir / "replay_meta.json"
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)

        # Ensure final_tick is always recorded
        if state is not None and int(state.tick) != self._last_recorded_tick:
            self.record_frame(state, event_engine=event_engine, is_start_frame=False)

        self._closed = True
        self._spool_fh.close()

        try:
            # 1. Write sorted roster.bin.gz (GNR2)
            sorted_aids, roster_raw = encode_roster_bytes(self._roster_rows)
            with gzip.open(self.replay_dir / "roster.bin.gz", "wb", compresslevel=GZIP_COMPRESSLEVEL) as f:
                f.write(roster_raw)

            # 2. Compute exact GNF2 header + index table offsets
            n_frames = len(self._frame_metas)
            c = self.width * self.height
            cur_offset = 28 + 8 * n_frames
            frame_offsets = np.empty(n_frames, dtype="<u4")
            for k, (_t, n_alive, fflags, _ev_mask, _st) in enumerate(self._frame_metas):
                if cur_offset > 0xFFFFFFFF:
                    raise LargeReplayError(
                        "Uncompressed GNF2 frames exceeded 4 GB uint32 offset ceiling during close()."
                    )
                frame_offsets[k] = cur_offset
                cur_offset += _frame_body_size(c, n_alive, fflags)

            frame_ticks_arr = np.array(self._frame_ticks, dtype="<i4")

            # 3. Stream-remap spool -> frames.bin.gz (GNF2)
            with (
                open(self._spool_path, "rb") as spool_in,
                gzip.open(
                    self.replay_dir / "frames.bin.gz", "wb", compresslevel=GZIP_COMPRESSLEVEL
                ) as f_out,
            ):
                f_out.write(
                    struct.pack(
                        "<4sHHIIIff",
                        FRAMES_MAGIC,
                        FRAMES_VERSION,
                        0,
                        n_frames,
                        self.width,
                        self.height,
                        float(self.food_scale),
                        float(self.trail_scale),
                    )
                )
                f_out.write(frame_ticks_arr.tobytes())
                f_out.write(frame_offsets.tobytes())

                for tick, n_alive, fflags, ev_mask, season_s_t in self._frame_metas:
                    f_out.write(struct.pack("<iIHHf", tick, n_alive, fflags, ev_mask, float(season_s_t)))

                    n_grid_u16 = (
                        1
                        + (1 if (fflags & FRAME_FLAG_HAS_K_EFF) else 0)
                        + (2 if (fflags & FRAME_FLAG_HAS_CLIMATE_MAPS) else 0)
                        + (1 if (fflags & FRAME_FLAG_HAS_TRAIL) else 0)
                    )
                    grid_total = n_grid_u16 * c * 2
                    grid_total += _pad4_len(grid_total)
                    f_out.write(spool_in.read(grid_total))

                    if n_alive > 0:
                        raw_aids = spool_in.read(n_alive * 4)
                        frame_aids = np.frombuffer(raw_aids, dtype="<u4")
                        # Vectorized O(n log M) remap preserving strict ascending roster_idx
                        r_indices = np.searchsorted(sorted_aids, frame_aids).astype("<u4")
                        f_out.write(r_indices.tobytes())

                        tail_len = n_alive * 24 + _pad4_len(n_alive * 28)
                        f_out.write(spool_in.read(tail_len))
        finally:
            if self._spool_path.exists():
                self._spool_path.unlink()

        # 4. Write ENG-07 decisions log (always valid even when D == 0!)
        soa = self.decision_tracker.collect_soa() if self.decision_tracker is not None else empty_decisions_soa()
        n_decisions = int(soa["tick"].shape[0])
        if self.decisions_format == "jsonl":
            dec_filename = "decisions.jsonl"
            write_decisions_jsonl(soa, self.replay_dir / dec_filename)
        else:
            dec_filename = "decisions.bin.gz"
            write_decisions_bin(soa, self.replay_dir / dec_filename, compresslevel=GZIP_COMPRESSLEVEL)

        # 5. Build and write replay_meta.json
        cfg = self.config
        track_mode_str = self.decision_tracker.mode_label if self.decision_tracker is not None else "none"
        tracked_ids_meta = (
            self.decision_tracker.metadata_tracked_ids() if self.decision_tracker is not None else []
        )

        meta: dict[str, Any] = {
            "replay_format_version": REPLAY_FORMAT_VERSION,
            "schema_version": SCHEMA_VERSION,
            "semantics_version": SEMANTICS_VERSION,
            "model_id": MODEL_ID,
            "experiment_id": self.experiment_id,
            "branch_name": self.branch_name,
            "parent_snapshot_id": self.parent_snapshot_id,
            "seeds": {
                "map_seed": int(cfg.map.map_seed),
                "sim_seed": int(cfg.sim_seed),
            },
            "start_tick": int(self.start_tick),
            "final_tick": int(self.final_tick),
            "replay_stride": int(self.replay_stride),
            "n_frames": int(len(self._frame_metas)),
            "trail_scale": float(self.trail_scale),
            "pheromones_enabled": bool(cfg.pheromones.enabled),
            "repro_mode": cfg.reproduction.mode,
            "aging_mode": cfg.aging.mode,
            "kin_altruism_enabled": bool(cfg.kin_altruism.enabled),
            "n_roster_agents": int(len(self._roster_rows)),
            "n_decision_records": n_decisions,
            "decisions_format": self.decisions_format,
            "track_mode": track_mode_str,
            "tracked_agent_ids": tracked_ids_meta,
            "food_scale": float(self.food_scale),
            "map": {
                "width": int(self.width),
                "height": int(self.height),
                "mode": cfg.map.mode,
                "preset": cfg.map.preset,
                "world_archetype": cfg.map.procedural.world_archetype,
                "wind_dir": cfg.map.procedural.wind_dir,
                "e_sea": float(cfg.map.procedural.e_sea),
                "e_highlands": float(cfg.map.procedural.e_highlands),
                "e_barrier": float(cfg.map.procedural.e_barrier),
                "biome_names": list(BIOME_NAMES),
                "biome_rgb": BIOME_RGB.tolist(),
            },
            "season": {
                "amplitude": float(cfg.season.amplitude),
                "period": int(cfg.season.period),
                "s_min": float(cfg.season.s_min),
            },
            "genetics": {
                "r_min": float(cfg.genetics.r_min),
                "r_span": float(cfg.genetics.r_span),
                "e_max_min": float(cfg.genetics.e_max_min),
                "e_max_span": float(cfg.genetics.e_max_span),
                "move_base_max": float(cfg.genetics.move_base_max),
                "move_base_span": float(cfg.genetics.move_base_span),
                "harvest_max": float(cfg.genetics.harvest_max),
                "harvest_span": float(cfg.genetics.harvest_span),
                "m0": float(cfg.genetics.m0),
                "c_v": float(cfg.genetics.c_v),
                "c_s_load": float(cfg.genetics.c_s_load),
                "c_s_cap": float(cfg.genetics.c_s_cap),
                "c_soc": float(cfg.genetics.c_soc),
                "rest_discount": float(cfg.genetics.rest_discount),
            },
            "lifecycle": {
                "maturity_age": int(cfg.lifecycle.maturity_age),
                "senescence_age": int(cfg.lifecycle.senescence_age),
                "hard_max_age": int(cfg.lifecycle.hard_max_age),
                "e_repro_min": float(cfg.reproduction.e_repro_min),
                "e_repro_span": float(cfg.reproduction.e_repro_span),
                "e_overhead": float(cfg.reproduction.e_overhead),
            },
            "decision": {
                "h_plan": int(cfg.decision.h_plan),
                "margin": float(cfg.decision.margin),
                "f_mem_min": float(cfg.decision.f_mem_min),
                "lambda_mem": float(cfg.decision.lambda_mem),
            },
            "climate": {
                "mode": cfg.climate.mode,
                "t_opt": float(cfg.climate.t_opt),
                "sigma_cold": float(cfg.climate.sigma_cold),
                "sigma_warm": float(cfg.climate.sigma_warm),
            },
            "interventions": [
                {
                    "id": ev.id,
                    "type": ev.type,
                    "start_tick": int(ev.start_tick),
                    "duration": int(ev.duration),
                    "region": ev.region,
                    "params": ev.params,
                }
                for ev in cfg.events
            ],
            "files": {
                "static": "static.bin.gz",
                "roster": "roster.bin.gz",
                "frames": "frames.bin.gz",
                "decisions": dec_filename,
            },
        }
        with open(self.replay_dir / "replay_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        return meta


class ReplayReader:
    """Python reader & validator for compact Genesis v0.2 replay directories."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.replay_dir = self.run_dir / "replay"
        meta_path = self.replay_dir / "replay_meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"Replay not found in {self.run_dir}. Re-run with: genesis run ... --record-replay"
            )
        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta: dict[str, Any] = json.load(f)

        ver = self.meta.get("replay_format_version")
        if ver != REPLAY_FORMAT_VERSION:
            raise IncompatibleReplayError(
                f"Replay format version {ver!r} != supported {REPLAY_FORMAT_VERSION!r}."
            )

    def read_static(self) -> dict[str, Any]:
        rel = self.meta["files"]["static"]
        return decode_static_bytes(_read_maybe_gzip(self.replay_dir / rel))

    def read_roster(self) -> dict[str, np.ndarray]:
        rel = self.meta["files"]["roster"]
        return decode_roster_bytes(_read_maybe_gzip(self.replay_dir / rel))

    def read_frames(self) -> dict[str, Any]:
        rel = self.meta["files"]["frames"]
        return decode_frames_bytes(_read_maybe_gzip(self.replay_dir / rel))

    def read_decisions(self) -> dict[str, np.ndarray]:
        return load_decision_log(self.run_dir)
