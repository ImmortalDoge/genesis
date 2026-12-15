"""ENG-07: Zero-overhead pre-tick Utility AI decision logging, tracking modes, and bin/jsonl codecs."""

from __future__ import annotations

import gzip
import json
import math
import struct
from pathlib import Path
from typing import Any, NamedTuple, Sequence

import numba as nb
import numpy as np

from genesis.core.state import (
    ACTION_FORAGE,
    ACTION_MOVE,
    ACTION_REPRODUCE,
    ACTION_REST,
    ACTION_SHARE,
    WorldState,
)

TRACK_MODE_OFF = 0
TRACK_MODE_IDS = 1
TRACK_MODE_ALL = 2

ACTION_DEAD = 255

OUTCOME_FORAGE = 0
OUTCOME_MOVE = 1
OUTCOME_REPRODUCE = 2
OUTCOME_REST = 3
OUTCOME_DIED_STARVATION = 4
OUTCOME_DIED_AGE = 5
OUTCOME_REPRO_FALLBACK_REST = 6
OUTCOME_DIED_LOAD = 7
OUTCOME_REPRODUCE_PARTNER = 8
OUTCOME_SHARE = 9
OUTCOME_DIED_EXT = 10

MOVE_REASON_NONE = 0
MOVE_REASON_VISIBLE_TARGET = 1
MOVE_REASON_MEMORY_TARGET = 2
MOVE_REASON_EXPLORE_HEADING = 3
MOVE_REASON_EXPLORE_RANDOM = 4

MOVE_REASON_NAMES: tuple[str, ...] = (
    "none",
    "visible_target",
    "memory_target",
    "explore_heading",
    "explore_random",
)
MOVE_REASON_NAME_TO_CODE: dict[str, int] = {name: i for i, name in enumerate(MOVE_REASON_NAMES)}

CHOSEN_ACTION_NAMES: dict[int, str] = {
    ACTION_FORAGE: "FORAGE",
    ACTION_MOVE: "MOVE",
    ACTION_REPRODUCE: "REPRODUCE",
    ACTION_REST: "REST",
    ACTION_SHARE: "SHARE",
    ACTION_DEAD: "DEAD",
}
CHOSEN_ACTION_NAME_TO_CODE: dict[str, int] = {v: k for k, v in CHOSEN_ACTION_NAMES.items()}

OUTCOME_NAMES: tuple[str, ...] = (
    "FORAGE",
    "MOVE",
    "REPRODUCE",
    "REST",
    "DIED_STARVATION",
    "DIED_AGE",
    "REPRO_FALLBACK_REST",
    "DIED_LOAD",
    "REPRODUCE_PARTNER",
    "SHARE",
    "DIED_EXT",
)
OUTCOME_NAME_TO_CODE: dict[str, int] = {name: i for i, name in enumerate(OUTCOME_NAMES)}

FLAG_FORAGE_OK = 1 << 0
FLAG_MOVE_OK = 1 << 1
FLAG_REPRO_OK = 1 << 2
FLAG_REST_OK = 1 << 3
FLAG_POOL_FULL_BLOCKED = 1 << 4
FLAG_SHARE_OK = 1 << 5

DECISIONS_MAGIC = b"GND2"
DECISIONS_BIN_VERSION = 2
VALID_DECISIONS_FORMATS: tuple[str, ...] = ("bin", "jsonl")


class TickDecisionBuffers(NamedTuple):
    """Pre-allocated SoA buffers filled inside @njit kernels for one tick (ENG-07)."""

    tick: np.ndarray               # int32[cap]
    agent_id: np.ndarray           # int64[cap]
    order_index: np.ndarray        # int32[cap]
    x: np.ndarray                  # int16[cap]
    y: np.ndarray                  # int16[cap]
    energy: np.ndarray             # float64[cap]
    food_c0: np.ndarray            # float64[cap]
    score_c0: np.ndarray           # float64[cap]
    u_forage: np.ndarray           # float64[cap]
    u_move: np.ndarray             # float64[cap]
    u_reproduce: np.ndarray        # float64[cap]
    u_share: np.ndarray            # float64[cap]
    u_rest: np.ndarray             # float64[cap]
    best_target_score: np.ndarray  # float64[cap]
    v_mem: np.ndarray              # float64[cap]
    share_target_id: np.ndarray    # int32[cap]
    age: np.ndarray                # int32[cap]
    target_x: np.ndarray           # int16[cap]
    target_y: np.ndarray           # int16[cap]
    mem_x: np.ndarray              # int16[cap]
    mem_y: np.ndarray              # int16[cap]
    others_c0: np.ndarray          # uint16[cap]
    chosen_action: np.ndarray      # uint8[cap]
    outcome_code: np.ndarray       # uint8[cap]
    move_dir: np.ndarray           # int8[cap]
    move_reason: np.ndarray        # uint8[cap]
    heading: np.ndarray            # int8[cap]
    flags: np.ndarray              # uint8[cap]


def allocate_tick_decision_buffers(capacity: int) -> TickDecisionBuffers:
    cap = max(0, int(capacity))
    return TickDecisionBuffers(
        tick=np.empty(cap, dtype=np.int32),
        agent_id=np.empty(cap, dtype=np.int64),
        order_index=np.empty(cap, dtype=np.int32),
        x=np.empty(cap, dtype=np.int16),
        y=np.empty(cap, dtype=np.int16),
        energy=np.empty(cap, dtype=np.float64),
        food_c0=np.empty(cap, dtype=np.float64),
        score_c0=np.empty(cap, dtype=np.float64),
        u_forage=np.empty(cap, dtype=np.float64),
        u_move=np.empty(cap, dtype=np.float64),
        u_reproduce=np.empty(cap, dtype=np.float64),
        u_share=np.empty(cap, dtype=np.float64),
        u_rest=np.empty(cap, dtype=np.float64),
        best_target_score=np.empty(cap, dtype=np.float64),
        v_mem=np.empty(cap, dtype=np.float64),
        share_target_id=np.empty(cap, dtype=np.int32),
        age=np.empty(cap, dtype=np.int32),
        target_x=np.empty(cap, dtype=np.int16),
        target_y=np.empty(cap, dtype=np.int16),
        mem_x=np.empty(cap, dtype=np.int16),
        mem_y=np.empty(cap, dtype=np.int16),
        others_c0=np.empty(cap, dtype=np.uint16),
        chosen_action=np.empty(cap, dtype=np.uint8),
        outcome_code=np.empty(cap, dtype=np.uint8),
        move_dir=np.empty(cap, dtype=np.int8),
        move_reason=np.empty(cap, dtype=np.uint8),
        heading=np.empty(cap, dtype=np.int8),
        flags=np.empty(cap, dtype=np.uint8),
    )


# Module-level zero-length singletons for literal zero-allocation when tracking is disabled
_EMPTY_TRACKED_IDS = np.empty(0, dtype=np.int64)
_EMPTY_DECISION_BUFFERS = allocate_tick_decision_buffers(0)


@nb.njit(fastmath=False, parallel=False, cache=True)
def is_id_tracked(aid: int, sorted_ids: np.ndarray, min_tid: int, max_tid: int) -> bool:
    """O(log K) binary search with O(1) range rejection in L1 cache."""
    if aid < min_tid or aid > max_tid:
        return False
    lo = 0
    hi = sorted_ids.shape[0] - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = sorted_ids[mid]
        if v == aid:
            return True
        if v < aid:
            lo = mid + 1
        else:
            hi = mid - 1
    return False


@nb.njit(fastmath=False, parallel=False, cache=True)
def record_terminal_death(
    bufs: TickDecisionBuffers,
    out_idx: int,
    tick: int,
    aid: int,
    ax: int,
    ay: int,
    energy_before_zero: float,
    food_c0: float,
    age_val: int,
    others_c0: int,
    heading_val: int,
    mem_x_val: int,
    mem_y_val: int,
    outcome_code: int,
) -> int:
    """Append a terminal phase-3 death record (starvation or Gompertz age) to TickDecisionBuffers."""
    if out_idx >= bufs.tick.shape[0]:
        return out_idx
    nan_val = math.nan
    bufs.tick[out_idx] = np.int32(tick)
    bufs.agent_id[out_idx] = np.int64(aid)
    bufs.order_index[out_idx] = np.int32(-1)
    bufs.x[out_idx] = np.int16(ax)
    bufs.y[out_idx] = np.int16(ay)
    bufs.energy[out_idx] = energy_before_zero
    bufs.food_c0[out_idx] = food_c0
    bufs.score_c0[out_idx] = nan_val
    bufs.u_forage[out_idx] = nan_val
    bufs.u_move[out_idx] = nan_val
    bufs.u_reproduce[out_idx] = nan_val
    bufs.u_share[out_idx] = nan_val
    bufs.u_rest[out_idx] = nan_val
    bufs.best_target_score[out_idx] = nan_val
    bufs.v_mem[out_idx] = nan_val
    bufs.share_target_id[out_idx] = np.int32(-1)
    bufs.age[out_idx] = np.int32(age_val)
    bufs.target_x[out_idx] = np.int16(-1)
    bufs.target_y[out_idx] = np.int16(-1)
    bufs.mem_x[out_idx] = np.int16(mem_x_val)
    bufs.mem_y[out_idx] = np.int16(mem_y_val)
    bufs.others_c0[out_idx] = np.uint16(others_c0 if others_c0 >= 0 else 0)
    bufs.chosen_action[out_idx] = np.uint8(ACTION_DEAD)
    bufs.outcome_code[out_idx] = np.uint8(outcome_code)
    bufs.move_dir[out_idx] = np.int8(-1)
    bufs.move_reason[out_idx] = np.uint8(MOVE_REASON_NONE)
    bufs.heading[out_idx] = np.int8(heading_val)
    bufs.flags[out_idx] = np.uint8(0)
    return out_idx + 1


@nb.njit(fastmath=False, parallel=False, cache=True)
def record_agent_decision(
    bufs: TickDecisionBuffers,
    out_idx: int,
    tick: int,
    aid: int,
    order_index: int,
    ax: int,
    ay: int,
    energy_pre: float,
    food_c0: float,
    score_c0: float,
    u_forage: float,
    u_move: float,
    u_repro: float,
    u_share: float,
    u_rest: float,
    best_target_score: float,
    v_mem: float,
    share_target_id: int,
    age_val: int,
    target_x: int,
    target_y: int,
    mem_x_val: int,
    mem_y_val: int,
    others_c0: int,
    chosen_action: int,
    outcome_code: int,
    move_dir: int,
    move_reason: int,
    heading_pre: int,
    pool_full_blocked: bool,
) -> int:
    """Append an exact pre-action Utility AI decision record to TickDecisionBuffers."""
    if out_idx >= bufs.tick.shape[0]:
        return out_idx
    nan_val = math.nan
    neg_cut = -1e290

    flags = 0
    if u_forage > neg_cut:
        flags |= FLAG_FORAGE_OK
        uf_out = u_forage
    else:
        uf_out = nan_val

    if u_move > neg_cut:
        flags |= FLAG_MOVE_OK
        um_out = u_move
    else:
        um_out = nan_val

    if u_repro > neg_cut:
        flags |= FLAG_REPRO_OK
        ur_out = u_repro
    else:
        ur_out = nan_val

    if u_share > neg_cut:
        flags |= FLAG_SHARE_OK
        ush_out = u_share
    else:
        ush_out = nan_val

    if u_rest > neg_cut:
        flags |= FLAG_REST_OK
        urest_out = u_rest
    else:
        urest_out = nan_val

    if pool_full_blocked:
        flags |= FLAG_POOL_FULL_BLOCKED

    bts_out = best_target_score if best_target_score > neg_cut else nan_val

    bufs.tick[out_idx] = np.int32(tick)
    bufs.agent_id[out_idx] = np.int64(aid)
    bufs.order_index[out_idx] = np.int32(order_index)
    bufs.x[out_idx] = np.int16(ax)
    bufs.y[out_idx] = np.int16(ay)
    bufs.energy[out_idx] = energy_pre
    bufs.food_c0[out_idx] = food_c0
    bufs.score_c0[out_idx] = score_c0
    bufs.u_forage[out_idx] = uf_out
    bufs.u_move[out_idx] = um_out
    bufs.u_reproduce[out_idx] = ur_out
    bufs.u_share[out_idx] = ush_out
    bufs.u_rest[out_idx] = urest_out
    bufs.best_target_score[out_idx] = bts_out
    bufs.v_mem[out_idx] = v_mem
    bufs.share_target_id[out_idx] = np.int32(share_target_id)
    bufs.age[out_idx] = np.int32(age_val)
    bufs.target_x[out_idx] = np.int16(target_x)
    bufs.target_y[out_idx] = np.int16(target_y)
    bufs.mem_x[out_idx] = np.int16(mem_x_val)
    bufs.mem_y[out_idx] = np.int16(mem_y_val)
    bufs.others_c0[out_idx] = np.uint16(others_c0 if others_c0 >= 0 else 0)
    bufs.chosen_action[out_idx] = np.uint8(chosen_action)
    bufs.outcome_code[out_idx] = np.uint8(outcome_code)
    bufs.move_dir[out_idx] = np.int8(move_dir)
    bufs.move_reason[out_idx] = np.uint8(move_reason)
    bufs.heading[out_idx] = np.int8(heading_pre)
    bufs.flags[out_idx] = np.uint8(flags)
    return out_idx + 1


def parse_track_auto(spec: str | None) -> tuple[str, int]:
    """Parse --track-auto specification ('none' or 'sample:K')."""
    if spec is None:
        return "none", 0
    s = spec.strip().lower()
    if s in ("", "none", "off", "0"):
        return "none", 0
    if s.startswith("sample:"):
        k_str = s.split(":", 1)[1].strip()
        try:
            k = int(k_str)
        except ValueError as exc:
            raise ValueError(f"Invalid --track-auto count in {spec!r}; expected 'sample:<int>'.") from exc
        if k < 0:
            raise ValueError(f"--track-auto sample count must be >= 0, got {k}.")
        return ("none", 0) if k == 0 else ("sample", k)
    if s.startswith("founders:"):
        # Alias kept for ergonomics
        k_str = s.split(":", 1)[1].strip()
        try:
            k = int(k_str)
        except ValueError as exc:
            raise ValueError(f"Invalid --track-auto count in {spec!r}; expected 'founders:<int>'.") from exc
        if k < 0:
            raise ValueError(f"--track-auto founders count must be >= 0, got {k}.")
        return ("none", 0) if k == 0 else ("founders", k)
    raise ValueError(f"Unsupported --track-auto spec {spec!r}; expected 'none' or 'sample:K'.")


def select_stratified_sample_ids(state: WorldState, k: int) -> list[int]:
    """Deterministically select up to K alive agent IDs stratified across active map component_id.

    Never touches simulation PRNGs. Guarantees at least 1 representative per inhabited component
    (e.g. mainland #1 and island #2+) in both `genesis run` and `genesis branch`.
    """
    n = int(state.n_alive)
    if k <= 0 or n == 0:
        return []
    alive_slots = state.alive_by_id[:n]
    if n <= k:
        return [int(state.agent_id[int(s)]) for s in alive_slots]

    # Group alive slots by their current component_id (preserving ascending agent_id order)
    by_comp: dict[int, list[int]] = {}
    for s in alive_slots:
        si = int(s)
        cid = int(state.component_id[int(state.y[si]), int(state.x[si])])
        by_comp.setdefault(cid, []).append(si)

    chosen_slots: list[int] = []
    chosen_set: set[int] = set()

    # Step 1: guarantee at least 1 agent per inhabited component (ascending component_id)
    for cid in sorted(by_comp.keys()):
        if len(chosen_slots) >= k:
            break
        comp_slots = by_comp[cid]
        pick = comp_slots[0]
        chosen_slots.append(pick)
        chosen_set.add(pick)

    # Step 2: distribute remaining quota evenly across remaining alive slots
    rem = k - len(chosen_slots)
    if rem > 0:
        pool = [int(s) for s in alive_slots if int(s) not in chosen_set]
        m = len(pool)
        if rem >= m:
            chosen_slots.extend(pool)
        else:
            for i in range(rem):
                idx = (i * m) // rem
                chosen_slots.append(pool[idx])

    chosen_ids = sorted(int(state.agent_id[s]) for s in chosen_slots)
    return chosen_ids


class DecisionTracker:
    """Manages ENG-07 pre-tick Utility AI tracking across ticks with zero-overhead when off."""

    def __init__(
        self,
        *,
        tracked_ids: Sequence[int] | None = None,
        track_auto: str | None = None,
        track_descendants: bool = False,
        max_tracked: int = 64,
        track_all: bool = False,
        mode_label: str = "none",
    ) -> None:
        if max_tracked < 1:
            raise ValueError(f"max_tracked must be >= 1, got {max_tracked}.")
        self.track_all = bool(track_all)
        self.track_descendants = bool(track_descendants)
        self.max_tracked = int(max_tracked)
        self.track_auto_spec = track_auto
        self.mode_label = mode_label

        init_ids = sorted({int(i) for i in (tracked_ids or []) if int(i) >= 0})
        self._initial_explicit_ids: list[int] = init_ids
        self.active_tracked_ids: np.ndarray = np.array(init_ids, dtype=np.int64)
        self.min_tid: int = int(init_ids[0]) if init_ids else 0
        self.max_tid: int = int(init_ids[-1]) if init_ids else -1

        self.ever_tracked_ids: set[int] = set(init_ids)
        self._active_set: set[int] = set(init_ids)
        self._active_lineage: dict[int, int] = {}
        self._tracked_lineages: set[int] = set()
        self._initialized = False

        self._tick_bufs: TickDecisionBuffers = _EMPTY_DECISION_BUFFERS
        self._last_n_logged: int = 0
        self._chunks: list[dict[str, np.ndarray]] = []
        self._total_records: int = 0

    @classmethod
    def from_cli_and_config(
        cls,
        *,
        config_tracked_ids: Sequence[int],
        record_replay: bool,
        cli_track_agents: Sequence[int] | None = None,
        cli_track_auto: str | None = None,
        track_descendants: bool = False,
        max_tracked: int = 64,
        track_all: bool = False,
    ) -> DecisionTracker | None:
        """Resolve tracking mode strictly by spec priority without mutating SimConfig.

        Priority:
          --track-all > --track-agents / config.tracked_agent_ids > --track-auto > default sample:12 (if replay)
        """
        if track_all:
            return cls(
                track_all=True,
                track_descendants=False,
                max_tracked=max_tracked,
                mode_label="all",
            )

        merged_ids = sorted(
            {int(x) for x in config_tracked_ids if int(x) >= 0}
            | {int(x) for x in (cli_track_agents or []) if int(x) >= 0}
        )
        if merged_ids:
            return cls(
                tracked_ids=merged_ids,
                track_descendants=track_descendants,
                max_tracked=max_tracked,
                mode_label="ids",
            )

        if cli_track_auto is not None:
            kind, k = parse_track_auto(cli_track_auto)
            if kind == "none" or k == 0:
                return None
            return cls(
                track_auto=cli_track_auto,
                track_descendants=track_descendants,
                max_tracked=max_tracked,
                mode_label="auto",
            )

        if record_replay:
            return cls(
                track_auto="sample:12",
                track_descendants=track_descendants,
                max_tracked=max_tracked,
                mode_label="auto",
            )
        return None

    @property
    def total_records(self) -> int:
        return self._total_records

    @property
    def track_mode(self) -> int:
        if self.track_all:
            return TRACK_MODE_ALL
        if self.active_tracked_ids.size > 0:
            return TRACK_MODE_IDS
        return TRACK_MODE_OFF

    def _sync_active_array(self) -> None:
        if not self._active_set:
            self.active_tracked_ids = _EMPTY_TRACKED_IDS
            self.min_tid = 0
            self.max_tid = -1
        else:
            arr = np.array(sorted(self._active_set), dtype=np.int64)
            self.active_tracked_ids = arr
            self.min_tid = int(arr[0])
            self.max_tid = int(arr[-1])

    def initialize_from_state(self, state: WorldState) -> None:
        """Resolve auto-selection and initial lineage map from tick-0 or branch WorldState."""
        if self._initialized:
            return
        self._initialized = True

        if self.track_all:
            return

        if not self._active_set and self.track_auto_spec is not None:
            kind, k = parse_track_auto(self.track_auto_spec)
            if kind == "sample":
                picked = select_stratified_sample_ids(state, k)
            elif kind == "founders":
                n = min(k, int(state.n_alive))
                picked = [int(state.agent_id[int(state.alive_by_id[i])]) for i in range(n)]
            else:
                picked = []
            self._active_set = set(picked)
            self.ever_tracked_ids.update(picked)

        # Populate lineage map for currently alive tracked agents
        if self._active_set and state.n_alive > 0:
            alive_slots = state.alive_by_id[: state.n_alive]
            alive_ids = state.agent_id[alive_slots]
            for pos, s in enumerate(alive_slots):
                aid = int(alive_ids[pos])
                if aid in self._active_set:
                    lid = int(state.lineage_id[int(s)])
                    self._active_lineage[aid] = lid
                    if lid >= 0:
                        self._tracked_lineages.add(lid)

        self._sync_active_array()

    def prepare_for_tick(
        self, state: WorldState
    ) -> tuple[int, np.ndarray, int, int, TickDecisionBuffers]:
        """Prepare zero-allocation buffers for the upcoming tick (sized before phase 3)."""
        if not self._initialized:
            self.initialize_from_state(state)

        mode = self.track_mode
        if mode == TRACK_MODE_OFF:
            self._last_n_logged = 0
            return TRACK_MODE_OFF, _EMPTY_TRACKED_IDS, 0, -1, _EMPTY_DECISION_BUFFERS

        n_alive_pre = int(state.n_alive)
        if mode == TRACK_MODE_ALL:
            needed = n_alive_pre
        else:
            needed = min(n_alive_pre, int(self.active_tracked_ids.size))

        if needed > self._tick_bufs.tick.shape[0]:
            new_cap = max(needed, self._tick_bufs.tick.shape[0] * 2, 16)
            self._tick_bufs = allocate_tick_decision_buffers(new_cap)

        self._last_n_logged = 0
        return mode, self.active_tracked_ids, self.min_tid, self.max_tid, self._tick_bufs

    def commit_tick(self, state: WorldState, n_logged: int) -> None:
        """Archive logged tick records, prune dead tracked agents, and enroll descendants."""
        self._last_n_logged = int(n_logged)
        if n_logged > 0:
            b = self._tick_bufs
            chunk = {
                "tick": b.tick[:n_logged].copy(),
                "agent_id": b.agent_id[:n_logged].astype(np.uint32, copy=True),
                "order_index": b.order_index[:n_logged].copy(),
                "x": b.x[:n_logged].copy(),
                "y": b.y[:n_logged].copy(),
                "energy": b.energy[:n_logged].astype(np.float32),
                "food_c0": b.food_c0[:n_logged].astype(np.float32),
                "score_c0": b.score_c0[:n_logged].astype(np.float32),
                "u_forage": b.u_forage[:n_logged].astype(np.float32),
                "u_move": b.u_move[:n_logged].astype(np.float32),
                "u_reproduce": b.u_reproduce[:n_logged].astype(np.float32),
                "u_share": b.u_share[:n_logged].astype(np.float32),
                "u_rest": b.u_rest[:n_logged].astype(np.float32),
                "best_target_score": b.best_target_score[:n_logged].astype(np.float32),
                "v_mem": b.v_mem[:n_logged].astype(np.float32),
                "share_target_id": b.share_target_id[:n_logged].copy(),
                "age": np.minimum(b.age[:n_logged], 65535).astype(np.uint16),
                "target_x": b.target_x[:n_logged].copy(),
                "target_y": b.target_y[:n_logged].copy(),
                "mem_x": b.mem_x[:n_logged].copy(),
                "mem_y": b.mem_y[:n_logged].copy(),
                "others_c0": np.minimum(b.others_c0[:n_logged], 255).astype(np.uint8),
                "chosen_action": b.chosen_action[:n_logged].copy(),
                "outcome_code": b.outcome_code[:n_logged].copy(),
                "move_dir": b.move_dir[:n_logged].copy(),
                "move_reason": b.move_reason[:n_logged].copy(),
                "heading": b.heading[:n_logged].copy(),
                "flags": b.flags[:n_logged].copy(),
            }
            self._chunks.append(chunk)
            self._total_records += int(n_logged)

        if self.track_all or (not self._active_set and not (self.track_descendants and self._tracked_lineages)):
            return

        changed = False
        # 1. Remove tracked agents that died during phase 3
        if n_logged > 0:
            outcomes = self._tick_bufs.outcome_code[:n_logged]
            aids = self._tick_bufs.agent_id[:n_logged]
            for i in range(n_logged):
                oc = int(outcomes[i])
                if (
                    oc == OUTCOME_DIED_STARVATION
                    or oc == OUTCOME_DIED_AGE
                    or oc == OUTCOME_DIED_LOAD
                    or oc == OUTCOME_DIED_EXT
                ):
                    dead_id = int(aids[i])
                    if dead_id in self._active_set:
                        self._active_set.discard(dead_id)
                        self._active_lineage.pop(dead_id, None)
                        changed = True

        # 2. Enroll descendants of tracked agents / surviving tracked lineages in O(births) with lineage fairness
        if self.track_descendants and state.n_alive > 0 and (self._active_set or self._tracked_lineages):
            lin_counts: dict[int, int] = {}
            for lid in self._active_lineage.values():
                lin_counts[lid] = lin_counts.get(lid, 0) + 1

            cur_tick = int(state.tick)
            candidates: list[tuple[int, int, int]] = []  # (priority_tier, child_id, lineage_id)
            idx = int(state.n_alive) - 1
            while idx >= 0:
                slot = int(state.alive_by_id[idx])
                if int(state.birth_tick[slot]) != cur_tick:
                    break
                pid_a = int(state.parent_a_id[slot])
                pid_b = int(state.parent_b_id[slot])
                lid = int(state.lineage_id[slot])
                if pid_a in self._active_set or pid_b in self._active_set:
                    candidates.append((0, int(state.agent_id[slot]), lid))
                elif lid in self._tracked_lineages and lin_counts.get(lid, 0) == 0:
                    candidates.append((1, int(state.agent_id[slot]), lid))
                idx -= 1

            if candidates:
                candidates.reverse()  # ascending child_id
                free_slots = self.max_tracked - len(self._active_set)
                if free_slots > 0:
                    if len(candidates) <= free_slots:
                        for _tier, cid, lid in candidates:
                            self._active_set.add(cid)
                            self._active_lineage[cid] = lid
                            if lid >= 0:
                                self._tracked_lineages.add(lid)
                            self.ever_tracked_ids.add(cid)
                        changed = True
                    else:
                        remaining = list(candidates)
                        for _ in range(free_slots):
                            best_pos = 0
                            t0, cid0, lid0 = remaining[0]
                            best_key = (lin_counts.get(lid0, 0), t0, cid0)
                            for j in range(1, len(remaining)):
                                tj, cidj, lidj = remaining[j]
                                k_j = (lin_counts.get(lidj, 0), tj, cidj)
                                if k_j < best_key:
                                    best_key = k_j
                                    best_pos = j
                            _tier, cid, lid = remaining.pop(best_pos)
                            self._active_set.add(cid)
                            self._active_lineage[cid] = lid
                            if lid >= 0:
                                self._tracked_lineages.add(lid)
                            self.ever_tracked_ids.add(cid)
                            lin_counts[lid] = lin_counts.get(lid, 0) + 1
                        changed = True

        if changed:
            self._sync_active_array()

    def last_tick_records(self) -> list[dict[str, Any]]:
        """Return exact float64 Python dicts for all records logged on the most recent tick."""
        n = self._last_n_logged
        if n <= 0:
            return []
        b = self._tick_bufs
        out: list[dict[str, Any]] = []
        for i in range(n):
            fl = int(b.flags[i])
            out.append(
                {
                    "tick": int(b.tick[i]),
                    "agent_id": int(b.agent_id[i]),
                    "order_index": int(b.order_index[i]),
                    "x": int(b.x[i]),
                    "y": int(b.y[i]),
                    "energy": float(b.energy[i]),
                    "age": int(b.age[i]),
                    "heading": int(b.heading[i]),
                    "food_c0": float(b.food_c0[i]),
                    "others_c0": int(b.others_c0[i]),
                    "mem_x": int(b.mem_x[i]),
                    "mem_y": int(b.mem_y[i]),
                    "v_mem": float(b.v_mem[i]),
                    "score_c0": float(b.score_c0[i]),
                    "u_forage": float(b.u_forage[i]),
                    "u_move": float(b.u_move[i]),
                    "u_reproduce": float(b.u_reproduce[i]),
                    "u_share": float(b.u_share[i]),
                    "u_rest": float(b.u_rest[i]),
                    "best_target_score": float(b.best_target_score[i]),
                    "share_target_id": int(b.share_target_id[i]),
                    "target_x": int(b.target_x[i]),
                    "target_y": int(b.target_y[i]),
                    "move_dir": int(b.move_dir[i]),
                    "move_reason": MOVE_REASON_NAMES[int(b.move_reason[i])],
                    "move_reason_code": int(b.move_reason[i]),
                    "chosen_action": CHOSEN_ACTION_NAMES[int(b.chosen_action[i])],
                    "chosen_action_code": int(b.chosen_action[i]),
                    "outcome": OUTCOME_NAMES[int(b.outcome_code[i])],
                    "outcome_code": int(b.outcome_code[i]),
                    "flags": fl,
                    "pool_full_blocked": bool(fl & FLAG_POOL_FULL_BLOCKED),
                }
            )
        return out

    def collect_soa(self) -> dict[str, np.ndarray]:
        """Concatenate all recorded chunks into a single SoA dictionary (float32/packed dtypes)."""
        if not self._chunks:
            return empty_decisions_soa()
        if len(self._chunks) == 1:
            return {k: v.copy() for k, v in self._chunks[0].items()}
        keys = self._chunks[0].keys()
        return {k: np.concatenate([ch[k] for ch in self._chunks]) for k in keys}

    def metadata_tracked_ids(self) -> list[int]:
        """Return tracked_agent_ids list for replay_meta.json (empty list for track_all)."""
        if self.track_all:
            return []
        return sorted(self.ever_tracked_ids)


_DECISION_COL_SPECS: tuple[tuple[str, np.dtype], ...] = (
    # 4-byte aligned columns (14 x 4 = 56 B)
    ("tick", np.dtype("<i4")),
    ("agent_id", np.dtype("<u4")),
    ("order_index", np.dtype("<i4")),
    ("energy", np.dtype("<f4")),
    ("food_c0", np.dtype("<f4")),
    ("score_c0", np.dtype("<f4")),
    ("u_forage", np.dtype("<f4")),
    ("u_move", np.dtype("<f4")),
    ("u_reproduce", np.dtype("<f4")),
    ("u_share", np.dtype("<f4")),
    ("u_rest", np.dtype("<f4")),
    ("best_target_score", np.dtype("<f4")),
    ("v_mem", np.dtype("<f4")),
    ("share_target_id", np.dtype("<i4")),
    # 2-byte aligned columns (7 x 2 = 14 B)
    ("x", np.dtype("<i2")),
    ("y", np.dtype("<i2")),
    ("age", np.dtype("<u2")),
    ("target_x", np.dtype("<i2")),
    ("target_y", np.dtype("<i2")),
    ("mem_x", np.dtype("<i2")),
    ("mem_y", np.dtype("<i2")),
    # 1-byte columns (7 x 1 = 7 B) -> total 77 B/record + final pad4
    ("others_c0", np.dtype("u1")),
    ("chosen_action", np.dtype("u1")),
    ("outcome_code", np.dtype("u1")),
    ("move_dir", np.dtype("i1")),
    ("move_reason", np.dtype("u1")),
    ("heading", np.dtype("i1")),
    ("flags", np.dtype("u1")),
)


def empty_decisions_soa() -> dict[str, np.ndarray]:
    return {name: np.empty(0, dtype=dt) for name, dt in _DECISION_COL_SPECS}


def _pad4_bytes(nbytes: int) -> bytes:
    rem = nbytes & 3
    return b"\x00" * ((4 - rem) & 3)


def encode_decisions_bytes(soa: dict[str, np.ndarray]) -> bytes:
    """Encode columnar decision arrays into raw Little-Endian GND2 binary format."""
    n = int(soa["tick"].shape[0])
    parts: list[bytes] = [
        struct.pack("<4sHHII", DECISIONS_MAGIC, DECISIONS_BIN_VERSION, 0, n, 0)
    ]
    total = 16
    if n > 0:
        for name, dt in _DECISION_COL_SPECS:
            raw = np.ascontiguousarray(soa[name], dtype=dt).tobytes()
            parts.append(raw)
            total += len(raw)
        pad = _pad4_bytes(total)
        if pad:
            parts.append(pad)
    return b"".join(parts)


def decode_decisions_bytes(raw: bytes | memoryview) -> dict[str, np.ndarray]:
    """Decode raw Little-Endian GND2 binary bytes into columnar numpy arrays."""
    mv = memoryview(raw)
    if len(mv) < 16:
        raise ValueError("Invalid GND2 decisions payload: shorter than 16-byte header.")
    magic, ver, _flags, n, _reserved = struct.unpack_from("<4sHHII", mv, 0)
    if magic != DECISIONS_MAGIC:
        raise ValueError(f"Invalid decisions magic {magic!r}, expected {DECISIONS_MAGIC!r}.")
    if ver != DECISIONS_BIN_VERSION:
        raise ValueError(f"Unsupported decisions binary version {ver}; expected {DECISIONS_BIN_VERSION}.")
    if n == 0:
        return empty_decisions_soa()

    off = 16
    out: dict[str, np.ndarray] = {}
    for name, dt in _DECISION_COL_SPECS:
        itemsize = dt.itemsize
        if off % itemsize != 0:
            raise ValueError(f"Unaligned GND2 offset {off} for column {name!r} (align {itemsize}).")
        nbytes = n * itemsize
        if off + nbytes > len(mv):
            raise ValueError(f"Truncated GND2 payload while reading column {name!r}.")
        out[name] = np.frombuffer(mv[off : off + nbytes], dtype=dt).copy()
        off += nbytes
    return out


def write_decisions_bin(
    soa: dict[str, np.ndarray],
    path: str | Path,
    *,
    compresslevel: int = 3,
) -> Path:
    """Write GND2 decisions SoA to gzip-compressed binary file (valid even for D == 0)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = encode_decisions_bytes(soa)
    with gzip.open(p, "wb", compresslevel=compresslevel) as f:
        f.write(raw)
    return p


def read_decisions_bin(path: str | Path) -> dict[str, np.ndarray]:
    """Read gzip-compressed (or raw) GND2 binary file into columnar numpy arrays."""
    p = Path(path)
    with open(p, "rb") as f:
        head = f.read(2)
    if head == b"\x1f\x8b":
        with gzip.open(p, "rb") as f:
            raw = f.read()
    else:
        raw = p.read_bytes()
    return decode_decisions_bytes(raw)


def _f32_or_none(val: Any) -> float | None:
    fv = float(np.float32(val))
    return None if math.isnan(fv) else fv


def write_decisions_jsonl(soa: dict[str, np.ndarray], path: str | Path) -> Path:
    """Write ENG-07 decisions as UTF-8 NDJSON with float32-equivalent precision (valid empty file if D == 0)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = int(soa["tick"].shape[0])
    with open(p, "w", encoding="utf-8") as f:
        for i in range(n):
            fl = int(soa["flags"][i])
            rec = {
                "tick": int(soa["tick"][i]),
                "agent_id": int(soa["agent_id"][i]),
                "order_index": int(soa["order_index"][i]),
                "x": int(soa["x"][i]),
                "y": int(soa["y"][i]),
                "energy": _f32_or_none(soa["energy"][i]),
                "age": int(soa["age"][i]),
                "heading": int(soa["heading"][i]),
                "food_c0": _f32_or_none(soa["food_c0"][i]),
                "others_c0": int(soa["others_c0"][i]),
                "mem_x": int(soa["mem_x"][i]),
                "mem_y": int(soa["mem_y"][i]),
                "v_mem": _f32_or_none(soa["v_mem"][i]),
                "score_c0": _f32_or_none(soa["score_c0"][i]),
                "u_forage": _f32_or_none(soa["u_forage"][i]),
                "u_move": _f32_or_none(soa["u_move"][i]),
                "u_reproduce": _f32_or_none(soa["u_reproduce"][i]),
                "u_share": _f32_or_none(soa["u_share"][i]),
                "u_rest": _f32_or_none(soa["u_rest"][i]),
                "best_target_score": _f32_or_none(soa["best_target_score"][i]),
                "share_target_id": int(soa["share_target_id"][i]),
                "target_x": int(soa["target_x"][i]),
                "target_y": int(soa["target_y"][i]),
                "move_dir": int(soa["move_dir"][i]),
                "move_reason": MOVE_REASON_NAMES[int(soa["move_reason"][i])],
                "chosen_action": CHOSEN_ACTION_NAMES[int(soa["chosen_action"][i])],
                "outcome": OUTCOME_NAMES[int(soa["outcome_code"][i])],
                "pool_full_blocked": bool(fl & FLAG_POOL_FULL_BLOCKED),
            }
            f.write(json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
    return p


def read_decisions_jsonl(path: str | Path) -> dict[str, np.ndarray]:
    """Read UTF-8 NDJSON decisions file into the exact same columnar SoA as read_decisions_bin."""
    p = Path(path)
    rows: list[dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    n = len(rows)
    if n == 0:
        return empty_decisions_soa()

    out = {name: np.empty(n, dtype=dt) for name, dt in _DECISION_COL_SPECS}
    for i, r in enumerate(rows):
        out["tick"][i] = int(r["tick"])
        out["agent_id"][i] = int(r["agent_id"])
        out["order_index"][i] = int(r["order_index"])
        out["energy"][i] = math.nan if r["energy"] is None else float(r["energy"])
        out["food_c0"][i] = math.nan if r["food_c0"] is None else float(r["food_c0"])
        out["score_c0"][i] = math.nan if r["score_c0"] is None else float(r["score_c0"])
        uf = r["u_forage"]
        um = r["u_move"]
        ur = r["u_reproduce"]
        ush = r.get("u_share")
        urest = r["u_rest"]
        out["u_forage"][i] = math.nan if uf is None else float(uf)
        out["u_move"][i] = math.nan if um is None else float(um)
        out["u_reproduce"][i] = math.nan if ur is None else float(ur)
        out["u_share"][i] = math.nan if ush is None else float(ush)
        out["u_rest"][i] = math.nan if urest is None else float(urest)
        bts = r["best_target_score"]
        out["best_target_score"][i] = math.nan if bts is None else float(bts)
        vm = r["v_mem"]
        out["v_mem"][i] = math.nan if vm is None else float(vm)
        out["share_target_id"][i] = int(r.get("share_target_id", -1))
        out["x"][i] = int(r["x"])
        out["y"][i] = int(r["y"])
        out["age"][i] = min(int(r["age"]), 65535)
        out["target_x"][i] = int(r["target_x"])
        out["target_y"][i] = int(r["target_y"])
        out["mem_x"][i] = int(r["mem_x"])
        out["mem_y"][i] = int(r["mem_y"])
        out["others_c0"][i] = min(int(r["others_c0"]), 255)
        out["chosen_action"][i] = CHOSEN_ACTION_NAME_TO_CODE[str(r["chosen_action"])]
        out["outcome_code"][i] = OUTCOME_NAME_TO_CODE[str(r["outcome"])]
        out["move_dir"][i] = int(r["move_dir"])
        out["move_reason"][i] = MOVE_REASON_NAME_TO_CODE[str(r["move_reason"])]
        out["heading"][i] = int(r["heading"])
        fl = 0
        if uf is not None:
            fl |= FLAG_FORAGE_OK
        if um is not None:
            fl |= FLAG_MOVE_OK
        if ur is not None:
            fl |= FLAG_REPRO_OK
        if ush is not None:
            fl |= FLAG_SHARE_OK
        if urest is not None:
            fl |= FLAG_REST_OK
        if bool(r.get("pool_full_blocked", False)):
            fl |= FLAG_POOL_FULL_BLOCKED
        out["flags"][i] = fl
    return out


def load_decision_log(run_dir: str | Path) -> dict[str, np.ndarray]:
    """Load ENG-07 decision log from `<run_dir>/replay/` transparently supporting bin and jsonl."""
    replay_dir = Path(run_dir) / "replay"
    meta_path = replay_dir / "replay_meta.json"
    if meta_path.is_file():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        fmt = str(meta.get("decisions_format", "bin"))
        rel = meta.get("files", {}).get("decisions")
        if rel:
            dec_path = replay_dir / rel
            if fmt == "jsonl" or str(rel).endswith(".jsonl"):
                return read_decisions_jsonl(dec_path)
            return read_decisions_bin(dec_path)

    bin_path = replay_dir / "decisions.bin.gz"
    if bin_path.is_file():
        return read_decisions_bin(bin_path)
    jsonl_path = replay_dir / "decisions.jsonl"
    if jsonl_path.is_file():
        return read_decisions_jsonl(jsonl_path)
    raise FileNotFoundError(f"No ENG-07 decision log found in {replay_dir}.")
