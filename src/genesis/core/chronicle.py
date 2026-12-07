"""Chronicle anomaly detector with O(1) lineage extinction tracking (P1a)."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from genesis.core.state import TickStats, WorldState


@dataclass
class Chronicle:
    window: int = 20
    drop_frac: float = 0.30
    records: list[dict[str, Any]] = field(default_factory=list)
    _pop_window: deque[tuple[int, int]] = field(default_factory=deque)
    _prev_active_lineages: int = 0
    _extinct_logged: bool = False
    _last_drop_tick: int = -1000

    def initialize(self, state: WorldState) -> None:
        self._prev_active_lineages = int(state.active_lineages)
        self._pop_window.clear()
        self._pop_window.append((state.tick, state.n_alive))
        self._extinct_logged = state.n_alive == 0

    def update(
        self,
        state: WorldState,
        stats: TickStats,
        started_events: list[str],
        ended_events: list[str],
    ) -> None:
        t = stats.tick
        for ev_id in started_events:
            self.records.append({"tick": t, "kind": "event_start", "event_id": ev_id})
        for ev_id in ended_events:
            self.records.append({"tick": t, "kind": "event_end", "event_id": ev_id})

        if stats.pool_full_hit:
            self.records.append({"tick": t, "kind": "pool_capacity_full", "n_alive": stats.n_alive})

        # Windowed population drop detector (> drop_frac over window ticks)
        self._pop_window.append((t, stats.n_alive))
        while self._pop_window and (t - self._pop_window[0][0]) > self.window:
            self._pop_window.popleft()
        if len(self._pop_window) >= 2:
            peak_pop = max(p for _, p in self._pop_window)
            if (
                peak_pop > 0
                and (peak_pop - stats.n_alive) / peak_pop > self.drop_frac
                and (t - self._last_drop_tick) >= self.window
            ):
                self._last_drop_tick = t
                self.records.append(
                    {
                        "tick": t,
                        "kind": "population_drop",
                        "peak": peak_pop,
                        "current": stats.n_alive,
                        "drop_frac": round((peak_pop - stats.n_alive) / peak_pop, 4),
                    }
                )

        # O(1) lineage extinction tracking via incremental active_lineages (P1a)
        cur_lin = int(stats.active_lineages)
        if cur_lin < self._prev_active_lineages:
            extinct_cnt = self._prev_active_lineages - cur_lin
            self._prev_active_lineages = cur_lin
            self.records.append(
                {
                    "tick": t,
                    "kind": "lineages_extinct",
                    "count": extinct_cnt,
                    "remaining": cur_lin,
                }
            )
        elif cur_lin > self._prev_active_lineages:
            self._prev_active_lineages = cur_lin

        if stats.n_alive == 0 and not self._extinct_logged:
            self._extinct_logged = True
            self.records.append({"tick": t, "kind": "world_extinct"})

    def save_jsonl(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for rec in self.records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
