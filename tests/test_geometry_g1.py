"""v0.2a acceptance tests: Geometry G1 (octile_dist, sqrt(2) cost, relief bypass, no corner-cutting, 4-conn worldgen)."""

from __future__ import annotations

from collections import deque
import math

import numpy as np
import pytest

from genesis.config import (
    GeometryConfig,
    MapConfig,
    PopulationConfig,
    ProceduralMapConfig,
    ReproductionConfig,
    SimConfig,
)
from genesis.core.decision import first_step_toward, is_step_allowed, octile_dist, octile_dist_delta
from genesis.core.engine import step
from genesis.core.genetics import NUM_GENES
from genesis.core.state import (
    ACTION_NONE,
    DIR8_STEP_MULT,
    DX_8,
    DY_8,
    SQRT2,
    create_initial_state,
    heap_pop_min,
    rebuild_bookkeeping,
)
from genesis.worldgen.biomes import BIOME_HIGHLANDS, BIOME_PLAINS, BIOME_WATER
from genesis.worldgen.generator import MapGenerationError, generate_map
from genesis.worldgen.presets import _compute_components_g1


def test_octile_dist_identities() -> None:
    assert octile_dist(0, 0, 0, 0) == 0.0
    assert math.isclose(octile_dist(0, 0, 1, 0), 1.0, rel_tol=1e-12)
    assert math.isclose(octile_dist(0, 0, 0, 1), 1.0, rel_tol=1e-12)
    assert math.isclose(octile_dist(0, 0, 1, 1), SQRT2, rel_tol=1e-12)
    assert math.isclose(octile_dist(0, 0, 4, 4), 4.0 * SQRT2, rel_tol=1e-12)
    assert math.isclose(octile_dist(0, 0, 1, 2), 1.0 + SQRT2, rel_tol=1e-12)
    assert math.isclose(octile_dist_delta(-3, 5), 2.0 + 3.0 * SQRT2, rel_tol=1e-12)
    # Symmetry and triangle inequality
    pts = [(0, 0), (3, 1), (7, 5), (2, 6)]
    for x1, y1 in pts:
        for x2, y2 in pts:
            assert math.isclose(octile_dist(x1, y1, x2, y2), octile_dist(x2, y2, x1, y1), rel_tol=1e-12)
            for x3, y3 in pts:
                assert octile_dist(x1, y1, x3, y3) <= octile_dist(x1, y1, x2, y2) + octile_dist(x2, y2, x3, y3) + 1e-12


def test_diagonal_cost_no_double_count_and_highlands_bypass() -> None:
    """Verify exact est_travel on (1,1), (4,4) without double-counting, and highlands bypass on (1,2)."""
    h, w = 16, 16
    passable = np.ones((h, w), dtype=np.bool_)
    agent_count = np.zeros((h, w), dtype=np.int32)
    max_density = np.full((h, w), 6, dtype=np.int32)
    move_cost_mult = np.ones((h, w), dtype=np.float64)
    move_base = 1.05

    # (1, 1) diagonal neighbor: est_travel == sqrt(2) * move_base (NO double count!)
    d1, c1, est1 = first_step_toward(
        5, 5, 6, 6, w, h, passable, agent_count, max_density, move_cost_mult,
        move_base, 20.0, 1.0, True, True, np.uint64(1), np.uint64(1), np.uint64(0)
    )
    assert d1 == 3  # SE = (+1, +1)
    assert math.isclose(c1, SQRT2 * move_base, rel_tol=1e-12)
    assert math.isclose(est1, SQRT2 * move_base, rel_tol=1e-12)

    # (4, 4) diagonal target on flat terrain: est_travel == 4 * sqrt(2) * move_base
    d4, c4, est4 = first_step_toward(
        2, 2, 6, 6, w, h, passable, agent_count, max_density, move_cost_mult,
        move_base, 20.0, 1.0, True, True, np.uint64(1), np.uint64(1), np.uint64(0)
    )
    assert d4 == 3
    assert math.isclose(c4, SQRT2 * move_base, rel_tol=1e-12)
    assert math.isclose(est4, 4.0 * SQRT2 * move_base, rel_tol=1e-12)

    # (1, 2) target from (5, 5) to (6, 7): put expensive highlands (1.5x) on diagonal (6, 6)
    # while orthogonal (5, 6) is plains (1.0x).
    # Path via S (5, 6): nb_cost = 1.0 * mb, rem_oct to (6,7) = sqrt(2) -> est = (1 + sqrt(2)) * mb
    # Path via SE (6, 6): nb_cost = 1.5 * sqrt(2) * mb, rem_oct to (6,7) = 1.0 -> est = (1 + 1.5*sqrt(2)) * mb
    move_cost_mult[6, 6] = 1.5
    d_bypass, c_bypass, est_bypass = first_step_toward(
        5, 5, 6, 7, w, h, passable, agent_count, max_density, move_cost_mult,
        move_base, 20.0, 1.0, True, True, np.uint64(1), np.uint64(1), np.uint64(0)
    )
    assert d_bypass == 4  # S = (0, +1), cleanly bypassing highlands at (6, 6)!
    assert math.isclose(c_bypass, 1.0 * move_base, rel_tol=1e-12)
    assert math.isclose(est_bypass, (1.0 + SQRT2) * move_base, rel_tol=1e-12)


def test_no_corner_cutting_blocks_diagonal_strait_in_movement_and_birth() -> None:
    """Checkerboard (W, L / L, W) strictly blocks both diagonal movement and diagonal birth placement."""
    cfg = SimConfig(
        sim_seed=13,
        geometry=GeometryConfig(mode="octile_sqrt2", no_corner_cutting=True),
        map=MapConfig(width=8, height=8, mode="preset", preset="uniform_control"),
        reproduction=ReproductionConfig(
            mode="asexual",
            e_repro_min=9.0,
            e_repro_span=0.0,
            repro_e_max_cap_frac=1.0,
            cooldown_max=0,
            phi_min=0.40,
            phi_span=0.0,
            temperament_std=0.0,
        ),
        population=PopulationConfig(initial_count=0, pool_capacity=16),
    )
    state = create_initial_state(cfg)
    # Make everything water except two diagonally touching land cells (3, 3) and (4, 4)!
    state.biome_id[:, :] = BIOME_WATER
    state.passable[:, :] = False
    state.max_density[:, :] = 0
    state.k_base[:, :] = 0.0
    state.r_base[:, :] = 0.0
    state.food[:, :] = 0.0

    for y, x in ((3, 3), (4, 4)):
        state.biome_id[y, x] = BIOME_PLAINS
        state.passable[y, x] = True
        state.max_density[y, x] = 1
        state.move_cost_mult[y, x] = 1.0
    state.food[4, 4] = 12.0  # Rich food across the diagonal corner!

    # Direct check on is_step_allowed & first_step_toward
    assert not is_step_allowed(3, 3, 3, 8, 8, state.passable, True)  # SE blocked by (3,4) & (4,3) water
    assert is_step_allowed(3, 3, 3, 8, 8, state.passable, False)  # allowed only if legacy corner-cutting enabled

    d, _, _ = first_step_toward(
        3, 3, 4, 4, 8, 8, state.passable, state.agent_count, state.max_density, state.move_cost_mult,
        1.0, 20.0, 1.0, True, True, np.uint64(13), np.uint64(1), np.uint64(0)
    )
    assert d == -1

    # Place a mature, wealthy agent on (3, 3) where max_density == 1 (cell full!).
    # Neither movement nor birth may leak across the corner to (4, 4)!
    slot, state.n_free = heap_pop_min(state.free_slots, state.n_free)
    state.agent_id[slot] = 0
    state.alive[slot] = True
    state.x[slot] = 3
    state.y[slot] = 3
    state.energy[slot] = 25.0
    state.age[slot] = 30
    state.last_action[slot] = ACTION_NONE
    state.heading[slot] = 3
    state.genome[slot] = np.full(NUM_GENES, 0.5, dtype=np.float64)
    state.repro_cooldown[slot] = 0
    state.temperament[slot] = np.float32(1.0)
    state.lineage_id[slot] = 0
    state.parent_a_id[slot] = -1
    state.parent_b_id[slot] = -1
    state.agent_count[3, 3] = 1
    state.n_alive = 1
    state.next_agent_id = 1
    rebuild_bookkeeping(state)

    for _ in range(5):
        st = step(state)
        assert st.births == 0
        assert int(state.x[slot]) == 3 and int(state.y[slot]) == 3
        assert state.agent_count[4, 4] == 0


def test_g1_components_match_kernel_bfs_reachability_100_percent() -> None:
    """Theorem check: _compute_components_g1 (4-connected) matches kernel BFS via is_step_allowed 100%."""
    for seed in (42, 101, 202, 303):
        m = generate_map(
            MapConfig(
                width=48,
                height=48,
                mode="procedural",
                map_seed=seed,
                procedural=ProceduralMapConfig(world_archetype="isolated_island"),
            ),
            initial_count=120,
            no_corner_cutting=True,
        )
        h, w = m.passable.shape
        comp_g1, _ = _compute_components_g1(m.passable, no_corner_cutting=True)
        assert np.array_equal(comp_g1, m.component_id)

        # Build BFS components using exact kernel step rule `is_step_allowed(..., no_corner_cutting=True)`
        visited = np.zeros((h, w), dtype=np.int32)
        cid = 0
        for sy in range(h):
            for sx in range(w):
                if not m.passable[sy, sx] or visited[sy, sx] != 0:
                    continue
                cid += 1
                q = deque([(sx, sy)])
                visited[sy, sx] = cid
                while q:
                    cx, cy = q.popleft()
                    for d in range(8):
                        if is_step_allowed(cx, cy, d, w, h, m.passable, True):
                            nx = cx + int(DX_8[d])
                            ny = cy + int(DY_8[d])
                            if visited[ny, nx] == 0:
                                visited[ny, nx] = cid
                                q.append((nx, ny))

        # Check 1-to-1 partition equivalence between `comp_g1` and `visited`
        mapping: dict[int, int] = {}
        inv_mapping: dict[int, int] = {}
        for y in range(h):
            for x in range(w):
                a = int(comp_g1[y, x])
                b = int(visited[y, x])
                if not m.passable[y, x]:
                    assert a == 0 and b == 0
                    continue
                if a in mapping:
                    assert mapping[a] == b
                else:
                    assert b not in inv_mapping
                    mapping[a] = b
                    inv_mapping[b] = a


def test_procedural_4_connected_worldgen_robustness_20_seeds() -> None:
    """Regression check: switching from 8-conn to 4-conn (G1) does not break procedural map generation."""
    failures_natural = 0
    failures_island = 0
    for seed in range(1, 21):
        try:
            generate_map(
                MapConfig(width=64, height=64, mode="procedural", map_seed=seed),
                initial_count=200,
                no_corner_cutting=True,
            )
        except MapGenerationError:
            failures_natural += 1
        try:
            generate_map(
                MapConfig(
                    width=64,
                    height=64,
                    mode="procedural",
                    map_seed=seed,
                    procedural=ProceduralMapConfig(world_archetype="isolated_island"),
                ),
                initial_count=200,
                no_corner_cutting=True,
            )
        except MapGenerationError:
            failures_island += 1

    assert failures_natural == 0, f"Unexpected natural MapGenerationErrors under G1 4-conn: {failures_natural}/20"
    assert failures_island <= 2, f"Too many isolated_island MapGenerationErrors under G1 4-conn: {failures_island}/20"
