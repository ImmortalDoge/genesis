"""Bitwise state-hash equivalence test: P1a+ (`A1+`) vs unmodified Genesis v0.1a.2 (`A0`).

Addresses independent review findings REV-01 and REV-04:
Verifies exact canonical SHA-256 `compute_state_hash` identity (including full pool arrays,
free_slots min-heap, rng_states, FoodLedger, and EnergyLedger) across 5 seeds x 1,000 ticks
on two presets (`two_oases` and `north_south_gradient`).
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from genesis.core.state import _canonical_bytes, compute_v01a2_compat_hash
from research.prototypes.a0_genesis_baseline import GenesisBaselinePrototype
from research.prototypes.a1_plus_legacy_rng import GenesisP1aPlusPrototype
from research.prototypes.common import ScenarioSpec


def _compute_v01a2_compatible_hash(opt_state) -> str:
    """Apply the EXACT `genesis.core.state.compute_state_hash` byte layout to `OptWorldState`."""
    h = hashlib.sha256()
    h.update(np.int64(opt_state.tick).tobytes())
    h.update(np.int32(opt_state.n_free).tobytes())
    h.update(np.int32(opt_state.n_alive).tobytes())
    h.update(np.int64(opt_state.next_agent_id).tobytes())

    for arr in (
        opt_state.biome_id,
        opt_state.food,
        opt_state.k_eff,
        opt_state.r_eff,
        opt_state.agent_count,
        opt_state.agent_id,
        opt_state.alive,
        opt_state.x,
        opt_state.y,
        opt_state.energy,
        opt_state.age,
        opt_state.last_action,
        opt_state.heading,
        opt_state.mem_x,
        opt_state.mem_y,
        opt_state.mem_food,
        opt_state.mem_tick,
        opt_state.genome,
        opt_state.lineage_id,
        opt_state.parent_id,
        opt_state.generation,
        opt_state.birth_tick,
        opt_state.birth_x,
        opt_state.birth_y,
        opt_state.birth_biome,
        opt_state.free_slots[: opt_state.n_free],
        opt_state.rng_states,
        opt_state.food_ledger.to_array(),
        opt_state.energy_ledger.to_array(),
    ):
        h.update(_canonical_bytes(arr))
    return h.hexdigest()


@pytest.mark.parametrize("preset", ["two_oases", "north_south_gradient"])
@pytest.mark.parametrize("seed", [1, 2, 3, 42, 100])
def test_p1a_plus_matches_v01a2_bitwise_state_hash_1000_ticks(preset: str, seed: int) -> None:
    """Assert 100% bitwise SHA-256 identity between unmodified v0.1a.2 and P1a+ over 1,000 ticks."""
    spec = ScenarioSpec(
        sim_seed=seed,
        width=64,
        height=64,
        preset=preset,
        initial_count=200,
        pool_capacity=20_000,
        collect_stats=False,
    )
    a0 = GenesisBaselinePrototype()
    a1p = GenesisP1aPlusPrototype()
    a0.setup(spec)
    a1p.setup(spec)

    assert a0.state is not None and a1p.state is not None
    assert compute_v01a2_compat_hash(a0.state) == _compute_v01a2_compatible_hash(a1p.state)

    for _ in range(1000):
        r0 = a0.step()
        r1 = a1p.step()
        assert r0.n_alive == r1.n_alive
        assert r0.births == r1.births
        assert r0.deaths_starvation == r1.deaths_starvation
        assert r0.deaths_age == r1.deaths_age
        assert r0.act_forage == r1.act_forage
        assert r0.act_move == r1.act_move
        assert r0.act_reproduce == r1.act_reproduce
        assert r0.act_rest == r1.act_rest

    # Full canonical v0.1a.2 SHA-256 hash comparison (all arrays, free_slots, PRNG, ledgers)
    assert compute_v01a2_compat_hash(a0.state) == _compute_v01a2_compatible_hash(a1p.state)
    # Also verify O(1) lineage_counts matches np.unique exactly!
    expected_lin = int(np.unique(a0.state.lineage_id[a0.state.alive]).size) if a0.state.n_alive > 0 else 0
    assert a1p.state.active_lineages == expected_lin
