"""Tests for determinism, xoshiro256** round-trip, and reflect_01."""

from __future__ import annotations

import numpy as np

from genesis.config import SimConfig
from genesis.core.engine import run
from genesis.core.genetics import reflect_01
from genesis.core.rng import (
    RNG_SPAWN,
    init_rng_streams,
    rng_next_u64,
    rng_states_from_json_strings,
    rng_states_to_json_strings,
)
from genesis.core.state import compute_state_hash, create_initial_state


def test_xoshiro_json_roundtrip_and_stream_independence():
    st = init_rng_streams(123456789)
    # Advance stream 3 (RNG_SPAWN)
    draws_before = [int(rng_next_u64(st, RNG_SPAWN)) for _ in range(10)]
    encoded = rng_states_to_json_strings(st)
    decoded = rng_states_from_json_strings(encoded)
    assert np.array_equal(st, decoded)

    # Next draws must match identically
    next_a = [int(rng_next_u64(st, RNG_SPAWN)) for _ in range(20)]
    next_b = [int(rng_next_u64(decoded, RNG_SPAWN)) for _ in range(20)]
    assert next_a == next_b
    assert draws_before != next_a


def test_reflect_01_bounds():
    for val in (-2.7, -1.2, -0.05, 0.0, 0.5, 1.0, 1.05, 2.3, 3.8):
        r = float(reflect_01(val))
        assert 0.0 <= r <= 1.0
    assert np.isclose(float(reflect_01(-0.1)), 0.1)
    assert np.isclose(float(reflect_01(1.1)), 0.9)


def test_bitwise_determinism_same_environment():
    cfg1 = SimConfig(sim_seed=777, horizon=200)
    cfg2 = SimConfig(sim_seed=777, horizon=200)

    s1 = create_initial_state(cfg1)
    s2 = create_initial_state(cfg2)
    assert compute_state_hash(s1) == compute_state_hash(s2)

    run(s1, 200)
    run(s2, 200)
    assert compute_state_hash(s1) == compute_state_hash(s2)

    # Different seed produces different hash
    cfg3 = SimConfig(sim_seed=778, horizon=200)
    s3 = create_initial_state(cfg3)
    run(s3, 200)
    assert compute_state_hash(s1) != compute_state_hash(s3)
