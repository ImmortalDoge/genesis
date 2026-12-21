"""Epoch-agnostic deterministic PRNG primitives (SeedSequence stream spawning & SplitMix64)."""

from __future__ import annotations

import numpy as np

_MASK64 = (1 << 64) - 1


def splitmix64_u64(x: int) -> int:
    """Stateless 64-bit SplitMix64 finalizer (bit-identical to Epoch 1 @njit splitmix64)."""
    z = (int(x) + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def spawn_xoshiro_streams(sim_seed: int, n_streams: int) -> np.ndarray:
    """Initialize `n_streams` independent 4xuint64 xoshiro256** states via SeedSequence.spawn."""
    if int(sim_seed) < 0:
        raise ValueError(f"sim_seed must be >= 0, got {sim_seed!r}.")
    if int(n_streams) < 1:
        raise ValueError(f"n_streams must be >= 1, got {n_streams!r}.")
    root = np.random.SeedSequence(int(sim_seed))
    children = root.spawn(int(n_streams))
    states = np.empty((int(n_streams), 4), dtype=np.uint64)
    for i, child in enumerate(children):
        s = child.generate_state(4, dtype=np.uint64)
        if not np.any(s):
            s[0] = np.uint64(1)
        states[i] = s
    return states


def spawn_numpy_rngs(seed: int, n_streams: int) -> list[np.random.Generator]:
    """Spawn `n_streams` independent NumPy `Generator` instances from a root seed."""
    if int(seed) < 0:
        raise ValueError(f"seed must be >= 0, got {seed!r}.")
    if int(n_streams) < 1:
        raise ValueError(f"n_streams must be >= 1, got {n_streams!r}.")
    root = np.random.SeedSequence(int(seed))
    return [np.random.default_rng(child) for child in root.spawn(int(n_streams))]


def rng_states_to_json_strings(states: np.ndarray) -> list[list[str]]:
    """Serialize `(n_streams, 4)` uint64 RNG states as decimal strings (safe beyond 2^53 in JSON)."""
    n_streams = int(states.shape[0])
    return [[str(int(states[i, j])) for j in range(4)] for i in range(n_streams)]


def rng_states_from_json_strings(
    raw: list[list[str]],
    *,
    expected_streams: int | None = None,
) -> np.ndarray:
    """Deserialize `(n_streams, 4)` uint64 RNG states from decimal strings."""
    if expected_streams is not None and len(raw) != expected_streams:
        raise ValueError(f"Expected {expected_streams} RNG streams, got {len(raw)}.")
    n_streams = len(raw)
    states = np.empty((n_streams, 4), dtype=np.uint64)
    for i in range(n_streams):
        if len(raw[i]) != 4:
            raise ValueError(f"Expected 4 uint64 words for RNG stream {i}, got {len(raw[i])}.")
        for j in range(4):
            states[i, j] = np.uint64(int(raw[i][j]))
    return states
