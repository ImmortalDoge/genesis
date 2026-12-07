"""Deterministic xoshiro256** PRNG streams compatible with Numba @njit."""

from __future__ import annotations

import math

import numba as nb
import numpy as np

RNG_ENV = 0
RNG_EVENTS = 1
RNG_ORDER = 2
RNG_AGENTS = 3
NUM_RNG_STREAMS = 4

_TWO_TO_NEG53 = 1.0 / 9007199254740992.0  # 2^-53
_TWO_PI = 2.0 * math.pi


def init_rng_streams(sim_seed: int) -> np.ndarray:
    """Initialize 4 independent xoshiro256** streams via SeedSequence.spawn(4)."""
    root = np.random.SeedSequence(int(sim_seed))
    children = root.spawn(NUM_RNG_STREAMS)
    states = np.empty((NUM_RNG_STREAMS, 4), dtype=np.uint64)
    for i, child in enumerate(children):
        s = child.generate_state(4, dtype=np.uint64)
        # Guard against impossible all-zero xoshiro state
        if not np.any(s):
            s[0] = np.uint64(1)
        states[i] = s
    return states


def rng_states_to_json_strings(states: np.ndarray) -> list[list[str]]:
    """Serialize uint64 RNG states as decimal strings (safe beyond 2^53 in JSON)."""
    return [[str(int(states[i, j])) for j in range(4)] for i in range(NUM_RNG_STREAMS)]


def rng_states_from_json_strings(raw: list[list[str]]) -> np.ndarray:
    """Deserialize uint64 RNG states from decimal strings."""
    states = np.empty((NUM_RNG_STREAMS, 4), dtype=np.uint64)
    for i in range(NUM_RNG_STREAMS):
        for j in range(4):
            states[i, j] = np.uint64(int(raw[i][j]))
    return states


@nb.njit(fastmath=False, parallel=False, cache=True)
def _rotl64(x: np.uint64, k: np.uint64) -> np.uint64:
    return (x << k) | (x >> (np.uint64(64) - k))


@nb.njit(fastmath=False, parallel=False, cache=True)
def rng_next_u64(states: np.ndarray, stream: int) -> np.uint64:
    """Advance xoshiro256** stream and return next uint64."""
    s0 = states[stream, 0]
    s1 = states[stream, 1]
    s2 = states[stream, 2]
    s3 = states[stream, 3]

    result = _rotl64(s1 * np.uint64(5), np.uint64(7)) * np.uint64(9)
    t = s1 << np.uint64(17)

    s2 ^= s0
    s3 ^= s1
    s1 ^= s2
    s0 ^= s3
    s2 ^= t
    s3 = _rotl64(s3, np.uint64(45))

    states[stream, 0] = s0
    states[stream, 1] = s1
    states[stream, 2] = s2
    states[stream, 3] = s3
    return result


@nb.njit(fastmath=False, parallel=False, cache=True)
def rng_uniform(states: np.ndarray, stream: int) -> float:
    """Return uniform float64 in [0.0, 1.0) with 53-bit precision."""
    u = rng_next_u64(states, stream)
    return np.float64(u >> np.uint64(11)) * _TWO_TO_NEG53


@nb.njit(fastmath=False, parallel=False, cache=True)
def rng_randint(states: np.ndarray, stream: int, low: int, high: int) -> int:
    """Unbiased integer in [low, high) using rejection sampling."""
    span = np.uint64(high - low)
    if span <= np.uint64(1):
        return low
    limit = (np.uint64(0xFFFFFFFFFFFFFFFF) // span) * span
    while True:
        r = rng_next_u64(states, stream)
        if r < limit:
            return low + int(r % span)


@nb.njit(fastmath=False, parallel=False, cache=True)
def rng_normal(states: np.ndarray, stream: int) -> float:
    """Standard normal N(0, 1) via stateless Box-Muller transform."""
    u1 = rng_uniform(states, stream)
    if u1 < 1e-300:
        u1 = 1e-300
    u2 = rng_uniform(states, stream)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(_TWO_PI * u2)


@nb.njit(fastmath=False, parallel=False, cache=True)
def rng_shuffle_int32(states: np.ndarray, stream: int, arr: np.ndarray, n: int) -> None:
    """In-place Fisher-Yates shuffle of arr[:n]."""
    for i in range(n - 1, 0, -1):
        j = rng_randint(states, stream, 0, i + 1)
        tmp = arr[i]
        arr[i] = arr[j]
        arr[j] = tmp
