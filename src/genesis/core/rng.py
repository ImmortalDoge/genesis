"""Deterministic PRNG (ENG-08): 5 xoshiro256** global streams + stateless per-agent SplitMix64."""

from __future__ import annotations

import math

import numba as nb
import numpy as np

# 5 global xoshiro256** streams initialized via SeedSequence(sim_seed).spawn(5)
RNG_ENV = 0
RNG_EVENTS = 1
RNG_ORDER = 2
RNG_SPAWN = 3
RNG_AUX = 4
NUM_RNG_STREAMS = 5

# Disjoint purpose codes for stateless counter-based SplitMix64(sim_seed, tick, agent_id, purpose)
PURPOSE_GOMPERTZ = np.uint64(1)
PURPOSE_LOAD_MORT = np.uint64(2)
PURPOSE_EXT_MORT = np.uint64(3)  # ADR-0003 §3.5: extension mortality hazard in Phase 3
PURPOSE_FIRST_STEP_TIE = np.uint64(10)
PURPOSE_EXPLORE_HEADING = np.uint64(20)
PURPOSE_EXPLORE_FALLBACK = np.uint64(21)
PURPOSE_BIRTH_CELL = np.uint64(30)
PURPOSE_INIT_AGE = np.uint64(30)  # tick == 0 only (disjoint by tick from birth cell at tick > 0)
PURPOSE_SEX = np.uint64(31)
PURPOSE_HEADING = np.uint64(32)
PURPOSE_TEMP_A = np.uint64(33)
PURPOSE_TEMP_B = np.uint64(34)
PURPOSE_RECOMB_A = np.uint64(35)
PURPOSE_RECOMB_B = np.uint64(36)
PURPOSE_GENE_BASE = np.uint64(40)  # 40..67: 40+4*k crossover, 41+4*k mut trigger, 42..43+4*k Box-Muller
PURPOSE_MATE_CHOICE = np.uint64(80)
PURPOSE_SHARE_TIE = np.uint64(81)
PURPOSE_TARGET_TIE_BASE = np.uint64(100_000)
PURPOSE_POISSON_A_BASE = np.uint64(200_000)
PURPOSE_POISSON_B_BASE = np.uint64(250_000)
PURPOSE_MUTBIT_A_BASE = np.uint64(300_000)
PURPOSE_MUTBIT_B_BASE = np.uint64(350_000)
PURPOSE_INIT_LOAD_BASE = np.uint64(400_000)

# ADR-0003 §3.5: disjoint purpose partitioning [0..999_999] core, [ext_id * 1_000_000 ..) extensions
PURPOSE_CORE_MAX = np.uint64(999_999)
PURPOSE_EXT_STRIDE = np.uint64(1_000_000)
_EXT_GLOBAL_DOMAIN = np.uint64(0xE7E05A17B3C9412D)

_TWO_TO_NEG53 = 1.0 / 9007199254740992.0  # 2^-53
_TWO_PI = 2.0 * math.pi


def init_rng_streams(sim_seed: int) -> np.ndarray:
    """Initialize 5 independent xoshiro256** streams via SeedSequence.spawn(5)."""
    if int(sim_seed) < 0:
        raise ValueError(f"sim_seed must be >= 0, got {sim_seed!r}.")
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
    if len(raw) != NUM_RNG_STREAMS:
        raise ValueError(f"Expected {NUM_RNG_STREAMS} RNG streams, got {len(raw)}.")
    states = np.empty((NUM_RNG_STREAMS, 4), dtype=np.uint64)
    for i in range(NUM_RNG_STREAMS):
        for j in range(4):
            states[i, j] = np.uint64(int(raw[i][j]))
    return states


@nb.njit(fastmath=False, parallel=False, cache=True)
def splitmix64(x: np.uint64) -> np.uint64:
    """Stateless 64-bit SplitMix64 finalizer."""
    z = x + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@nb.njit(fastmath=False, parallel=False, cache=True)
def agent_u64(
    sim_seed: np.uint64,
    tick: np.uint64,
    agent_id: np.uint64,
    purpose: np.uint64,
) -> np.uint64:
    """Stateless counter-based uint64 PRNG keyed by (sim_seed, tick, agent_id, purpose)."""
    h = splitmix64(sim_seed ^ (tick * np.uint64(0xD1B54A32D192ED03)))
    h = splitmix64(h ^ (agent_id * np.uint64(0x94D049BB133111EB)))
    return splitmix64(h ^ (purpose * np.uint64(0xBF58476D1CE4E5B9)))


@nb.njit(fastmath=False, parallel=False, cache=True)
def agent_uniform(
    sim_seed: np.uint64,
    tick: np.uint64,
    agent_id: np.uint64,
    purpose: np.uint64,
) -> float:
    """Stateless uniform float64 in [0.0, 1.0) with 53-bit precision."""
    u = agent_u64(sim_seed, tick, agent_id, purpose)
    return np.float64(u >> np.uint64(11)) * _TWO_TO_NEG53


@nb.njit(fastmath=False, parallel=False, cache=True)
def agent_normal(
    sim_seed: np.uint64,
    tick: np.uint64,
    agent_id: np.uint64,
    purpose_a: np.uint64,
    purpose_b: np.uint64,
) -> float:
    """Stateless standard normal N(0, 1) via Box-Muller using two distinct purpose codes."""
    u1 = agent_uniform(sim_seed, tick, agent_id, purpose_a)
    if u1 < 1e-300:
        u1 = 1e-300
    u2 = agent_uniform(sim_seed, tick, agent_id, purpose_b)
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(_TWO_PI * u2)


@nb.njit(fastmath=False, parallel=False, cache=True)
def ext_purpose_base(ext_id: np.uint64) -> np.uint64:
    """Return disjoint SplitMix64 purpose base `ext_id * 1_000_000` for extension `ext_id >= 1`."""
    return ext_id * PURPOSE_EXT_STRIDE


@nb.njit(fastmath=False, parallel=False, cache=True)
def ext_global_u64(
    sim_seed: np.uint64,
    tick: np.uint64,
    ext_id: np.uint64,
    draw_index: np.uint64,
) -> np.uint64:
    """Stateless global uint64 PRNG for extensions with explicit domain separation (ADR-0003 §3.5)."""
    h = splitmix64(sim_seed ^ _EXT_GLOBAL_DOMAIN ^ (tick * np.uint64(0xD1B54A32D192ED03)))
    h = splitmix64(h ^ (ext_id * np.uint64(0x94D049BB133111EB)))
    return splitmix64(h ^ (draw_index * np.uint64(0xBF58476D1CE4E5B9)))


@nb.njit(fastmath=False, parallel=False, cache=True)
def ext_global_uniform(
    sim_seed: np.uint64,
    tick: np.uint64,
    ext_id: np.uint64,
    draw_index: np.uint64,
) -> float:
    """Stateless global uniform float64 in [0.0, 1.0) with 53-bit precision for extensions."""
    u = ext_global_u64(sim_seed, tick, ext_id, draw_index)
    return np.float64(u >> np.uint64(11)) * _TWO_TO_NEG53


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
