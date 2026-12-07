"""Shared scenario specification, common interface, and invariant checks for Genesis prototypes."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from genesis.config import MapConfig, PopulationConfig, SimConfig


@dataclass(frozen=True)
class ScenarioSpec:
    """Canonical benchmark and correctness scenario matching Genesis Epoch 1 v0.1a.2."""

    sim_seed: int = 42
    map_seed: int = 42
    width: int = 64
    height: int = 64
    preset: str = "two_oases"
    initial_count: int = 100
    pool_capacity: int = 20_000
    activation_order: str = "random"  # "random" | "id"
    collect_stats: bool = True
    metabolism_enabled: bool = True

    def to_sim_config(self, horizon: int = 1000) -> SimConfig:
        cap = max(self.pool_capacity, self.initial_count * 2 + 1024)
        cfg = SimConfig(
            sim_seed=self.sim_seed,
            horizon=horizon,
            activation_order=self.activation_order,
            map=MapConfig(
                width=self.width,
                height=self.height,
                preset=self.preset,
                map_seed=self.map_seed,
            ),
            population=PopulationConfig(
                initial_count=self.initial_count,
                pool_capacity=cap,
            ),
        )
        cfg.lifecycle.metabolism_enabled = self.metabolism_enabled
        cfg.validate()
        return cfg


# Constant-density scaling table (~0.061-0.0625 agents/cell for N >= 1,000, matching two_oases equilibrium)
POPULATION_SCALES: dict[int, tuple[int, int]] = {
    100: (64, 64),          # 4,096 cells
    1_000: (128, 128),      # 16,384 cells (density = 0.0610)
    10_000: (400, 400),     # 160,000 cells (density = 0.0625)
    100_000: (1280, 1280),  # 1,638,400 cells (density = 0.0610)
    1_000_000: (4000, 4000),  # 16,000,000 cells (density = 0.0625)
}


def make_scaled_spec(
    n_agents: int,
    sim_seed: int = 42,
    collect_stats: bool = True,
    activation_order: str = "random",
) -> ScenarioSpec:
    w, h = POPULATION_SCALES[n_agents]
    cap = max(20_000, int(n_agents * 2.2))
    return ScenarioSpec(
        sim_seed=sim_seed,
        map_seed=42,
        width=w,
        height=h,
        preset="two_oases",
        initial_count=n_agents,
        pool_capacity=cap,
        activation_order=activation_order,
        collect_stats=collect_stats,
        metabolism_enabled=True,
    )


@dataclass
class TickReport:
    tick: int
    n_alive: int
    births: int
    deaths_starvation: int
    deaths_age: int
    act_forage: int
    act_move: int
    act_reproduce: int
    act_rest: int
    total_food: float
    total_energy: float
    # Ledger deltas
    regen: float
    harvested: float
    cap_clip_loss: float
    shock_loss: float
    harvested_energy: float
    assimilation_loss: float
    metabolism_burn: float
    move_burn: float
    repro_overhead: float
    death_loss: float
    # Optional extended statistics (computed when collect_stats=True)
    mean_age: float = 0.0
    mean_generation: float = 0.0
    active_lineages: int = 0
    mean_genes: tuple[float, ...] = ()
    std_genes: tuple[float, ...] = ()


class SimulationPrototype(ABC):
    """Unified contract for all architectural prototypes under evaluation."""

    name: str
    variant_code: str

    @abstractmethod
    def setup(self, spec: ScenarioSpec) -> None:
        """Initialize tick-0 world and population from `spec`."""

    @abstractmethod
    def step(self) -> TickReport:
        """Advance simulation by 1 tick and return TickReport."""

    @abstractmethod
    def save_checkpoint(self, directory: Path) -> int:
        """Persist complete simulation state into `directory`; return total bytes written."""

    @abstractmethod
    def load_checkpoint(self, directory: Path) -> None:
        """Restore complete simulation state from `directory`."""

    @abstractmethod
    def state_digest(self) -> str:
        """Return canonical SHA-256 digest of full simulation state."""

    @abstractmethod
    def total_food_and_energy(self) -> tuple[float, float]:
        """Return current (total_food, total_alive_energy) for ledger closure checks."""

    @abstractmethod
    def check_domain_invariants(self) -> dict[str, Any]:
        """Verify strict domain bounds (non-negative food/energy, E <= E_max, density <= max_density, genes in [0,1])."""


def verify_ledger_step(
    prev_food: float,
    prev_energy: float,
    curr_food: float,
    curr_energy: float,
    rep: TickReport,
    rtol: float = 1e-10,
    atol: float = 1e-7,
) -> tuple[bool, bool, str]:
    """Verify closed FoodLedger and EnergyLedger identities across a single tick."""
    expected_df = rep.regen - rep.harvested - rep.cap_clip_loss - rep.shock_loss
    actual_df = curr_food - prev_food
    food_ok = bool(np.isclose(actual_df, expected_df, rtol=rtol, atol=atol))

    expected_de = (
        rep.harvested_energy
        - rep.metabolism_burn
        - rep.move_burn
        - rep.repro_overhead
        - rep.death_loss
    )
    actual_de = curr_energy - prev_energy
    energy_ok = bool(np.isclose(actual_de, expected_de, rtol=rtol, atol=atol))
    conv_ok = bool(
        np.isclose(rep.harvested_energy + rep.assimilation_loss, rep.harvested, rtol=rtol, atol=atol)
    )

    msg = ""
    if not (food_ok and energy_ok and conv_ok):
        msg = (
            f"tick={rep.tick}: df={actual_df:.9f} vs {expected_df:.9f} (ok={food_ok}); "
            f"de={actual_de:.9f} vs {expected_de:.9f} (ok={energy_ok}); conv_ok={conv_ok}"
        )
    return food_ok, (energy_ok and conv_ok), msg
