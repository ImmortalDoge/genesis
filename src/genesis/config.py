"""Configuration dataclasses, validation, YAML loading, and canonical hashing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class MapConfig:
    width: int = 64
    height: int = 64
    preset: str = "two_oases"
    map_seed: int = 42


@dataclass
class SeasonConfig:
    amplitude: float = 0.75
    period: int = 100
    s_min: float = 0.1
    epsilon: float = 0.05


@dataclass
class GeneticsConfig:
    m0: float = 0.25
    c_v: float = 0.01
    c_s: float = 0.0015
    conv_eff: float = 1.0
    rest_discount: float = 0.6
    p_mut: float = 0.1
    sigma_mut: float = 0.05
    init_mean: float = 0.5
    init_std: float = 0.15
    e_max_min: float = 10.0
    e_max_span: float = 40.0
    r_min: float = 1.0
    r_span: float = 4.0
    move_base_max: float = 1.6
    move_base_span: float = 1.1
    harvest_max: float = 3.2
    harvest_span: float = 1.8


@dataclass
class LifecycleConfig:
    maturity_age: int = 20
    senescence_age: int = 80
    hard_max_age: int = 150
    gompertz_b: float = 0.005
    gompertz_gamma: float = 0.08
    e_repro_threshold: float = 9.0
    phi_child: float = 0.4
    e_overhead: float = 3.0
    metabolism_enabled: bool = True


@dataclass
class DecisionConfig:
    h_plan: int = 20
    k_patch: float = 0.15
    e_ref: float = 30.0
    w_f: float = 1.0
    w_m: float = 1.0
    w_r: float = 1.0
    w_rest: float = 0.02
    w_crowd: float = 0.05
    w_dist: float = 1.0
    margin: float = 0.01
    u_explore_max: float = 0.12
    p_straight: float = 0.70
    lambda_mem: float = 0.02
    f_mem_min: float = 1.0


@dataclass
class PopulationConfig:
    initial_count: int = 200
    init_energy_frac: float = 0.6
    init_max_age: int = 60
    pool_capacity: int = 20_000


@dataclass
class EventSpec:
    id: str
    type: str  # "drought" | "blight"
    start_tick: int
    duration: int
    region: dict[str, Any]
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class SimConfig:
    sim_seed: int = 0
    horizon: int = 1000
    activation_order: str = "random"  # "random" | "id"
    r_multiplier: float = 1.0
    chronicle_window: int = 20
    chronicle_drop_frac: float = 0.30
    tracked_agent_ids: list[int] = field(default_factory=list)
    map: MapConfig = field(default_factory=MapConfig)
    season: SeasonConfig = field(default_factory=SeasonConfig)
    genetics: GeneticsConfig = field(default_factory=GeneticsConfig)
    lifecycle: LifecycleConfig = field(default_factory=LifecycleConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    population: PopulationConfig = field(default_factory=PopulationConfig)
    events: list[EventSpec] = field(default_factory=list)

    def validate(self) -> None:
        """Validate all parameter invariants before running any simulation."""
        if self.map.width <= 0 or self.map.height <= 0:
            raise ValueError("Map dimensions must be positive.")
        if self.map.preset not in ("uniform_control", "two_oases", "north_south_gradient"):
            raise ValueError(f"Unknown map preset: {self.map.preset!r}")

        if self.season.period < 1:
            raise ValueError("season.period must be >= 1.")
        if self.season.s_min <= 0.0 or self.season.s_min > 1.0:
            raise ValueError("season.s_min must be in (0, 1].")
        if self.season.amplitude < 0.0:
            raise ValueError("season.amplitude must be >= 0.")
        if self.season.epsilon <= 0.0:
            raise ValueError("season.epsilon must be > 0.")

        g = self.genetics
        if g.m0 < 0.0 or g.c_v < 0.0 or g.c_s < 0.0:
            raise ValueError("Metabolic constants must be non-negative.")
        if not (0.0 < g.conv_eff <= 1.0):
            raise ValueError("genetics.conv_eff must be in (0, 1].")
        if not (0.0 <= g.rest_discount <= 1.0):
            raise ValueError("genetics.rest_discount must be in [0, 1].")
        if not (0.0 <= g.p_mut <= 1.0):
            raise ValueError("genetics.p_mut must be in [0, 1].")
        if g.sigma_mut < 0.0:
            raise ValueError("genetics.sigma_mut must be >= 0.")
        if g.e_max_min <= 0.0 or g.e_max_span < 0.0:
            raise ValueError("Invalid e_max range.")

        lc = self.lifecycle
        if not (0 <= lc.maturity_age < lc.senescence_age < lc.hard_max_age):
            raise ValueError("Must satisfy 0 <= maturity_age < senescence_age < hard_max_age.")
        if not (0.0 < lc.e_repro_threshold <= g.e_max_min):
            raise ValueError(
                f"lifecycle.e_repro_threshold ({lc.e_repro_threshold}) must be in (0, e_max_min={g.e_max_min}]."
            )
        if not (0.0 < lc.phi_child < 1.0):
            raise ValueError("lifecycle.phi_child must be in (0, 1).")
        if lc.e_overhead < 0.0:
            raise ValueError("lifecycle.e_overhead must be >= 0.")
        # Critical parent-energy safety guard (v0.1a.1 absolute threshold):
        if lc.e_repro_threshold <= lc.e_overhead + 1.0:
            raise ValueError(
                f"Config guard failed: e_repro_threshold ({lc.e_repro_threshold:.2f}) "
                f"must be > e_overhead + 1.0 ({lc.e_overhead + 1.0:.2f})."
            )

        dec = self.decision
        if dec.h_plan < 1:
            raise ValueError("decision.h_plan must be >= 1.")
        if dec.e_ref <= 0.0:
            raise ValueError("decision.e_ref must be > 0.")
        if not (0.0 <= dec.p_straight <= 1.0):
            raise ValueError("decision.p_straight must be in [0, 1].")
        if dec.lambda_mem < 0.0 or dec.f_mem_min < 0.0:
            raise ValueError("Memory parameters must be non-negative.")

        pop = self.population
        if pop.pool_capacity < 1:
            raise ValueError("population.pool_capacity must be >= 1.")
        if pop.initial_count < 0 or pop.initial_count > pop.pool_capacity:
            raise ValueError("population.initial_count must be in [0, pool_capacity].")
        if not (0.0 < pop.init_energy_frac <= 1.0):
            raise ValueError("population.init_energy_frac must be in (0, 1].")
        if pop.init_max_age < 0 or pop.init_max_age >= lc.hard_max_age:
            raise ValueError("population.init_max_age must be in [0, hard_max_age).")

        if self.activation_order not in ("random", "id"):
            raise ValueError(f"Unknown activation_order: {self.activation_order!r}")
        if self.r_multiplier < 0.0:
            raise ValueError("r_multiplier must be >= 0.")
        if self.horizon < 0:
            raise ValueError("horizon must be >= 0.")

        for ev in self.events:
            if ev.type not in ("drought", "blight"):
                raise ValueError(f"Unsupported v0.1a event type: {ev.type!r}")
            if ev.start_tick < 0:
                raise ValueError(f"Event {ev.id!r} start_tick must be >= 0.")
            if ev.type == "drought" and ev.duration < 1:
                raise ValueError(f"Drought event {ev.id!r} duration must be >= 1.")
            if ev.type == "blight":
                frac = float(ev.params.get("destroy_fraction", 0.5))
                if not (0.0 <= frac <= 1.0):
                    raise ValueError(f"Blight event {ev.id!r} destroy_fraction must be in [0, 1].")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash_sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimConfig:
        d = dict(data)
        map_cfg = MapConfig(**d.pop("map", {}))
        season_cfg = SeasonConfig(**d.pop("season", {}))
        gen_cfg = GeneticsConfig(**d.pop("genetics", {}))
        lc_cfg = LifecycleConfig(**d.pop("lifecycle", {}))
        dec_cfg = DecisionConfig(**d.pop("decision", {}))
        pop_cfg = PopulationConfig(**d.pop("population", {}))
        events = [EventSpec(**ev) for ev in d.pop("events", [])]
        cfg = cls(
            **d,
            map=map_cfg,
            season=season_cfg,
            genetics=gen_cfg,
            lifecycle=lc_cfg,
            decision=dec_cfg,
            population=pop_cfg,
            events=events,
        )
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> SimConfig:
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

    def to_yaml(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False, allow_unicode=True)
