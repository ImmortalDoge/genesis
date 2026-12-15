"""Configuration dataclasses, two-tier YAML loading (basic/advanced), strict validation, and hashing."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

VALID_PRESETS = ("uniform_control", "two_oases", "north_south_gradient")
VALID_MAP_MODES = ("preset", "procedural", "hybrid")
VALID_WIND_DIRS = ("west", "east", "north", "south")
VALID_WORLD_ARCHETYPES = ("natural", "isolated_island")
VALID_SPAWN_MODES = ("multi_focus", "clustered", "dispersed")
VALID_CLIMATE_MODES = ("tpc_moisture", "tpc", "uniform_asymmetric")
VALID_EVENT_TYPES = ("drought", "blight", "climate_shift", "migration")
VALID_CLIMATE_PROFILES = ("temperate", "arid", "cold", "lush")
VALID_QUICK_SHOCKS = (
    "none",
    "drought_global",
    "drought_local",
    "blight",
    "warming",
    "cooling",
    "aridification",
)
VALID_BIOME_NAMES = (
    "barrier",
    "arid",
    "highlands",
    "plains",
    "forest_fertile",
    "river_oasis",
    "water",
)
VALID_BIOME_OVERRIDE_KEYS = frozenset(
    {"k_base", "r_base", "max_density", "move_cost_mult", "passable"}
)
VALID_GEOMETRY_MODES = ("octile_sqrt2", "chebyshev_legacy")
VALID_REPRO_MODES = ("sexual", "asexual")
VALID_MATE_CHOICE_MODES = ("random", "avoid_close_kin")
VALID_INBREEDING_EFFECT_MODES = ("recessive_load", "pedigree_ibd", "off")
VALID_AGING_MODES = ("three_phase", "gompertz_1phase")
VALID_BIOLOGY_PRESETS = ("v02_full", "v02_sexual_only", "v02_asexual_clean")


def _check_unknown_keys(data: dict[str, Any], allowed: set[str] | frozenset[str], ctx: str) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping for {ctx}, got {type(data).__name__}.")
    unknown = sorted(set(data.keys()) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown configuration key(s) in {ctx}: {unknown}")


def _dataclass_field_names(cls: type[Any]) -> frozenset[str]:
    return frozenset(f.name for f in fields(cls))


def _validate_region_spec(region: Any, ctx: str) -> None:
    if not isinstance(region, dict):
        raise ValueError(f"{ctx} must be a mapping.")
    rkind = region.get("kind", "all")
    if rkind == "all":
        _check_unknown_keys(region, {"kind"}, ctx)
    elif rkind == "circle":
        _check_unknown_keys(region, {"kind", "cx", "cy", "radius"}, ctx)
        for req in ("cx", "cy", "radius"):
            if req not in region:
                raise ValueError(f"{ctx} circle region missing required key {req!r}.")
        if float(region["radius"]) < 0.0:
            raise ValueError(f"{ctx} circle region radius must be >= 0.")
    elif rkind == "rect":
        _check_unknown_keys(region, {"kind", "x0", "x1", "y0", "y1"}, ctx)
        for req in ("x0", "x1", "y0", "y1"):
            if req not in region:
                raise ValueError(f"{ctx} rect region missing required key {req!r}.")
    elif rkind == "component":
        _check_unknown_keys(region, {"kind", "target"}, ctx)
        if "target" not in region:
            raise ValueError(f"{ctx} component region missing required key 'target'.")
        target = region["target"]
        if isinstance(target, bool):
            raise ValueError(f"{ctx} component target cannot be bool.")
        if isinstance(target, str):
            if target not in ("mainland", "island"):
                raise ValueError(
                    f"{ctx} component target string must be 'mainland' or 'island', got {target!r}."
                )
        elif isinstance(target, int):
            if target < 1:
                raise ValueError(f"{ctx} component target integer must be >= 1, got {target!r}.")
        else:
            raise ValueError(
                f"{ctx} component target must be 'mainland', 'island', or int >= 1, got {type(target).__name__}."
            )
    else:
        raise ValueError(
            f"{ctx} unsupported region kind: {rkind!r}; expected 'all', 'circle', 'rect', or 'component'."
        )


@dataclass
class ProceduralMapConfig:
    octaves: int = 4
    base_scale: float = 24.0
    persistence: float = 0.50
    lacunarity: float = 2.0
    warp_strength: float = 0.25
    elevation_exponent: float = 1.15
    quantile_elevation: bool = True
    world_archetype: str = "natural"  # "natural" | "isolated_island"
    t_north: float = 6.0
    t_south: float = 26.0
    lapse_rate: float = 18.0
    e_ref: float = 0.35
    temp_noise_std: float = 1.5
    wind_dir: str = "west"  # "west" | "east" | "north" | "south"
    base_moisture: float = 0.65
    orographic_gain: float = 2.2
    moisture_recovery: float = 0.06
    moisture_noise_weight: float = 0.22
    evap_coeff: float = 0.015
    river_quantile: float = 0.955
    river_moisture_gain: float = 0.45
    river_moisture_sigma: float = 3.0
    r_oasis: float = 1.5
    t_oasis_min: float = 2.0
    e_sea: float = 0.12
    e_highlands: float = 0.72
    e_barrier: float = 0.88
    m_arid: float = 0.33
    m_forest: float = 0.62
    t_cold_highlands: float = 4.0
    t_forest_min: float = 7.0
    t_forest_max: float = 27.0
    min_passable_frac: float = 0.55
    spawn_mode: str = "multi_focus"  # "multi_focus" | "clustered" | "dispersed"
    spawn_foci: int = 3
    spawn_on_islands: bool = True
    min_island_cells: int = 40
    island_strait_width: int = 3

    def validate(self) -> None:
        if not (1 <= self.octaves <= 8):
            raise ValueError("map.procedural.octaves must be in [1, 8].")
        if self.base_scale <= 1.0:
            raise ValueError("map.procedural.base_scale must be > 1.0.")
        if not (0.0 < self.persistence < 1.0):
            raise ValueError("map.procedural.persistence must be in (0, 1).")
        if self.lacunarity <= 1.0:
            raise ValueError("map.procedural.lacunarity must be > 1.0.")
        if self.warp_strength < 0.0:
            raise ValueError("map.procedural.warp_strength must be >= 0.")
        if self.elevation_exponent <= 0.0:
            raise ValueError("map.procedural.elevation_exponent must be > 0.")
        if self.world_archetype not in VALID_WORLD_ARCHETYPES:
            raise ValueError(
                f"map.procedural.world_archetype must be one of {VALID_WORLD_ARCHETYPES}, got {self.world_archetype!r}."
            )
        if self.lapse_rate < 0.0:
            raise ValueError("map.procedural.lapse_rate must be >= 0.")
        if not (0.0 <= self.e_ref <= 1.0):
            raise ValueError("map.procedural.e_ref must be in [0, 1].")
        if self.temp_noise_std < 0.0:
            raise ValueError("map.procedural.temp_noise_std must be >= 0.")
        if self.wind_dir not in VALID_WIND_DIRS:
            raise ValueError(f"map.procedural.wind_dir must be one of {VALID_WIND_DIRS}, got {self.wind_dir!r}.")
        if not (0.0 <= self.base_moisture <= 1.0):
            raise ValueError("map.procedural.base_moisture must be in [0, 1].")
        if self.orographic_gain < 0.0:
            raise ValueError("map.procedural.orographic_gain must be >= 0.")
        if not (0.0 <= self.moisture_recovery <= 1.0):
            raise ValueError("map.procedural.moisture_recovery must be in [0, 1].")
        if not (0.0 <= self.moisture_noise_weight <= 1.0):
            raise ValueError("map.procedural.moisture_noise_weight must be in [0, 1].")
        if self.evap_coeff < 0.0:
            raise ValueError("map.procedural.evap_coeff must be >= 0.")
        if not (0.80 < self.river_quantile < 0.999):
            raise ValueError("map.procedural.river_quantile must be in (0.80, 0.999).")
        if self.river_moisture_gain < 0.0:
            raise ValueError("map.procedural.river_moisture_gain must be >= 0.")
        if self.river_moisture_sigma <= 0.0:
            raise ValueError("map.procedural.river_moisture_sigma must be > 0.")
        if self.r_oasis < 0.0:
            raise ValueError("map.procedural.r_oasis must be >= 0.")
        if not (0.0 <= self.e_sea < self.e_highlands < self.e_barrier <= 1.0):
            raise ValueError(
                "Must satisfy 0 <= e_sea < e_highlands < e_barrier <= 1 "
                f"(got {self.e_sea}, {self.e_highlands}, {self.e_barrier})."
            )
        if self.world_archetype == "isolated_island" and self.e_sea <= 0.0:
            raise ValueError(
                "map.procedural.e_sea must be > 0 when world_archetype='isolated_island'."
            )
        if not (0.0 < self.m_arid < self.m_forest < 1.0):
            raise ValueError(
                f"Must satisfy 0 < m_arid < m_forest < 1 (got {self.m_arid}, {self.m_forest})."
            )
        if not (self.t_forest_min < self.t_forest_max):
            raise ValueError(
                f"Must satisfy t_forest_min < t_forest_max (got {self.t_forest_min}, {self.t_forest_max})."
            )
        if not (0.0 < self.min_passable_frac <= 1.0):
            raise ValueError("map.procedural.min_passable_frac must be in (0, 1].")
        if self.spawn_mode not in VALID_SPAWN_MODES:
            raise ValueError(
                f"map.procedural.spawn_mode must be one of {VALID_SPAWN_MODES}, got {self.spawn_mode!r}."
            )
        if self.spawn_foci < 1:
            raise ValueError("map.procedural.spawn_foci must be >= 1.")
        if self.min_island_cells < 1:
            raise ValueError("map.procedural.min_island_cells must be >= 1.")
        if self.island_strait_width < 2:
            raise ValueError("map.procedural.island_strait_width must be >= 2.")


@dataclass
class MapConfig:
    width: int = 64
    height: int = 64
    mode: str = "preset"  # "preset" | "procedural" | "hybrid"
    preset: str = "two_oases"
    preset_blend: float = 0.5
    map_seed: int = 42
    procedural: ProceduralMapConfig = field(default_factory=ProceduralMapConfig)
    biome_overrides: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class ClimateConfig:
    """Spatial climate response parameters (v0.1b D-lite `tpc_moisture` by default)."""

    mode: str = "tpc_moisture"  # "tpc_moisture" | "tpc" | "uniform_asymmetric"
    t_opt: float = 18.0
    sigma_cold: float = 14.0
    sigma_warm: float = 9.0
    phi_floor: float = 0.05
    m_min: float = 0.05
    m_max: float = 1.50
    beta_w: float = 1.0
    kappa_vpd: float = 0.05
    kappa_m: float = 1.0
    alpha_r: float = 1.0
    alpha_k: float = 0.6
    k_warm: float = 0.12
    k_cold: float = 0.07

    def validate(self) -> None:
        if self.mode not in VALID_CLIMATE_MODES:
            raise ValueError(f"climate.mode must be one of {VALID_CLIMATE_MODES}, got {self.mode!r}.")
        if self.sigma_cold <= 0.0 or self.sigma_warm <= 0.0:
            raise ValueError("climate.sigma_cold and sigma_warm must be > 0.")
        if not (0.0 < self.phi_floor <= 1.0):
            raise ValueError("climate.phi_floor must be in (0, 1].")
        if not (0.0 < self.m_min <= 1.0 <= self.m_max):
            raise ValueError("climate must satisfy 0 < m_min <= 1 <= m_max.")
        if self.beta_w < 0.0 or self.kappa_vpd < 0.0 or self.kappa_m < 0.0:
            raise ValueError("climate.beta_w, kappa_vpd, and kappa_m must be >= 0.")
        if self.alpha_r < 0.0 or self.alpha_k < 0.0:
            raise ValueError("climate.alpha_r and alpha_k must be >= 0.")
        if self.k_warm < 0.0 or self.k_cold < 0.0:
            raise ValueError("climate.k_warm and k_cold must be >= 0.")


@dataclass
class SeasonConfig:
    amplitude: float = 0.75
    period: int = 100
    s_min: float = 0.1
    epsilon: float = 0.05


@dataclass
class GeometryConfig:
    """Movement & connectivity geometry (v0.2 G1 default: Square-8 + sqrt(2) Octile + no corner-cutting)."""

    mode: str = "octile_sqrt2"  # "octile_sqrt2" | "chebyshev_legacy"
    no_corner_cutting: bool = True

    def validate(self) -> None:
        if self.mode not in VALID_GEOMETRY_MODES:
            raise ValueError(
                f"geometry.mode must be one of {VALID_GEOMETRY_MODES}, got {self.mode!r}."
            )


@dataclass
class GeneticsConfig:
    m0: float = 0.25
    c_v: float = 0.01
    c_s_load: float = 0.0020
    c_s_cap: float = 0.0002
    c_soc: float = 0.005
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
    # v0.2b: pedigree IBD & 64-bit diploid recessive load
    inbreeding_effect_mode: str = "recessive_load"  # "recessive_load" | "pedigree_ibd" | "off"
    init_load_freq: float = 0.03
    mu_del: float = 0.0006
    h_dom: float = 0.04
    s_met: float = 0.12
    s_mort: float = 0.032
    ibd_kappa_f: float = 0.21
    ibd_b_lethal: float = 1.10
    ibd_max_depth: int = 5


@dataclass
class LifecycleConfig:
    maturity_age: int = 15
    senescence_age: int = 130
    hard_max_age: int = 210
    gompertz_b: float = 0.005
    gompertz_gamma: float = 0.08
    metabolism_enabled: bool = True


@dataclass
class ReproductionConfig:
    """Reproduction strategy (r vs K), non-heritable temperament, and mating policy (v0.2)."""

    mode: str = "sexual"  # "sexual" | "asexual"
    mate_choice: str = "random"  # "random" | "avoid_close_kin"
    alpha_m: float = 0.50
    e_overhead: float = 1.8
    e_repro_min: float = 5.0
    e_repro_span: float = 10.0
    repro_e_max_cap_frac: float = 0.85
    cooldown_max: int = 6
    phi_min: float = 0.40
    phi_span: float = 0.20
    temperament_std: float = 0.06
    temperament_clip: float = 0.15


@dataclass
class PheromoneConfig:
    """Spatial pheromone / proto-road layer (v0.2c)."""

    enabled: bool = True
    evap_rate: float = 0.04
    diff_rate: float = 0.12
    trail_max: float = 10.0
    q_forage: float = 0.40
    q_move: float = 0.15
    f_trail_min: float = 0.50
    w_trail: float = 0.012
    beta_trail: float = 2.0
    road_discount: float = 0.15
    k_road: float = 3.0


@dataclass
class AgingConfig:
    """3-phase aging & experience/grandmother compensator (v0.2c)."""

    mode: str = "three_phase"  # "three_phase" | "gompertz_1phase"
    post_repro_age: int = 130
    juvenile_harvest_floor: float = 0.70
    elder_harvest_floor: float = 0.70
    elder_harvest_slope: float = 0.005
    elder_met_slope: float = 0.003
    compensator_enabled: bool = True


@dataclass
class KinAltruismConfig:
    """Kin energy sharing (ACTION_SHARE) governed by Hamilton's rule (v0.2c)."""

    enabled: bool = True
    w_share: float = 2.5
    r_min: float = 0.125
    ibd_depth: int = 3
    theta_need: float = 0.35
    theta_donor: float = 0.60
    theta_donor_elder: float = 0.45
    elder_cost_discount: float = 0.40
    share_frac: float = 0.35
    eta_share: float = 0.90


@dataclass
class DecisionConfig:
    h_plan: int = 20
    k_patch: float = 0.0
    e_ref: float = 30.0
    w_f: float = 1.0
    w_m: float = 1.0
    w_r: float = 5.5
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
    pool_auto_grow: bool = False
    max_pool_capacity: int = 200_000


@dataclass
class EventSpec:
    id: str
    type: str  # "drought" | "blight" | "climate_shift"
    start_tick: int
    duration: int
    region: dict[str, Any]
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class BasicConfig:
    """User-friendly simplified tier (`tier: basic`) compiled into a full SimConfig."""

    map_seed: int = 42
    sim_seed: int = 0
    horizon: int = 1000
    mode: str = "procedural"  # "preset" | "procedural" | "hybrid"
    preset: str = "two_oases"
    preset_blend: float = 0.5
    map_size: int | list[int] = 64
    climate_profile: str = "temperate"  # "temperate" | "arid" | "cold" | "lush"
    world_archetype: str = "natural"  # "natural" | "isolated_island"
    spawn_mode: str = "multi_focus"  # "multi_focus" | "clustered" | "dispersed"
    initial_population: int = 200
    quick_shock: str = "none"
    biology_preset: str = "v02_full"  # "v02_full" | "v02_sexual_only" | "v02_asexual_clean"


_CLIMATE_PROFILE_PRESETS: dict[str, dict[str, float]] = {
    "temperate": {"t_north": 6.0, "t_south": 26.0, "base_moisture": 0.65},
    "arid": {"t_north": 14.0, "t_south": 34.0, "base_moisture": 0.40},
    "cold": {"t_north": -2.0, "t_south": 16.0, "base_moisture": 0.58},
    "lush": {"t_north": 10.0, "t_south": 24.0, "base_moisture": 0.82},
}


def compile_basic_config(raw: dict[str, Any]) -> SimConfig:
    """Compile a `tier: basic` YAML dictionary into a validated full `SimConfig`."""
    d = dict(raw)
    tier = d.pop("tier", "basic")
    if tier != "basic":
        raise ValueError(f"compile_basic_config expected tier='basic', got {tier!r}.")
    _check_unknown_keys(d, _dataclass_field_names(BasicConfig), "basic config")
    bc = BasicConfig(**d)

    if bc.climate_profile not in VALID_CLIMATE_PROFILES:
        raise ValueError(
            f"Unknown climate_profile {bc.climate_profile!r}; expected one of {VALID_CLIMATE_PROFILES}."
        )
    if bc.quick_shock not in VALID_QUICK_SHOCKS:
        raise ValueError(
            f"Unknown quick_shock {bc.quick_shock!r}; expected one of {VALID_QUICK_SHOCKS}."
        )
    if bc.biology_preset not in VALID_BIOLOGY_PRESETS:
        raise ValueError(
            f"Unknown biology_preset {bc.biology_preset!r}; expected one of {VALID_BIOLOGY_PRESETS}."
        )

    if isinstance(bc.map_size, int) and not isinstance(bc.map_size, bool):
        w = h = int(bc.map_size)
    elif isinstance(bc.map_size, (list, tuple)) and len(bc.map_size) == 2:
        w, h = int(bc.map_size[0]), int(bc.map_size[1])
    else:
        raise ValueError("map_size must be an integer N or a 2-element list [W, H].")

    prof = _CLIMATE_PROFILE_PRESETS[bc.climate_profile]
    proc_cfg = ProceduralMapConfig(
        t_north=prof["t_north"],
        t_south=prof["t_south"],
        base_moisture=prof["base_moisture"],
        world_archetype=bc.world_archetype,
        spawn_mode=bc.spawn_mode,
    )
    map_cfg = MapConfig(
        width=w,
        height=h,
        mode=bc.mode,
        preset=bc.preset,
        preset_blend=float(bc.preset_blend),
        map_seed=int(bc.map_seed),
        procedural=proc_cfg,
    )

    events: list[EventSpec] = []
    if bc.quick_shock == "drought_global":
        events.append(
            EventSpec(
                id="quick_drought_global",
                type="drought",
                start_tick=401,
                duration=150,
                region={"kind": "all"},
                params={"m_r": 0.35, "m_K": 0.60},
            )
        )
    elif bc.quick_shock == "drought_local":
        if bc.mode == "preset" and bc.preset == "two_oases":
            cx, cy = round(w * 18 / 64), round(h * 32 / 64)
        else:
            cx, cy = w // 2, h // 2
        events.append(
            EventSpec(
                id="quick_drought_local",
                type="drought",
                start_tick=401,
                duration=150,
                region={"kind": "circle", "cx": cx, "cy": cy, "radius": max(4, round(min(w, h) * 12 / 64))},
                params={"m_r": 0.30, "m_K": 0.60},
            )
        )
    elif bc.quick_shock == "blight":
        events.append(
            EventSpec(
                id="quick_blight",
                type="blight",
                start_tick=401,
                duration=1,
                region={"kind": "all"},
                params={"destroy_fraction": 0.5},
            )
        )
    elif bc.quick_shock == "warming":
        events.append(
            EventSpec(
                id="quick_warming",
                type="climate_shift",
                start_tick=401,
                duration=250,
                region={"kind": "all"},
                params={"delta_t": 6.0, "ramp_ticks": 30, "recovery_ticks": 0, "permanent": False},
            )
        )
    elif bc.quick_shock == "cooling":
        events.append(
            EventSpec(
                id="quick_cooling",
                type="climate_shift",
                start_tick=401,
                duration=250,
                region={"kind": "all"},
                params={"delta_t": -6.0, "ramp_ticks": 30, "recovery_ticks": 0, "permanent": False},
            )
        )
    elif bc.quick_shock == "aridification":
        events.append(
            EventSpec(
                id="quick_aridification",
                type="climate_shift",
                start_tick=401,
                duration=250,
                region={"kind": "all"},
                params={"delta_t": 3.0, "delta_m": -0.25, "ramp_ticks": 30, "permanent": False},
            )
        )

    gen_cfg = GeneticsConfig()
    rep_cfg = ReproductionConfig()
    phero_cfg = PheromoneConfig()
    aging_cfg = AgingConfig()
    kin_cfg = KinAltruismConfig()
    if bc.biology_preset == "v02_asexual_clean":
        rep_cfg.mode = "asexual"
        gen_cfg.inbreeding_effect_mode = "off"
        phero_cfg.enabled = False
        aging_cfg.mode = "gompertz_1phase"
        kin_cfg.enabled = False
    elif bc.biology_preset == "v02_sexual_only":
        phero_cfg.enabled = False
        aging_cfg.mode = "gompertz_1phase"
        kin_cfg.enabled = False

    cfg = SimConfig(
        sim_seed=int(bc.sim_seed),
        horizon=int(bc.horizon),
        map=map_cfg,
        genetics=gen_cfg,
        reproduction=rep_cfg,
        pheromones=phero_cfg,
        aging=aging_cfg,
        kin_altruism=kin_cfg,
        population=PopulationConfig(initial_count=int(bc.initial_population)),
        events=events,
    )
    cfg.validate()
    return cfg


@dataclass
class SimConfig:
    sim_seed: int = 0
    horizon: int = 1000
    activation_order: str = "random"  # "random" | "id"
    r_multiplier: float = 1.0
    chronicle_window: int = 20
    chronicle_drop_frac: float = 0.30
    tracked_agent_ids: list[int] = field(default_factory=list)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    map: MapConfig = field(default_factory=MapConfig)
    climate: ClimateConfig = field(default_factory=ClimateConfig)
    season: SeasonConfig = field(default_factory=SeasonConfig)
    genetics: GeneticsConfig = field(default_factory=GeneticsConfig)
    lifecycle: LifecycleConfig = field(default_factory=LifecycleConfig)
    reproduction: ReproductionConfig = field(default_factory=ReproductionConfig)
    pheromones: PheromoneConfig = field(default_factory=PheromoneConfig)
    aging: AgingConfig = field(default_factory=AgingConfig)
    kin_altruism: KinAltruismConfig = field(default_factory=KinAltruismConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    population: PopulationConfig = field(default_factory=PopulationConfig)
    events: list[EventSpec] = field(default_factory=list)
    extensions: dict[str, dict[str, Any]] = field(default_factory=dict)

    def has_active_extensions(self) -> bool:
        """Return True iff at least one configured extension has enabled=True."""
        if not self.extensions:
            return False
        for raw in self.extensions.values():
            if isinstance(raw, dict):
                raw_en = raw.get("enabled", False)
                if isinstance(raw_en, bool) and raw_en:
                    return True
        return False

    def validate(self, *, validate_extensions: bool = True) -> None:
        """Validate all parameter invariants before running any simulation."""
        if int(self.sim_seed) < 0:
            raise ValueError(f"sim_seed must be >= 0, got {self.sim_seed!r}.")
        self.geometry.validate()
        if self.map.width <= 0 or self.map.height <= 0:
            raise ValueError("Map dimensions must be positive.")
        if self.map.mode not in VALID_MAP_MODES:
            raise ValueError(f"Unknown map.mode: {self.map.mode!r}; expected one of {VALID_MAP_MODES}.")
        if self.map.preset not in VALID_PRESETS:
            raise ValueError(f"Unknown map.preset: {self.map.preset!r}")
        if not (0.0 <= self.map.preset_blend <= 1.0):
            raise ValueError("map.preset_blend must be in [0, 1].")
        self.map.procedural.validate()
        for bname, ov in self.map.biome_overrides.items():
            if bname not in VALID_BIOME_NAMES:
                raise ValueError(f"Unknown biome in map.biome_overrides: {bname!r}")
            _check_unknown_keys(ov, VALID_BIOME_OVERRIDE_KEYS, f"map.biome_overrides.{bname}")
            if "k_base" in ov and float(ov["k_base"]) < 0.0:
                raise ValueError(f"biome_overrides.{bname}.k_base must be >= 0.")
            if "r_base" in ov and float(ov["r_base"]) < 0.0:
                raise ValueError(f"biome_overrides.{bname}.r_base must be >= 0.")
            if "max_density" in ov and int(ov["max_density"]) < 0:
                raise ValueError(f"biome_overrides.{bname}.max_density must be >= 0.")
            if "move_cost_mult" in ov and float(ov["move_cost_mult"]) <= 0.0:
                raise ValueError(f"biome_overrides.{bname}.move_cost_mult must be > 0.")

        self.climate.validate()

        if self.season.period < 1:
            raise ValueError("season.period must be >= 1.")
        if self.season.s_min <= 0.0 or self.season.s_min > 1.0:
            raise ValueError("season.s_min must be in (0, 1].")
        if self.season.amplitude < 0.0:
            raise ValueError("season.amplitude must be >= 0.")
        if self.season.epsilon <= 0.0:
            raise ValueError("season.epsilon must be > 0.")

        g = self.genetics
        if g.m0 < 0.0 or g.c_v < 0.0 or g.c_s_load < 0.0 or g.c_s_cap < 0.0 or g.c_soc < 0.0:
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
        if g.inbreeding_effect_mode not in VALID_INBREEDING_EFFECT_MODES:
            raise ValueError(
                f"genetics.inbreeding_effect_mode must be one of {VALID_INBREEDING_EFFECT_MODES}, "
                f"got {g.inbreeding_effect_mode!r}."
            )
        if not (0.0 <= g.init_load_freq <= 1.0):
            raise ValueError("genetics.init_load_freq must be in [0, 1].")
        if g.mu_del < 0.0:
            raise ValueError("genetics.mu_del must be >= 0.")
        if not (0.0 <= g.h_dom <= 1.0):
            raise ValueError("genetics.h_dom must be in [0, 1].")
        if g.s_met < 0.0 or g.s_mort < 0.0 or g.ibd_kappa_f < 0.0 or g.ibd_b_lethal < 0.0:
            raise ValueError("Inbreeding/load penalty parameters must be >= 0.")
        if not (1 <= g.ibd_max_depth <= 5):
            raise ValueError("genetics.ibd_max_depth must be in [1, 5].")

        lc = self.lifecycle
        if not (0 <= lc.maturity_age < lc.senescence_age < lc.hard_max_age):
            raise ValueError("Must satisfy 0 <= maturity_age < senescence_age < hard_max_age.")

        rep = self.reproduction
        if rep.mode not in VALID_REPRO_MODES:
            raise ValueError(f"reproduction.mode must be one of {VALID_REPRO_MODES}, got {rep.mode!r}.")
        if rep.mate_choice not in VALID_MATE_CHOICE_MODES:
            raise ValueError(
                f"reproduction.mate_choice must be one of {VALID_MATE_CHOICE_MODES}, got {rep.mate_choice!r}."
            )
        if not (0.0 <= rep.alpha_m <= 1.0):
            raise ValueError("reproduction.alpha_m must be in [0, 1].")
        if rep.e_overhead < 0.0:
            raise ValueError("reproduction.e_overhead must be >= 0.")
        if rep.e_repro_min <= 0.0 or rep.e_repro_span < 0.0:
            raise ValueError("reproduction.e_repro_min must be > 0 and e_repro_span >= 0.")
        if not (0.0 < rep.repro_e_max_cap_frac <= 1.0):
            raise ValueError("reproduction.repro_e_max_cap_frac must be in (0, 1].")
        if rep.cooldown_max < 0:
            raise ValueError("reproduction.cooldown_max must be >= 0.")
        if rep.phi_min <= 0.0 or rep.phi_span < 0.0 or (rep.phi_min + rep.phi_span) >= 1.0:
            raise ValueError("reproduction must satisfy 0 < phi_min and phi_min + phi_span < 1.")
        if rep.temperament_std < 0.0 or not (0.0 <= rep.temperament_clip < 1.0):
            raise ValueError("reproduction.temperament_std must be >= 0 and temperament_clip in [0, 1).")

        # Strict energy safety guard (§2.2)
        o_max = (
            rep.e_overhead
            if rep.mode == "asexual"
            else max(rep.alpha_m, 1.0 - rep.alpha_m) * rep.e_overhead
        )
        eff_clip = rep.temperament_clip if rep.temperament_std > 0.0 else 0.0
        min_thresh = min(
            rep.repro_e_max_cap_frac * g.e_max_min,
            (1.0 - eff_clip) * rep.e_repro_min,
        )
        if min_thresh <= o_max + 1.0:
            raise ValueError(
                f"Config guard failed: min possible E_repro ({min_thresh:.2f}) "
                f"must be > O_max + 1.0 ({o_max + 1.0:.2f})."
            )

        ag = self.aging
        if ag.mode not in VALID_AGING_MODES:
            raise ValueError(f"aging.mode must be one of {VALID_AGING_MODES}, got {ag.mode!r}.")
        if ag.mode == "three_phase":
            if not (lc.maturity_age < ag.post_repro_age <= lc.senescence_age < lc.hard_max_age):
                raise ValueError(
                    "In three_phase aging mode, must satisfy "
                    "maturity_age < post_repro_age <= senescence_age < hard_max_age."
                )
        if not (0.0 < ag.juvenile_harvest_floor <= 1.0):
            raise ValueError("aging.juvenile_harvest_floor must be in (0, 1].")
        if not (0.0 < ag.elder_harvest_floor <= 1.0):
            raise ValueError("aging.elder_harvest_floor must be in (0, 1].")
        if ag.elder_harvest_slope < 0.0 or ag.elder_met_slope < 0.0:
            raise ValueError("aging slopes must be >= 0.")

        ph = self.pheromones
        if not (0.0 <= ph.evap_rate <= 1.0) or not (0.0 <= ph.diff_rate <= 1.0):
            raise ValueError("pheromones.evap_rate and diff_rate must be in [0, 1].")
        if ph.trail_max <= 0.0 or ph.k_road <= 0.0:
            raise ValueError("pheromones.trail_max and k_road must be > 0.")
        if ph.q_forage < 0.0 or ph.q_move < 0.0 or ph.f_trail_min < 0.0 or ph.w_trail < 0.0 or ph.beta_trail < 0.0:
            raise ValueError("pheromones weights and deposits must be >= 0.")
        if not (0.0 <= ph.road_discount < 1.0):
            raise ValueError("pheromones.road_discount must be in [0, 1).")

        ka = self.kin_altruism
        if ka.w_share < 0.0:
            raise ValueError("kin_altruism.w_share must be >= 0.")
        if not (0.0 <= ka.r_min <= 1.0):
            raise ValueError("kin_altruism.r_min must be in [0, 1].")
        if not (1 <= ka.ibd_depth <= 5):
            raise ValueError("kin_altruism.ibd_depth must be in [1, 5].")
        if not (0.0 < ka.theta_need <= 1.0):
            raise ValueError("kin_altruism.theta_need must be in (0, 1].")
        if not (0.0 < ka.theta_donor < 1.0) or not (0.0 < ka.theta_donor_elder < 1.0):
            raise ValueError("kin_altruism donor thresholds must be in (0, 1).")
        if not (0.0 <= ka.elder_cost_discount <= 1.0):
            raise ValueError("kin_altruism.elder_cost_discount must be in [0, 1].")
        if not (0.0 < ka.share_frac <= 1.0) or not (0.0 < ka.eta_share <= 1.0):
            raise ValueError("kin_altruism.share_frac and eta_share must be in (0, 1].")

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
        if pop.max_pool_capacity < pop.pool_capacity:
            raise ValueError("population.max_pool_capacity must be >= pool_capacity.")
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

        # Validate ADR-0003 extensions section (if present) and build active map for event validation
        active_ext_map: dict[str, tuple[Any, Any]] = {}
        if validate_extensions and self.extensions:
            from genesis.extensions.registry import REGISTRY

            active_entries = REGISTRY.resolve_active_entries(self, validate_cross=True)
            for ext_obj, ext_cfg in active_entries:
                active_ext_map[ext_obj.name] = (ext_obj, ext_cfg)

        seen_event_ids: set[str] = set()
        for ev in self.events:
            if ev.id in seen_event_ids:
                raise ValueError(f"Duplicate event id: {ev.id!r}.")
            seen_event_ids.add(ev.id)
            if ev.start_tick < 0:
                raise ValueError(f"Event {ev.id!r} start_tick must be >= 0.")
            _validate_region_spec(ev.region, f"event.{ev.id}.region")

            if ev.type.startswith("ext:"):
                parts = ev.type.split(":")
                if len(parts) != 3 or not parts[1] or not parts[2]:
                    raise ValueError(
                        f"Event {ev.id!r} extension type must match 'ext:<name>:<kind>', got {ev.type!r}."
                    )
                if validate_extensions:
                    ext_name = parts[1]
                    if ext_name not in active_ext_map:
                        raise ValueError(
                            f"Event {ev.id!r} targets extension {ext_name!r}, which is unknown or disabled."
                        )
                    ext_obj, ext_cfg = active_ext_map[ext_name]
                    ext_obj.validate_event(ev, self, ext_cfg)
                continue

            if ev.type not in VALID_EVENT_TYPES:
                raise ValueError(
                    f"Unsupported event type: {ev.type!r}; expected one of {VALID_EVENT_TYPES} or 'ext:<name>:<kind>'."
                )
            if ev.type == "drought":
                _check_unknown_keys(ev.params, {"m_r", "m_K"}, f"event.{ev.id}.params")
                if ev.duration < 1:
                    raise ValueError(f"Drought event {ev.id!r} duration must be >= 1.")
                if float(ev.params.get("m_r", 0.3)) < 0.0 or float(ev.params.get("m_K", 0.6)) < 0.0:
                    raise ValueError(f"Drought event {ev.id!r} m_r and m_K must be >= 0.")
            if ev.type == "blight":
                _check_unknown_keys(ev.params, {"destroy_fraction"}, f"event.{ev.id}.params")
                frac = float(ev.params.get("destroy_fraction", 0.5))
                if not (0.0 <= frac <= 1.0):
                    raise ValueError(f"Blight event {ev.id!r} destroy_fraction must be in [0, 1].")
            if ev.type == "migration":
                _check_unknown_keys(
                    ev.params, {"target_region", "count", "only_healthy"}, f"event.{ev.id}.params"
                )
                if "target_region" not in ev.params:
                    raise ValueError(f"Migration event {ev.id!r} missing required param 'target_region'.")
                _validate_region_spec(ev.params["target_region"], f"event.{ev.id}.params.target_region")
                cnt = ev.params.get("count", 0)
                if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 1:
                    raise ValueError(f"Migration event {ev.id!r} count must be an integer >= 1.")
                if "only_healthy" in ev.params and not isinstance(ev.params["only_healthy"], bool):
                    raise ValueError(f"Migration event {ev.id!r} only_healthy must be bool.")
            if ev.type == "climate_shift":
                allowed_cs_params = {
                    "delta_t",
                    "delta_m",
                    "ramp_ticks",
                    "recovery_ticks",
                    "permanent",
                    "mode",
                }
                _check_unknown_keys(ev.params, allowed_cs_params, f"event.{ev.id}.params")
                perm = bool(ev.params.get("permanent", False))
                if not perm and ev.duration < 1:
                    raise ValueError(
                        f"Non-permanent climate_shift event {ev.id!r} requires duration >= 1."
                    )
                if int(ev.params.get("ramp_ticks", 0)) < 0:
                    raise ValueError(f"Event {ev.id!r} ramp_ticks must be >= 0.")
                if int(ev.params.get("recovery_ticks", 0)) < 0:
                    raise ValueError(f"Event {ev.id!r} recovery_ticks must be >= 0.")
                if "mode" in ev.params and ev.params["mode"] not in VALID_CLIMATE_MODES:
                    raise ValueError(
                        f"Event {ev.id!r} climate mode must be one of {VALID_CLIMATE_MODES}."
                    )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # ADR-0003 §3.7: omit empty extensions key to preserve exact v0.2 config_hash_sha256()
        if not self.extensions:
            d.pop("extensions", None)
        return d

    def config_hash_sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, validate_extensions: bool = True) -> SimConfig:
        if not isinstance(data, dict):
            raise ValueError(f"Config root must be a mapping, got {type(data).__name__}.")
        tier = data.get("tier", "advanced")
        if tier == "basic":
            return compile_basic_config(data)
        if tier != "advanced":
            raise ValueError(f"Unknown config tier: {tier!r}; expected 'basic' or 'advanced'.")

        d = dict(data)
        d.pop("tier", None)
        _check_unknown_keys(d, _dataclass_field_names(cls), "root config")

        geom_raw = d.pop("geometry", {})
        _check_unknown_keys(geom_raw, _dataclass_field_names(GeometryConfig), "geometry")
        geom_cfg = GeometryConfig(**geom_raw)

        map_raw = d.pop("map", {})
        _check_unknown_keys(map_raw, _dataclass_field_names(MapConfig), "map")
        map_raw = dict(map_raw)
        proc_raw = map_raw.pop("procedural", {})
        _check_unknown_keys(proc_raw, _dataclass_field_names(ProceduralMapConfig), "map.procedural")
        map_cfg = MapConfig(**map_raw, procedural=ProceduralMapConfig(**proc_raw))

        clim_raw = d.pop("climate", {})
        _check_unknown_keys(clim_raw, _dataclass_field_names(ClimateConfig), "climate")
        clim_cfg = ClimateConfig(**clim_raw)

        season_raw = d.pop("season", {})
        _check_unknown_keys(season_raw, _dataclass_field_names(SeasonConfig), "season")
        season_cfg = SeasonConfig(**season_raw)

        gen_raw = d.pop("genetics", {})
        _check_unknown_keys(gen_raw, _dataclass_field_names(GeneticsConfig), "genetics")
        gen_cfg = GeneticsConfig(**gen_raw)

        lc_raw = d.pop("lifecycle", {})
        _check_unknown_keys(lc_raw, _dataclass_field_names(LifecycleConfig), "lifecycle")
        lc_cfg = LifecycleConfig(**lc_raw)

        rep_raw = d.pop("reproduction", {})
        _check_unknown_keys(rep_raw, _dataclass_field_names(ReproductionConfig), "reproduction")
        rep_cfg = ReproductionConfig(**rep_raw)

        phero_raw = d.pop("pheromones", {})
        _check_unknown_keys(phero_raw, _dataclass_field_names(PheromoneConfig), "pheromones")
        phero_cfg = PheromoneConfig(**phero_raw)

        aging_raw = d.pop("aging", {})
        _check_unknown_keys(aging_raw, _dataclass_field_names(AgingConfig), "aging")
        aging_cfg = AgingConfig(**aging_raw)

        kin_raw = d.pop("kin_altruism", {})
        _check_unknown_keys(kin_raw, _dataclass_field_names(KinAltruismConfig), "kin_altruism")
        kin_cfg = KinAltruismConfig(**kin_raw)

        dec_raw = d.pop("decision", {})
        _check_unknown_keys(dec_raw, _dataclass_field_names(DecisionConfig), "decision")
        dec_cfg = DecisionConfig(**dec_raw)

        pop_raw = d.pop("population", {})
        _check_unknown_keys(pop_raw, _dataclass_field_names(PopulationConfig), "population")
        pop_cfg = PopulationConfig(**pop_raw)

        events_raw = d.pop("events", [])
        if not isinstance(events_raw, list):
            raise ValueError("events must be a list.")
        events: list[EventSpec] = []
        ev_allowed = _dataclass_field_names(EventSpec)
        for i, ev in enumerate(events_raw):
            _check_unknown_keys(ev, ev_allowed, f"events[{i}]")
            events.append(EventSpec(**ev))

        ext_raw = d.pop("extensions", {})
        if ext_raw is None:
            ext_raw = {}
        if not isinstance(ext_raw, dict):
            raise ValueError("extensions must be a mapping.")
        extensions_cfg: dict[str, dict[str, Any]] = {
            str(k): copy.deepcopy(v) if isinstance(v, dict) else v for k, v in ext_raw.items()
        }

        cfg = cls(
            **d,
            geometry=geom_cfg,
            map=map_cfg,
            climate=clim_cfg,
            season=season_cfg,
            genetics=gen_cfg,
            lifecycle=lc_cfg,
            reproduction=rep_cfg,
            pheromones=phero_cfg,
            aging=aging_cfg,
            kin_altruism=kin_cfg,
            decision=dec_cfg,
            population=pop_cfg,
            events=events,
            extensions=extensions_cfg,
        )
        cfg.validate(validate_extensions=validate_extensions)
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
