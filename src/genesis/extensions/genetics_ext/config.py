"""Configuration dataclass and Numba-packed KernelParams for genetics_ext (ext_id = 4)."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from genesis.config import SimConfig


@dataclass
class GeneticsExtConfig:
    """Two-class 128-bit DFE parameters (DFE_C2 numerically calibrated defaults)."""

    allow_core_load_stacking: bool = False
    # Class L: 64 strongly recessive sub-lethal loci (Genetic Purging)
    init_q_lethal: float = 0.012
    mu_lethal: float = 0.0003
    h_lethal: float = 0.02
    s_mort_lethal: float = 0.11
    s_met_lethal: float = 0.14
    # Class M: 64 mildly deleterious partially additive loci (Drift / Meltdown / Ratchet / Rescue)
    init_q_mild: float = 0.05
    mu_mild: float = 0.0020
    h_mild: float = 0.15
    s_mort_mild: float = 0.0030
    s_met_mild: float = 0.032
    s_mort_adult_mild: float = 0.0

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GeneticsExtConfig:
        allowed = {f.name for f in fields(cls)}
        unknown = sorted(set(raw.keys()) - allowed)
        if unknown:
            raise ValueError(f"Unknown configuration key(s) in extensions.genetics_ext: {unknown}")
        cfg = cls(**raw)
        cfg.validate_self()
        return cfg

    def validate_self(self) -> None:
        if not isinstance(self.allow_core_load_stacking, bool):
            raise ValueError("genetics_ext.allow_core_load_stacking must be bool.")
        for fname in ("init_q_lethal", "init_q_mild", "h_lethal", "h_mild", "mu_lethal", "mu_mild"):
            raw_v = getattr(self, fname)
            if isinstance(raw_v, bool):
                raise ValueError(f"genetics_ext.{fname} cannot be bool.")
            v = float(raw_v)
            if not (math.isfinite(v) and 0.0 <= v <= 1.0):
                raise ValueError(f"genetics_ext.{fname} must be finite and in [0.0, 1.0], got {v!r}.")
        for fname in ("s_mort_lethal", "s_met_lethal", "s_mort_mild", "s_met_mild", "s_mort_adult_mild"):
            raw_v = getattr(self, fname)
            if isinstance(raw_v, bool):
                raise ValueError(f"genetics_ext.{fname} cannot be bool.")
            v = float(raw_v)
            if not (math.isfinite(v) and v >= 0.0):
                raise ValueError(f"genetics_ext.{fname} must be finite and >= 0.0, got {v!r}.")

    def to_kernel_params(self) -> GeneticsExtKernelParams:
        cached = getattr(self, "_cached_kernel_params", None)
        if cached is None:
            cached = build_genetics_ext_params(self)
            object.__setattr__(self, "_cached_kernel_params", cached)
        return cached

    def validate_against_sim(self, sim_cfg: SimConfig) -> None:
        self.validate_self()
        if (
            not self.allow_core_load_stacking
            and sim_cfg.genetics.inbreeding_effect_mode != "off"
        ):
            raise ValueError(
                "extensions.genetics_ext requires genetics.inbreeding_effect_mode == 'off' "
                "to prevent double-counting genetic load (set allow_core_load_stacking: true to override)."
            )


class GeneticsExtKernelParams(NamedTuple):
    """Packed scalar parameters for @njit genetics_ext kernels."""

    init_q_lethal: float
    mu_lethal: float
    h_lethal: float
    s_mort_lethal: float
    s_met_lethal: float
    init_q_mild: float
    mu_mild: float
    h_mild: float
    s_mort_mild: float
    s_met_mild: float
    s_mort_adult_mild: float


def build_genetics_ext_params(cfg: GeneticsExtConfig) -> GeneticsExtKernelParams:
    return GeneticsExtKernelParams(
        init_q_lethal=float(cfg.init_q_lethal),
        mu_lethal=float(cfg.mu_lethal),
        h_lethal=float(cfg.h_lethal),
        s_mort_lethal=float(cfg.s_mort_lethal),
        s_met_lethal=float(cfg.s_met_lethal),
        init_q_mild=float(cfg.init_q_mild),
        mu_mild=float(cfg.mu_mild),
        h_mild=float(cfg.h_mild),
        s_mort_mild=float(cfg.s_mort_mild),
        s_met_mild=float(cfg.s_met_mild),
        s_mort_adult_mild=float(cfg.s_mort_adult_mild),
    )
