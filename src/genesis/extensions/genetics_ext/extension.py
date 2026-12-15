"""GeneticsExtExtension (ext_id = 4, priority = 200): 128-bit 2-class DFE on ADR-0003."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from genesis.extensions.base import (
    CouplingPorts,
    ExtensionState,
    SimulationExtension,
    TickLifecycleView,
)
from genesis.extensions.genetics_ext.config import GeneticsExtConfig
from genesis.extensions.genetics_ext.kernels import (
    clear_dead_dfe_kernel,
    collect_dfe_metrics_kernel,
    inherit_dfe_births_kernel,
    init_dfe_chromosomes_kernel,
    pre_metabolism_dfe_kernel,
)

if TYPE_CHECKING:
    from genesis.config import SimConfig
    from genesis.core.state import WorldState

_GENETICS_EXT_METRIC_COLS: tuple[str, ...] = (
    "mean_n_hom_lethal",
    "mean_n_het_lethal",
    "fixed_lethal_loci",
    "mean_n_hom_mild",
    "mean_n_het_mild",
    "fixed_mild_loci",
    "min_load_lethal",
    "min_load_mild",
    "min_load_total",
    "mean_met_load_mult",
    "lethal_allele_freq",
    "mild_allele_freq",
)


class GeneticsExtExtension(SimulationExtension):
    """Two-class 128-bit DFE extension (64 sub-lethal L + 64 weakly deleterious M)."""

    name = "genetics_ext"
    ext_id = 4
    priority = 200
    version = "1.0.0"
    state_schema_version = "1.0"

    def parse_config(self, raw: dict[str, Any]) -> GeneticsExtConfig:
        return GeneticsExtConfig.from_dict(raw)

    def validate_config(self, sim_cfg: SimConfig, ext_cfg: GeneticsExtConfig) -> None:
        ext_cfg.validate_against_sim(sim_cfg)

    def create_state(self, state: WorldState, ext_cfg: GeneticsExtConfig) -> ExtensionState:
        cap = state.cap
        return ExtensionState(
            name=self.name,
            ext_id=self.ext_id,
            version=self.version,
            state_schema_version=self.state_schema_version,
            arrays={
                "lethal_a": np.zeros(cap, dtype=np.uint64),
                "lethal_b": np.zeros(cap, dtype=np.uint64),
                "mild_a": np.zeros(cap, dtype=np.uint64),
                "mild_b": np.zeros(cap, dtype=np.uint64),
            },
            agent_array_defaults={
                "lethal_a": 0,
                "lethal_b": 0,
                "mild_a": 0,
                "mild_b": 0,
            },
            meta={},
        )

    def on_init(self, state: WorldState, ext_state: ExtensionState, ext_cfg: GeneticsExtConfig) -> None:
        if state.n_alive == 0:
            return
        init_dfe_chromosomes_kernel(
            state.alive_by_id,
            state.n_alive,
            state.agent_id,
            ext_state.arrays["lethal_a"],
            ext_state.arrays["lethal_b"],
            ext_state.arrays["mild_a"],
            ext_state.arrays["mild_b"],
            np.uint64(int(state.config.sim_seed) & 0xFFFFFFFFFFFFFFFF),
            np.uint64(0),
            float(ext_cfg.init_q_lethal),
            float(ext_cfg.init_q_mild),
        )

    def on_branch_attach(self, state: WorldState, ext_state: ExtensionState, ext_cfg: GeneticsExtConfig) -> None:
        if state.n_alive == 0:
            return
        init_dfe_chromosomes_kernel(
            state.alive_by_id,
            state.n_alive,
            state.agent_id,
            ext_state.arrays["lethal_a"],
            ext_state.arrays["lethal_b"],
            ext_state.arrays["mild_a"],
            ext_state.arrays["mild_b"],
            np.uint64(int(state.config.sim_seed) & 0xFFFFFFFFFFFFFFFF),
            np.uint64(int(state.tick)),
            float(ext_cfg.init_q_lethal),
            float(ext_cfg.init_q_mild),
        )

    def on_pre_metabolism(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ports: CouplingPorts,
        ext_cfg: GeneticsExtConfig,
    ) -> None:
        if state.n_alive == 0:
            return
        gp = ext_cfg.to_kernel_params()
        pre_metabolism_dfe_kernel(
            state.alive_by_id,
            state.n_alive,
            state.age,
            int(state.config.lifecycle.maturity_age),
            ext_state.arrays["lethal_a"],
            ext_state.arrays["lethal_b"],
            ext_state.arrays["mild_a"],
            ext_state.arrays["mild_b"],
            ports.ext_met_mult,
            ports.ext_mort_hazard,
            gp,
        )

    def on_post_metabolism(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        lifecycle: TickLifecycleView,
        ports: CouplingPorts,
        ext_cfg: GeneticsExtConfig,
    ) -> None:
        if lifecycle.died_count == 0:
            return
        clear_dead_dfe_kernel(
            lifecycle.bufs.died_slot,
            lifecycle.died_count,
            ext_state.arrays["lethal_a"],
            ext_state.arrays["lethal_b"],
            ext_state.arrays["mild_a"],
            ext_state.arrays["mild_b"],
        )

    def on_post_actions(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        lifecycle: TickLifecycleView,
        ports: CouplingPorts,
        ext_cfg: GeneticsExtConfig,
    ) -> None:
        if lifecycle.born_count == 0:
            return
        inherit_dfe_births_kernel(
            lifecycle.bufs.born_slot,
            lifecycle.bufs.born_agent_id,
            lifecycle.bufs.born_parent_a_slot,
            lifecycle.bufs.born_parent_b_slot,
            lifecycle.born_count,
            ext_state.arrays["lethal_a"],
            ext_state.arrays["lethal_b"],
            ext_state.arrays["mild_a"],
            ext_state.arrays["mild_b"],
            np.uint64(int(state.config.sim_seed) & 0xFFFFFFFFFFFFFFFF),
            np.uint64(int(state.tick)),
            float(ext_cfg.mu_lethal),
            float(ext_cfg.mu_mild),
        )

    def metric_columns(self) -> tuple[str, ...]:
        return _GENETICS_EXT_METRIC_COLS

    def collect_metrics(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ext_cfg: GeneticsExtConfig,
    ) -> dict[str, float | int]:
        gp = ext_cfg.to_kernel_params()
        vals = collect_dfe_metrics_kernel(
            state.alive_by_id,
            state.n_alive,
            ext_state.arrays["lethal_a"],
            ext_state.arrays["lethal_b"],
            ext_state.arrays["mild_a"],
            ext_state.arrays["mild_b"],
            gp,
        )
        return {
            "mean_n_hom_lethal": float(vals[0]),
            "mean_n_het_lethal": float(vals[1]),
            "fixed_lethal_loci": int(vals[2]),
            "mean_n_hom_mild": float(vals[3]),
            "mean_n_het_mild": float(vals[4]),
            "fixed_mild_loci": int(vals[5]),
            "min_load_lethal": int(vals[6]),
            "min_load_mild": int(vals[7]),
            "min_load_total": int(vals[8]),
            "mean_met_load_mult": float(vals[9]),
            "lethal_allele_freq": float(vals[10]),
            "mild_allele_freq": float(vals[11]),
        }
