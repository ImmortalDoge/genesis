"""VirologyExtension (ext_id = 1, priority = 300): V1-V3 non-living replicator, MHC, latency/ERV/HGT."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from genesis.core.rng import ext_global_u64
from genesis.extensions.base import (
    ClimateContext,
    CouplingPorts,
    ExtensionState,
    SimulationExtension,
    TickLifecycleView,
)
from genesis.extensions.virology.config import VirologyConfig
from genesis.extensions.virology.kernels import (
    GLOBAL_STRAIN_ANT_BASE,
    collect_virology_metrics_kernel,
    decay_env_virions_kernel,
    init_mhc_kernel,
    post_actions_virology_kernel,
    post_metabolism_virology_kernel,
    pre_actions_virology_kernel,
    pre_metabolism_virology_kernel,
    seed_outbreak_kernel,
)

if TYPE_CHECKING:
    from genesis.config import EventSpec, SimConfig
    from genesis.core.state import WorldState

_VIROLOGY_METRIC_COLS: tuple[str, ...] = (
    "n_active",
    "n_latent",
    "n_erv",
    "prevalence",
    "mean_load",
    "mean_virulence",
    "mean_latency",
    "env_virion_total",
    "env_cells_pos",
    "mhc_het_frac",
    "mhc_eff_alleles",
    "antigen_div",
    "cum_infections",
    "cum_recoveries",
    "cum_erv",
)


def _compute_mhc_eff_alleles(mhc_a: np.ndarray, mhc_b: np.ndarray, alive_by_id: np.ndarray, n_alive: int) -> float:
    """Compute effective MHC allele count N_e = 1 / sum(p_i^2) across 2*n_alive chromosomes."""
    if n_alive <= 0:
        return 0.0
    slots = alive_by_id[:n_alive]
    alleles = np.concatenate((mhc_a[slots], mhc_b[slots]))
    _, counts = np.unique(alleles, return_counts=True)
    probs = counts.astype(np.float64) / float(alleles.size)
    denom = float(np.sum(probs * probs))
    return 1.0 / denom if denom > 0.0 else 0.0


def _build_virology_scratch(cap: int, height: int, width: int) -> dict[str, np.ndarray]:
    return {
        "pend_inf_state": np.zeros(cap, dtype=np.uint8),
        "pend_antigen": np.zeros(cap, dtype=np.uint64),
        "pend_clade_antigen": np.zeros(cap, dtype=np.uint64),
        "pend_virulence": np.zeros(cap, dtype=np.float32),
        "pend_latency": np.zeros(cap, dtype=np.float32),
        "pend_strain_id": np.zeros(cap, dtype=np.int32),
        "pend_load": np.zeros(cap, dtype=np.float64),
        "pend_hgt_idx": np.full(cap, -1, dtype=np.int8),
        "pend_hgt_val": np.zeros(cap, dtype=np.float32),
        "donor_slots": np.empty(256, dtype=np.int32),
        "donor_aids": np.empty(256, dtype=np.int64),
        "donor_weights": np.empty(256, dtype=np.float64),
        "cell_shed_seq": np.zeros(height * width, dtype=np.int32),
    }


class VirologyExtension(SimulationExtension):
    """Non-living viral replicator, 64-bit MHC immunity, coevolution, and ERV/latency extension."""

    name = "virology"
    ext_id = 1
    priority = 300
    version = "1.0.0"
    state_schema_version = "1.0"

    def parse_config(self, raw: dict[str, Any]) -> VirologyConfig:
        return VirologyConfig.from_dict(raw)

    def validate_config(self, sim_cfg: SimConfig, ext_cfg: VirologyConfig) -> None:
        ext_cfg.validate_against_sim(sim_cfg)

    def supported_event_kinds(self) -> tuple[str, ...]:
        return ("seed_outbreak",)

    def validate_event(self, ev: EventSpec, sim_cfg: SimConfig, ext_cfg: VirologyConfig) -> None:
        super().validate_event(ev, sim_cfg, ext_cfg)
        allowed = {"count", "strain_id", "antigen_hex", "virulence", "latency", "initial_load"}
        unknown = sorted(set(ev.params.keys()) - allowed)
        if unknown:
            raise ValueError(f"Unknown param(s) in event {ev.id!r}: {unknown}")
        cnt = ev.params.get("count", 0)
        if isinstance(cnt, bool) or not isinstance(cnt, int) or cnt < 1:
            raise ValueError(f"Event {ev.id!r} count must be an integer >= 1.")
        if "strain_id" in ev.params:
            sid = ev.params["strain_id"]
            if isinstance(sid, bool) or not isinstance(sid, int) or not (0 <= sid < 1000):
                raise ValueError(
                    f"Event {ev.id!r} strain_id must be an integer in [0, 999] (ids >= 1000 reserved for mutated clades)."
                )
        if "antigen_hex" in ev.params and ev.params["antigen_hex"] is not None:
            raw_hex = str(ev.params["antigen_hex"])
            val = int(raw_hex, 16)
            if not (0 <= val <= 0xFFFFFFFFFFFFFFFF):
                raise ValueError(f"Event {ev.id!r} antigen_hex out of uint64 range.")
        if "virulence" in ev.params:
            raw_v = ev.params["virulence"]
            if isinstance(raw_v, bool):
                raise ValueError(f"Event {ev.id!r} virulence cannot be bool.")
            v = float(raw_v)
            if not (math.isfinite(v) and 0.0 <= v <= 1.0):
                raise ValueError(f"Event {ev.id!r} virulence must be finite and in [0, 1].")
        if "latency" in ev.params:
            raw_ell = ev.params["latency"]
            if isinstance(raw_ell, bool):
                raise ValueError(f"Event {ev.id!r} latency cannot be bool.")
            ell = float(raw_ell)
            if not (math.isfinite(ell) and 0.0 <= ell <= 1.0):
                raise ValueError(f"Event {ev.id!r} latency must be finite and in [0, 1].")
        if "initial_load" in ev.params:
            raw_il = ev.params["initial_load"]
            if isinstance(raw_il, bool):
                raise ValueError(f"Event {ev.id!r} initial_load cannot be bool.")
            il = float(raw_il)
            if not (math.isfinite(il) and ext_cfg.v_clear < il <= ext_cfg.v_max):
                raise ValueError(
                    f"Event {ev.id!r} initial_load ({il}) must be finite and satisfy v_clear < initial_load <= v_max."
                )

    def create_state(self, state: WorldState, ext_cfg: VirologyConfig) -> ExtensionState:
        cap = state.cap
        h, w = state.height, state.width
        return ExtensionState(
            name=self.name,
            ext_id=self.ext_id,
            version=self.version,
            state_schema_version=self.state_schema_version,
            arrays={
                "mhc_a": np.zeros(cap, dtype=np.uint64),
                "mhc_b": np.zeros(cap, dtype=np.uint64),
                "inf_state": np.zeros(cap, dtype=np.uint8),
                "viral_load": np.zeros(cap, dtype=np.float64),
                "imm_act": np.zeros(cap, dtype=np.float32),
                "virus_antigen": np.zeros(cap, dtype=np.uint64),
                "virus_clade_antigen": np.zeros(cap, dtype=np.uint64),
                "virus_virulence": np.zeros(cap, dtype=np.float32),
                "virus_latency": np.zeros(cap, dtype=np.float32),
                "virus_strain_id": np.zeros(cap, dtype=np.int32),
                "imm_mem": np.zeros((cap, 4), dtype=np.uint64),
                "imm_mem_tick": np.full((cap, 4), -1, dtype=np.int32),
                "imm_mem_ptr": np.zeros(cap, dtype=np.uint8),
                "erv_antigen": np.zeros(cap, dtype=np.uint64),
                "erv_virulence": np.zeros(cap, dtype=np.float32),
                "erv_flags": np.zeros(cap, dtype=np.uint8),
                "erv_strain_id": np.zeros(cap, dtype=np.int32),
                "hgt_gene_idx": np.full(cap, -1, dtype=np.int8),
                "hgt_gene_val": np.zeros(cap, dtype=np.float32),
                "env_virion": np.zeros((h, w), dtype=np.float64),
                "env_antigen": np.zeros((h, w), dtype=np.uint64),
                "env_clade_antigen": np.zeros((h, w), dtype=np.uint64),
                "env_virulence": np.zeros((h, w), dtype=np.float32),
                "env_latency": np.zeros((h, w), dtype=np.float32),
                "env_strain_id": np.zeros((h, w), dtype=np.int32),
            },
            agent_array_defaults={
                "mhc_a": 0,
                "mhc_b": 0,
                "inf_state": 0,
                "viral_load": 0.0,
                "imm_act": 0.0,
                "virus_antigen": 0,
                "virus_clade_antigen": 0,
                "virus_virulence": 0.0,
                "virus_latency": 0.0,
                "virus_strain_id": 0,
                "imm_mem": 0,
                "imm_mem_tick": -1,
                "imm_mem_ptr": 0,
                "erv_antigen": 0,
                "erv_virulence": 0.0,
                "erv_flags": 0,
                "erv_strain_id": 0,
                "hgt_gene_idx": -1,
                "hgt_gene_val": 0.0,
            },
            scratch=_build_virology_scratch(cap, h, w),
            scratch_agent_defaults={
                "pend_inf_state": 0,
                "pend_antigen": 0,
                "pend_clade_antigen": 0,
                "pend_virulence": 0.0,
                "pend_latency": 0.0,
                "pend_strain_id": 0,
                "pend_load": 0.0,
                "pend_hgt_idx": -1,
                "pend_hgt_val": 0.0,
            },
            meta={
                "next_strain_id": 1000,
                "cum_infections": 0,
                "cum_recoveries": 0,
                "cum_vertical_infections": 0,
                "cum_erv_integrations": 0,
            },
        )

    def restore_scratch(self, state: WorldState, ext_state: ExtensionState, ext_cfg: VirologyConfig) -> None:
        ext_state.scratch = _build_virology_scratch(state.cap, state.height, state.width)

    def _seed_initial_infected(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ext_cfg: VirologyConfig,
        seed_u64: np.uint64,
        tick_u64: np.uint64,
    ) -> None:
        if ext_cfg.init_infected <= 0 or state.n_alive == 0:
            return
        all_mask = np.ones((state.height, state.width), dtype=np.bool_)
        strain_id = 1
        ant = np.uint64(
            ext_global_u64(
                seed_u64, np.uint64(0), np.uint64(self.ext_id), GLOBAL_STRAIN_ANT_BASE + np.uint64(strain_id)
            )
        )
        n_seeded = seed_outbreak_kernel(
            state.alive_by_id,
            state.n_alive,
            state.x,
            state.y,
            all_mask,
            ext_state.arrays["inf_state"],
            ext_state.arrays["viral_load"],
            ext_state.arrays["imm_act"],
            ext_state.arrays["virus_antigen"],
            ext_state.arrays["virus_clade_antigen"],
            ext_state.arrays["virus_virulence"],
            ext_state.arrays["virus_latency"],
            ext_state.arrays["virus_strain_id"],
            ext_state.arrays["hgt_gene_idx"],
            ext_state.arrays["hgt_gene_val"],
            int(ext_cfg.init_infected),
            strain_id,
            ant,
            float(ext_cfg.init_virulence),
            float(ext_cfg.init_latency),
            float(ext_cfg.v_init),
            0,
            seed_u64,
            tick_u64,
        )
        ext_state.meta["cum_infections"] = int(ext_state.meta["cum_infections"]) + int(n_seeded)

    def on_init(self, state: WorldState, ext_state: ExtensionState, ext_cfg: VirologyConfig) -> None:
        if state.n_alive == 0:
            return
        seed_u64 = np.uint64(int(state.config.sim_seed) & 0xFFFFFFFFFFFFFFFF)
        init_mhc_kernel(
            state.alive_by_id,
            state.n_alive,
            state.agent_id,
            ext_state.arrays["mhc_a"],
            ext_state.arrays["mhc_b"],
            seed_u64,
            np.uint64(0),
            int(ext_cfg.init_mhc_alleles),
        )
        self._seed_initial_infected(state, ext_state, ext_cfg, seed_u64, np.uint64(0))

    def on_branch_attach(self, state: WorldState, ext_state: ExtensionState, ext_cfg: VirologyConfig) -> None:
        if state.n_alive == 0:
            return
        seed_u64 = np.uint64(int(state.config.sim_seed) & 0xFFFFFFFFFFFFFFFF)
        tick_u64 = np.uint64(int(state.tick))
        init_mhc_kernel(
            state.alive_by_id,
            state.n_alive,
            state.agent_id,
            ext_state.arrays["mhc_a"],
            ext_state.arrays["mhc_b"],
            seed_u64,
            tick_u64,
            int(ext_cfg.init_mhc_alleles),
        )
        self._seed_initial_infected(state, ext_state, ext_cfg, seed_u64, tick_u64)

    def filter_healthy_agents(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ext_cfg: VirologyConfig,
        healthy_mask: np.ndarray,
    ) -> None:
        """Exclude ACTIVE and LATENT carriers from `migration` when `only_healthy=True`."""
        healthy_mask &= ext_state.arrays["inf_state"] == 0

    def on_pre_environment(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ports: CouplingPorts,
        ext_events: list[tuple[int, EventSpec, np.ndarray]],
        climate_ctx: ClimateContext,
        ext_cfg: VirologyConfig,
    ) -> None:
        vp = ext_cfg.to_kernel_params()
        seed_u64 = np.uint64(int(state.config.sim_seed) & 0xFFFFFFFFFFFFFFFF)
        arr = ext_state.arrays

        # 1. Process ext:virology:seed_outbreak events (idempotent via applied_one_shot_events)
        for ev_idx, ev, mask in ext_events:
            kind = ev.type.split(":", 2)[2]
            if kind == "seed_outbreak":
                if ev.id in state.applied_one_shot_events:
                    continue
                strain_id = int(ev.params.get("strain_id", 1))
                if ev.params.get("antigen_hex") is not None:
                    ant = np.uint64(int(str(ev.params["antigen_hex"]), 16))
                else:
                    ant = np.uint64(
                        ext_global_u64(
                            seed_u64,
                            np.uint64(0),
                            np.uint64(self.ext_id),
                            GLOBAL_STRAIN_ANT_BASE + np.uint64(strain_id),
                        )
                    )
                vir = float(ev.params.get("virulence", ext_cfg.init_virulence))
                lat = float(ev.params.get("latency", ext_cfg.init_latency))
                default_load = min(float(ext_cfg.v_max), max(float(ext_cfg.v_init), 0.15))
                init_load = float(ev.params.get("initial_load", default_load))
                n_seeded = seed_outbreak_kernel(
                    state.alive_by_id,
                    state.n_alive,
                    state.x,
                    state.y,
                    mask,
                    arr["inf_state"],
                    arr["viral_load"],
                    arr["imm_act"],
                    arr["virus_antigen"],
                    arr["virus_clade_antigen"],
                    arr["virus_virulence"],
                    arr["virus_latency"],
                    arr["virus_strain_id"],
                    arr["hgt_gene_idx"],
                    arr["hgt_gene_val"],
                    int(ev.params["count"]),
                    strain_id,
                    ant,
                    vir,
                    lat,
                    init_load,
                    int(ev_idx),
                    seed_u64,
                    np.uint64(int(state.tick)),
                )
                ext_state.meta["cum_infections"] = int(ext_state.meta["cum_infections"]) + int(n_seeded)
                state.applied_one_shot_events.append(ev.id)

        # 2. Decay extracellular virions on grid
        if vp.env_transmission_enabled:
            decay_env_virions_kernel(
                arr["env_virion"],
                arr["env_antigen"],
                arr["env_clade_antigen"],
                arr["env_virulence"],
                arr["env_latency"],
                arr["env_strain_id"],
                state.passable,
                state.temperature_base,
                state.moisture,
                climate_ctx.has_climate_shift,
                climate_ctx.delta_t_map,
                climate_ctx.delta_m_map,
                int(state.tick),
                int(state.config.season.period),
                vp,
            )

    def on_pre_metabolism(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ports: CouplingPorts,
        ext_cfg: VirologyConfig,
    ) -> None:
        if state.n_alive == 0:
            return
        vp = ext_cfg.to_kernel_params()
        arr = ext_state.arrays
        seed_u64 = np.uint64(int(state.config.sim_seed) & 0xFFFFFFFFFFFFFFFF)
        rec, erv_ints, erv_reacts = pre_metabolism_virology_kernel(
            state.alive_by_id,
            state.n_alive,
            state.agent_id,
            state.energy,
            state.age,
            state.genome,
            float(state.config.genetics.e_max_min),
            float(state.config.genetics.e_max_span),
            int(state.config.lifecycle.senescence_age),
            arr["mhc_a"],
            arr["mhc_b"],
            arr["inf_state"],
            arr["viral_load"],
            arr["imm_act"],
            arr["virus_antigen"],
            arr["virus_clade_antigen"],
            arr["virus_virulence"],
            arr["virus_latency"],
            arr["virus_strain_id"],
            arr["imm_mem"],
            arr["imm_mem_tick"],
            arr["imm_mem_ptr"],
            arr["erv_antigen"],
            arr["erv_virulence"],
            arr["erv_flags"],
            arr["erv_strain_id"],
            arr["hgt_gene_idx"],
            arr["hgt_gene_val"],
            ports.ext_energy_drain,
            ports.ext_mort_hazard,
            seed_u64,
            int(state.tick),
            vp,
        )
        if rec > 0:
            ext_state.meta["cum_recoveries"] = int(ext_state.meta["cum_recoveries"]) + int(rec)
        if erv_ints > 0:
            ext_state.meta["cum_erv_integrations"] = int(ext_state.meta["cum_erv_integrations"]) + int(erv_ints)
        if erv_reacts > 0:
            ext_state.meta["cum_infections"] = int(ext_state.meta["cum_infections"]) + int(erv_reacts)

    def on_post_metabolism(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        lifecycle: TickLifecycleView,
        ports: CouplingPorts,
        ext_cfg: VirologyConfig,
    ) -> None:
        if lifecycle.died_count == 0 and state.n_alive == 0:
            return
        vp = ext_cfg.to_kernel_params()
        arr = ext_state.arrays
        scr = ext_state.scratch
        seed_u64 = np.uint64(int(state.config.sim_seed) & 0xFFFFFFFFFFFFFFFF)
        post_metabolism_virology_kernel(
            lifecycle.bufs.died_slot,
            lifecycle.bufs.died_x,
            lifecycle.bufs.died_y,
            lifecycle.died_count,
            state.alive_by_id,
            state.n_alive,
            state.width,
            state.passable,
            arr["mhc_a"],
            arr["mhc_b"],
            arr["inf_state"],
            arr["viral_load"],
            arr["imm_act"],
            arr["virus_antigen"],
            arr["virus_clade_antigen"],
            arr["virus_virulence"],
            arr["virus_latency"],
            arr["virus_strain_id"],
            arr["imm_mem"],
            arr["imm_mem_tick"],
            arr["imm_mem_ptr"],
            arr["erv_antigen"],
            arr["erv_virulence"],
            arr["erv_flags"],
            arr["erv_strain_id"],
            arr["hgt_gene_idx"],
            arr["hgt_gene_val"],
            arr["env_virion"],
            arr["env_antigen"],
            arr["env_clade_antigen"],
            arr["env_virulence"],
            arr["env_latency"],
            arr["env_strain_id"],
            scr["cell_shed_seq"],
            ports.ext_mate_eligible,
            seed_u64,
            int(state.tick),
            vp,
        )

    def on_pre_actions(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ports: CouplingPorts,
        ext_cfg: VirologyConfig,
    ) -> None:
        if state.n_alive == 0:
            return
        vp = ext_cfg.to_kernel_params()
        arr = ext_state.arrays
        pre_actions_virology_kernel(
            state.alive_by_id,
            state.n_alive,
            arr["inf_state"],
            arr["viral_load"],
            ports.ext_harvest_mult,
            ports.ext_move_cost_mult,
            vp,
        )

    def on_post_actions(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        lifecycle: TickLifecycleView,
        ports: CouplingPorts,
        ext_cfg: VirologyConfig,
    ) -> None:
        if state.n_alive == 0 and lifecycle.born_count == 0:
            return
        vp = ext_cfg.to_kernel_params()
        arr = ext_state.arrays
        scr = ext_state.scratch
        seed_u64 = np.uint64(int(state.config.sim_seed) & 0xFFFFFFFFFFFFFFFF)
        new_inf, new_vert, next_sid = post_actions_virology_kernel(
            state.alive_by_id,
            state.n_alive,
            state.agent_id,
            state.x,
            state.y,
            state.energy,
            state.genome,
            state.width,
            state.height,
            state.passable,
            bool(state.config.geometry.no_corner_cutting),
            state.cell_head,
            state.agent_next,
            lifecycle.bufs.born_slot,
            lifecycle.bufs.born_agent_id,
            lifecycle.bufs.born_parent_a_slot,
            lifecycle.bufs.born_parent_b_slot,
            lifecycle.born_count,
            arr["mhc_a"],
            arr["mhc_b"],
            arr["inf_state"],
            arr["viral_load"],
            arr["imm_act"],
            arr["virus_antigen"],
            arr["virus_clade_antigen"],
            arr["virus_virulence"],
            arr["virus_latency"],
            arr["virus_strain_id"],
            arr["imm_mem"],
            arr["imm_mem_tick"],
            arr["imm_mem_ptr"],
            arr["erv_antigen"],
            arr["erv_virulence"],
            arr["erv_flags"],
            arr["erv_strain_id"],
            arr["hgt_gene_idx"],
            arr["hgt_gene_val"],
            arr["env_virion"],
            arr["env_antigen"],
            arr["env_clade_antigen"],
            arr["env_virulence"],
            arr["env_latency"],
            arr["env_strain_id"],
            scr["pend_inf_state"],
            scr["pend_antigen"],
            scr["pend_clade_antigen"],
            scr["pend_virulence"],
            scr["pend_latency"],
            scr["pend_strain_id"],
            scr["pend_load"],
            scr["pend_hgt_idx"],
            scr["pend_hgt_val"],
            scr["donor_slots"],
            scr["donor_aids"],
            scr["donor_weights"],
            scr["cell_shed_seq"],
            int(ext_state.meta["next_strain_id"]),
            seed_u64,
            int(state.tick),
            vp,
        )
        ext_state.meta["next_strain_id"] = int(next_sid)
        if new_inf > 0:
            ext_state.meta["cum_infections"] = int(ext_state.meta["cum_infections"]) + int(new_inf)
        if new_vert > 0:
            ext_state.meta["cum_vertical_infections"] = (
                int(ext_state.meta["cum_vertical_infections"]) + int(new_vert)
            )

    def metric_columns(self) -> tuple[str, ...]:
        return _VIROLOGY_METRIC_COLS

    def collect_metrics(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ext_cfg: VirologyConfig,
    ) -> dict[str, float | int]:
        arr = ext_state.arrays
        vals = collect_virology_metrics_kernel(
            state.alive_by_id,
            state.n_alive,
            arr["mhc_a"],
            arr["mhc_b"],
            arr["inf_state"],
            arr["viral_load"],
            arr["virus_antigen"],
            arr["virus_virulence"],
            arr["virus_latency"],
            arr["erv_flags"],
            arr["env_virion"],
        )
        mhc_ne = _compute_mhc_eff_alleles(arr["mhc_a"], arr["mhc_b"], state.alive_by_id, state.n_alive)
        return {
            "n_active": int(vals[0]),
            "n_latent": int(vals[1]),
            "n_erv": int(vals[2]),
            "prevalence": float(vals[3]),
            "mean_load": float(vals[4]),
            "mean_virulence": float(vals[5]),
            "mean_latency": float(vals[6]),
            "env_virion_total": float(vals[7]),
            "env_cells_pos": int(vals[8]),
            "mhc_het_frac": float(vals[9]),
            "mhc_eff_alleles": float(mhc_ne),
            "antigen_div": float(vals[10]),
            "cum_infections": int(ext_state.meta["cum_infections"]),
            "cum_recoveries": int(ext_state.meta["cum_recoveries"]),
            "cum_erv": int(ext_state.meta["cum_erv_integrations"]),
        }

    def export_grid_overlays(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ext_cfg: VirologyConfig,
    ) -> dict[str, np.ndarray]:
        return {"env_virion": ext_state.arrays["env_virion"].astype(np.float32, copy=True)}

    def export_agent_overlays(
        self,
        state: WorldState,
        ext_state: ExtensionState,
        ext_cfg: VirologyConfig,
    ) -> dict[str, np.ndarray]:
        if state.n_alive == 0:
            return {
                "inf_state": np.empty(0, dtype=np.uint8),
                "mhc_het": np.empty(0, dtype=np.uint8),
            }
        slots = state.alive_by_id[: state.n_alive]
        arr = ext_state.arrays
        return {
            "inf_state": arr["inf_state"][slots].copy(),
            "mhc_het": (arr["mhc_a"][slots] != arr["mhc_b"][slots]).astype(np.uint8),
        }
