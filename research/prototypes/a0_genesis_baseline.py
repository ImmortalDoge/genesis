"""Variant A0: Unmodified Genesis v0.1a.2 core wrapped under SimulationPrototype."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from genesis.core.engine import step as genesis_step
from genesis.core.genetics import GENE_STORAGE, energy_max_from_gene
from genesis.core.state import WorldState, compute_state_hash, create_initial_state
from genesis.events import EventEngine
from genesis.storage import extract_metrics_row, load_snapshot, save_snapshot
from research.prototypes.common import ScenarioSpec, SimulationPrototype, TickReport


class GenesisBaselinePrototype(SimulationPrototype):
    """Direct wrapper around existing `src/genesis/core/` (`v0.1a.2`) with zero core modifications."""

    name = "Genesis v0.1a.2 Baseline (SoA + Numba)"
    variant_code = "A0"

    def __init__(self) -> None:
        self.spec: ScenarioSpec | None = None
        self.state: WorldState | None = None
        self.ev_engine: EventEngine | None = None

    def setup(self, spec: ScenarioSpec) -> None:
        self.spec = spec
        cfg = spec.to_sim_config()
        self.state = create_initial_state(cfg)
        self.ev_engine = EventEngine(cfg.events, self.state.width, self.state.height)

    def step(self) -> TickReport:
        assert self.state is not None and self.spec is not None
        st = self.state
        # Note: genesis.core.engine.step always computes basic stats inside step();
        # when collect_stats=True, we also run extract_metrics_row (gene means/stds) as execute_single_run does.
        s = genesis_step(st, event_engine=self.ev_engine, chronicle=None)

        mean_genes: tuple[float, ...] = ()
        std_genes: tuple[float, ...] = ()
        if self.spec.collect_stats:
            row = extract_metrics_row(st, s)
            if st.n_alive > 0:
                mean_genes = tuple(float(row[f"mean_{g}"]) for g in ("vision", "storage", "mobility", "neutral_0", "neutral_1"))
                std_genes = tuple(float(row[f"std_{g}"]) for g in ("vision", "storage", "mobility", "neutral_0", "neutral_1"))

        fl = st.food_ledger
        el = st.energy_ledger
        return TickReport(
            tick=s.tick,
            n_alive=s.n_alive,
            births=s.births,
            deaths_starvation=s.deaths_starvation,
            deaths_age=s.deaths_age,
            act_forage=s.act_forage,
            act_move=s.act_move,
            act_reproduce=s.act_reproduce,
            act_rest=s.act_rest,
            total_food=s.total_food,
            total_energy=s.total_energy,
            regen=fl.tick_regen,
            harvested=fl.tick_harvested,
            cap_clip_loss=fl.tick_cap_clip_loss,
            shock_loss=fl.tick_shock_loss,
            harvested_energy=el.tick_harvested_energy,
            assimilation_loss=el.tick_assimilation_loss,
            metabolism_burn=el.tick_metabolism_burn,
            move_burn=el.tick_move_burn,
            repro_overhead=el.tick_repro_overhead,
            death_loss=el.tick_death_loss,
            mean_age=s.mean_age,
            mean_generation=s.mean_generation,
            active_lineages=s.active_lineages,
            mean_genes=mean_genes,
            std_genes=std_genes,
        )

    def save_checkpoint(self, directory: Path) -> int:
        assert self.state is not None
        directory.mkdir(parents=True, exist_ok=True)
        npz_path, json_path, _ = save_snapshot(self.state, directory / "checkpoint")
        return int(npz_path.stat().st_size + json_path.stat().st_size)

    def load_checkpoint(self, directory: Path) -> None:
        self.state = load_snapshot(directory / "checkpoint")
        self.ev_engine = EventEngine(self.state.config.events, self.state.width, self.state.height)

    def state_digest(self) -> str:
        assert self.state is not None
        return compute_state_hash(self.state)

    def total_food_and_energy(self) -> tuple[float, float]:
        assert self.state is not None
        return self.state.total_food(), self.state.total_energy()

    def check_domain_invariants(self) -> dict[str, Any]:
        assert self.state is not None
        st = self.state
        g = st.config.genetics
        food_ok = bool(not np.isnan(st.food).any() and np.all(st.food >= 0.0) and np.all(st.food <= st.k_eff + 1e-12))
        dens_ok = bool(
            np.all(st.agent_count >= 0)
            and np.all(st.agent_count <= st.max_density)
            and int(np.sum(st.agent_count)) == st.n_alive
            and int(np.sum(st.alive)) == st.n_alive
        )
        energy_ok = True
        genes_ok = True
        if st.n_alive > 0:
            am = st.alive
            emax = g.e_max_min + g.e_max_span * st.genome[am, GENE_STORAGE]
            energy_ok = bool(
                not np.isnan(st.energy[am]).any()
                and np.all(st.energy[am] >= 0.0)
                and np.all(st.energy[am] <= emax + 1e-12)
            )
            genes_ok = bool(np.all((st.genome[am] >= 0.0) & (st.genome[am] <= 1.0)))
        return {
            "food_bounds": food_ok,
            "density_bounds": dens_ok,
            "energy_bounds": energy_ok,
            "genome_bounds": genes_ok,
            "all_ok": food_ok and dens_ok and energy_ok and genes_ok,
        }
