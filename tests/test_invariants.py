"""Strict boundary invariants, edge cases, config validator, and zero-mutation stability."""

from __future__ import annotations

import numpy as np
import pytest

from genesis.config import GeneticsConfig, PopulationConfig, ReproductionConfig, SimConfig
from genesis.core.engine import run, step
from genesis.core.genetics import GENE_STORAGE, energy_max_from_gene
from genesis.core.state import create_initial_state


def test_config_validator_repro_overhead_guard():
    with pytest.raises(ValueError, match="Config guard failed"):
        SimConfig(
            genetics=GeneticsConfig(e_max_min=10.0),
            reproduction=ReproductionConfig(e_repro_min=5.0, e_overhead=5.0),
        ).validate()


def test_strict_bounds_every_tick():
    cfg = SimConfig(sim_seed=21, horizon=120)
    state = create_initial_state(cfg)
    g = cfg.genetics
    for _ in range(120):
        step(state)
        assert not np.isnan(state.food).any()
        assert np.all(state.food >= 0.0)
        assert np.all(state.food <= state.k_eff + 1e-12)
        assert np.all(state.agent_count >= 0)
        assert np.all(state.agent_count <= state.max_density)
        assert int(np.sum(state.agent_count)) == state.n_alive
        assert int(np.sum(state.alive)) == state.n_alive
        assert state.n_alive + state.n_free == state.cap

        if state.n_alive > 0:
            am = state.alive
            assert not np.isnan(state.energy[am]).any()
            assert np.all(state.energy[am] >= 0.0)
            e_max_vec = np.array(
                [
                    float(energy_max_from_gene(v, g.e_max_min, g.e_max_span))
                    for v in state.genome[am, GENE_STORAGE]
                ]
            )
            assert np.all(state.energy[am] <= e_max_vec + 1e-12)
            assert np.all((state.genome[am] >= 0.0) & (state.genome[am] <= 1.0))


def test_edge_case_zero_food_causes_extinction():
    cfg = SimConfig(sim_seed=4, r_multiplier=0.0)
    state = create_initial_state(cfg)
    state.food[:, :] = 0.0
    state.k_base[:, :] = 0.0
    run(state, 300, stop_on_extinction=True)
    assert state.n_alive == 0


def test_edge_case_zero_agents_does_not_crash():
    cfg = SimConfig(sim_seed=4, population=PopulationConfig(initial_count=0))
    state = create_initial_state(cfg)
    hist = run(state, 20)
    assert len(hist) == 20
    assert state.n_alive == 0


def test_zero_mutation_preserves_initial_genotypes():
    cfg = SimConfig(
        sim_seed=9,
        genetics=GeneticsConfig(p_mut=0.0, sigma_mut=0.0),
    )
    state = create_initial_state(cfg)
    init_set = {tuple(np.round(row, 12)) for row in state.genome[state.alive]}
    run(state, 150)
    assert state.n_alive > 0
    final_set = {tuple(np.round(row, 12)) for row in state.genome[state.alive]}
    assert final_set.issubset(init_set)
