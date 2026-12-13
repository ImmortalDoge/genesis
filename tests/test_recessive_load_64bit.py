"""v0.2b acceptance tests: 64-bit SWAR popcount64, Mendelian chi^2, de novo Poisson independence, purging, deaths_load."""

from __future__ import annotations

import numpy as np
from scipy import stats as sp_stats

from genesis.config import GeneticsConfig, MapConfig, PopulationConfig, SeasonConfig, SimConfig
from genesis.core.engine import step
from genesis.core.recessive_load import (
    count_hom_het,
    effective_genetic_load,
    init_founder_chromosomes,
    popcount64,
    recombine_and_mutate_sexual,
)
from genesis.core.state import create_initial_state


def test_swar_popcount64_exact_match_python_bit_count() -> None:
    patterns = [
        0,
        1,
        2,
        3,
        0x5555555555555555,
        0xAAAAAAAAAAAAAAAA,
        0x0F0F0F0F0F0F0F0F,
        0xFFFFFFFF00000000,
        0x00000000FFFFFFFF,
        0x8000000000000001,
        0xFFFFFFFFFFFFFFFF,
    ]
    for k in range(64):
        patterns.append(1 << k)
        patterns.append((1 << k) - 1)
    rng = np.random.default_rng(12345)
    for v in rng.integers(0, np.uint64(0xFFFFFFFFFFFFFFFF), size=500, dtype=np.uint64):
        patterns.append(int(v))

    for val in patterns:
        assert int(popcount64(np.uint64(val))) == val.bit_count()


def test_mendelian_segregation_chi2_10k_meioses_and_de_novo_independence() -> None:
    """Chi^2 test over 10,000 meioses confirms 50/50 Mendelian transmission and independent Poisson de novo mutations."""
    # Heterozygous parent A: chrom_a = all 1s, chrom_b = 0; Parent B: chrom_a = 0, chrom_b = 0
    ca_a = np.uint64(0xFFFFFFFFFFFFFFFF)
    cb_a = np.uint64(0)
    ca_b = np.uint64(0)
    cb_b = np.uint64(0)

    n_meioses = 10_000
    bit_counts = np.zeros(64, dtype=np.int64)
    seed_u = np.uint64(42)
    tick_u = np.uint64(10)
    for cid in range(n_meioses):
        ga, gb = recombine_and_mutate_sexual(
            ca_a, cb_a, ca_b, cb_b, seed_u, tick_u, np.uint64(cid), 0.0
        )
        assert int(gb) == 0
        v = int(ga)
        for b in range(64):
            if (v >> b) & 1:
                bit_counts[b] += 1

    # Check chi^2 across all 64 loci (expected 5000 each)
    mean_freq = float(np.mean(bit_counts) / n_meioses)
    assert 0.49 < mean_freq < 0.51
    # Per-locus binomial p-values should not show systematic bias
    chi2_stat = float(np.sum((bit_counts - 5000.0) ** 2 / 5000.0))
    p_val = float(sp_stats.chi2.sf(chi2_stat, df=64))
    assert p_val > 0.001, f"Mendelian segregation chi^2 failed: stat={chi2_stat}, p={p_val}"

    # De novo Poisson mutations on zero chromosomes: gamete_a and gamete_b must be independent with mean ~ 64 * mu_del
    mu_del = 0.005  # lam = 0.32 per gamete
    cnt_a = np.zeros(n_meioses, dtype=np.int32)
    cnt_b = np.zeros(n_meioses, dtype=np.int32)
    for cid in range(n_meioses):
        ga, gb = recombine_and_mutate_sexual(
            np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0),
            seed_u, tick_u, np.uint64(cid), mu_del
        )
        cnt_a[cid] = int(popcount64(np.uint64(ga)))
        cnt_b[cid] = int(popcount64(np.uint64(gb)))

    # Expected mean per gamete = 64 * (1 - exp(-mu_del)) ~= 0.3192
    assert 0.29 < float(np.mean(cnt_a)) < 0.35
    assert 0.29 < float(np.mean(cnt_b)) < 0.35
    corr = float(np.corrcoef(cnt_a, cnt_b)[0, 1])
    assert abs(corr) < 0.04, f"gamete_a and gamete_b de novo mutations appear correlated: r={corr}"


def test_deaths_load_accounting_and_purging_mechanics() -> None:
    """Verify deaths_load population balance, EnergyLedger.death_loss closure, and selection purging n_het."""
    # Elevated initial recessive load on a fertile two_oases map so juvenile deaths_load trigger reliably and selection purges carriers
    cfg = SimConfig(
        sim_seed=17,
        horizon=400,
        r_multiplier=1.2,
        map=MapConfig(width=48, height=48, mode="preset", preset="two_oases"),
        season=SeasonConfig(amplitude=0.20, period=100),
        genetics=GeneticsConfig(
            inbreeding_effect_mode="recessive_load",
            init_load_freq=0.08,
            mu_del=0.0,
            s_met=0.15,
            s_mort=0.04,
        ),
        population=PopulationConfig(initial_count=200, pool_capacity=4000),
    )
    state = create_initial_state(cfg)
    init_het = float(
        np.mean([count_hom_het(state.chrom_a[s], state.chrom_b[s])[1] for s in np.flatnonzero(state.alive)])
    )

    total_deaths_load = 0
    for _ in range(400):
        prev_n = state.n_alive
        prev_e = state.total_energy()
        st = step(state)
        total_deaths_load += st.deaths_load

        # Exact population balance including deaths_load (§0.3)
        assert st.n_alive - prev_n == st.births - (st.deaths_starvation + st.deaths_age + st.deaths_load)

        # Exact closed EnergyLedger including death_loss & share_loss
        el = state.energy_ledger
        expected_de = (
            el.tick_harvested_energy
            + el.tick_external_inflow
            - el.tick_metabolism_burn
            - el.tick_move_burn
            - el.tick_repro_overhead
            - el.tick_share_loss
            - el.tick_death_loss
        )
        assert np.isclose(state.total_energy() - prev_e, expected_de, rtol=1e-10, atol=1e-8)

    assert total_deaths_load > 0, "Expected non-zero deaths_load under high init_load_freq"
    assert state.n_alive > 0
    # Purging: with mu_del=0 and strong selection against homozygotes, mean_n_het must drop significantly!
    assert st.mean_n_het < init_het * 0.85, f"Expected purging of n_het: init={init_het:.2f}, final={st.mean_n_het:.2f}"
