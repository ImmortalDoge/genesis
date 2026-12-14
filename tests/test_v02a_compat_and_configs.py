"""v0.2a acceptance tests: YAML configs migration, basic biology_preset, and TOST compatibility vs v0.1b."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from genesis.config import (
    AgingConfig,
    DecisionConfig,
    GeneticsConfig,
    GeometryConfig,
    KinAltruismConfig,
    LifecycleConfig,
    MapConfig,
    PheromoneConfig,
    ReproductionConfig,
    SimConfig,
)
from genesis.core.engine import run
from genesis.core.genetics import GENE_MOBILITY, GENE_STORAGE, GENE_VISION
from genesis.core.state import create_initial_state
from genesis.experiments.stats import tost_equivalence

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_all_shipped_yaml_configs_load_and_validate() -> None:
    """Every YAML simulation config in configs/ and configs/presets/ must load and validate cleanly."""
    yaml_files = sorted((REPO_ROOT / "configs").glob("*.yaml")) + sorted(
        (REPO_ROOT / "configs" / "presets").glob("*.yaml")
    )
    sim_yamls = [p for p in yaml_files if p.name not in ("lab_settings.yaml", "lab_settings.local.yaml")]
    assert len(sim_yamls) >= 9
    for path in sim_yamls:
        cfg = SimConfig.from_yaml(path)
        cfg.validate()


def test_basic_tier_biology_preset_compilation() -> None:
    for preset in ("v02_full", "v02_sexual_only", "v02_asexual_clean"):
        cfg = SimConfig.from_dict(
            {
                "tier": "basic",
                "map_seed": 42,
                "sim_seed": 1,
                "horizon": 100,
                "mode": "preset",
                "preset": "two_oases",
                "biology_preset": preset,
            }
        )
        cfg.validate()
        if preset == "v02_asexual_clean":
            assert cfg.reproduction.mode == "asexual"
            assert cfg.genetics.inbreeding_effect_mode == "off"
            assert not cfg.pheromones.enabled
            assert not cfg.kin_altruism.enabled
            assert cfg.aging.mode == "gompertz_1phase"

    with pytest.raises(ValueError, match="biology_preset"):
        SimConfig.from_dict({"tier": "basic", "biology_preset": "unknown_preset"})


def make_v01b_compat_config(sim_seed: int, horizon: int = 2000, preset: str = "two_oases") -> SimConfig:
    """Exact compatibility configuration specified in epoch1-v0.2-spec.md §6.1 item 4."""
    return SimConfig(
        sim_seed=sim_seed,
        horizon=horizon,
        geometry=GeometryConfig(mode="chebyshev_legacy", no_corner_cutting=False),
        map=MapConfig(width=64, height=64, mode="preset", preset=preset),
        genetics=GeneticsConfig(
            c_s_load=0.0,
            c_s_cap=0.0015,
            c_soc=0.0,
            inbreeding_effect_mode="off",
        ),
        lifecycle=LifecycleConfig(
            maturity_age=20,
            senescence_age=80,
            hard_max_age=150,
        ),
        reproduction=ReproductionConfig(
            mode="asexual",
            e_repro_min=9.0,
            e_repro_span=0.0,
            repro_e_max_cap_frac=1.0,
            cooldown_max=0,
            phi_min=0.40,
            phi_span=0.0,
            e_overhead=3.0,
            temperament_std=0.0,
        ),
        decision=DecisionConfig(k_patch=0.15, w_r=1.0),
        aging=AgingConfig(mode="gompertz_1phase"),
        pheromones=PheromoneConfig(enabled=False),
        kin_altruism=KinAltruismConfig(enabled=False),
    )


def test_v02a_compat_mode_tost_equivalence_against_v01b_reference() -> None:
    """ADR-0001 §3.3 #5: v0.2a in full v0.1b compatibility mode is statistically equivalent (TOST) to v0.1b."""
    ref_path = REPO_ROOT / "runs" / "v01a2_e4" / "series_manifest.json"
    if not ref_path.is_file():
        pytest.skip("v0.1a.2/v0.1b reference series_manifest.json not present.")
    ref_data = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_random = ref_data["seed_values"]["random"]
    ref_seeds = ref_data["seeds"]  # all 30 seeds x 2000 ticks (~6s in @njit)

    # Compare against all 30 archived v0.1b random seeds (unpaired Welch TOST)
    v01b_e_max = np.array(ref_random["e_max"], dtype=np.float64)
    v01b_r_cont = np.array(ref_random["r_cont"], dtype=np.float64)
    v01b_mob = np.array(ref_random["mobility"], dtype=np.float64)
    v01b_pop = np.array(ref_random["final_pop"], dtype=np.float64)

    v02_e_max = []
    v02_r_cont = []
    v02_mob = []
    v02_pop = []
    for s in ref_seeds:
        cfg = make_v01b_compat_config(sim_seed=int(s), horizon=2000, preset="two_oases")
        st = create_initial_state(cfg)
        run(st, 2000)
        v02_pop.append(float(st.n_alive))
        if st.n_alive > 0:
            am = st.alive
            g = st.genome[am]
            v02_e_max.append(float(cfg.genetics.e_max_min + cfg.genetics.e_max_span * np.mean(g[:, GENE_STORAGE])))
            v02_r_cont.append(float(cfg.genetics.r_min + cfg.genetics.r_span * np.mean(g[:, GENE_VISION])))
            v02_mob.append(float(np.mean(g[:, GENE_MOBILITY])))

    # Practical equivalence bounds (ADR-0001 §3.3 #5, strict p_tost < 0.01):
    # E_max ± 2.0 energy (0.05 gene), R_cont ± 0.25 cells, mobility ± 0.15, final_pop ± 85 (given trough SD ~100)
    res_emax = tost_equivalence(np.array(v02_e_max), v01b_e_max, delta_eq=2.0)
    res_rcont = tost_equivalence(np.array(v02_r_cont), v01b_r_cont, delta_eq=0.25)
    res_mob = tost_equivalence(np.array(v02_mob), v01b_mob, delta_eq=0.15)
    res_pop = tost_equivalence(np.array(v02_pop), v01b_pop, delta_eq=85.0)

    assert res_emax["equivalent"], f"TOST failed for E_max: {res_emax}"
    assert res_rcont["equivalent"], f"TOST failed for R_cont: {res_rcont}"
    assert res_mob["equivalent"], f"TOST failed for mobility: {res_mob}"
    assert res_pop["equivalent"], f"TOST failed for final_pop: {res_pop}"
    assert abs(res_pop["diff"]) < 30.0, f"Mean final_pop drift too large: {res_pop}"
