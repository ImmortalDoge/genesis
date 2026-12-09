"""Tests for v0.1b two-tier YAML configuration (`basic` / `advanced`) and strict unknown-key validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from genesis.config import (
    VALID_CLIMATE_PROFILES,
    VALID_QUICK_SHOCKS,
    SimConfig,
    compile_basic_config,
)


def test_all_new_and_legacy_yaml_configs_load() -> None:
    legacy = [
        "configs/presets/uniform_control.yaml",
        "configs/presets/two_oases.yaml",
        "configs/presets/north_south_gradient.yaml",
        "configs/presets/drought_ab.yaml",
    ]
    for p in legacy:
        cfg = SimConfig.from_yaml(p)
        assert cfg.map.mode == "preset"

    new_cfgs = [
        "configs/basic_procedural.yaml",
        "configs/basic_hybrid.yaml",
        "configs/advanced_worldgen.yaml",
        "configs/advanced_climate_shift.yaml",
        "configs/advanced_isolated_island.yaml",
    ]
    for p in new_cfgs:
        cfg = SimConfig.from_yaml(p)
        assert cfg.config_hash_sha256()


@pytest.mark.parametrize("profile", VALID_CLIMATE_PROFILES)
def test_basic_climate_profiles(profile: str) -> None:
    cfg = compile_basic_config(
        {
            "tier": "basic",
            "mode": "procedural",
            "climate_profile": profile,
            "map_size": [64, 48],
        }
    )
    assert cfg.map.width == 64 and cfg.map.height == 48
    assert cfg.map.mode == "procedural"


@pytest.mark.parametrize("shock", VALID_QUICK_SHOCKS)
def test_basic_quick_shocks(shock: str) -> None:
    cfg = compile_basic_config({"tier": "basic", "quick_shock": shock})
    if shock == "none":
        assert len(cfg.events) == 0
    else:
        assert len(cfg.events) == 1
        if shock in ("warming", "cooling", "aridification"):
            assert cfg.events[0].type == "climate_shift"


def test_strict_validator_rejects_unknown_keys() -> None:
    # Typo at root level
    with pytest.raises(ValueError, match="Unknown configuration key"):
        SimConfig.from_dict({"sim_seed": 1, "horzion": 500})

    # Typo inside map.procedural
    with pytest.raises(ValueError, match="Unknown configuration key"):
        SimConfig.from_dict({"map": {"mode": "procedural", "procedural": {"e_seea": 0.12}}})

    # Typo inside climate
    with pytest.raises(ValueError, match="Unknown configuration key"):
        SimConfig.from_dict({"climate": {"t_optt": 18.0}})

    # Typo inside basic tier
    with pytest.raises(ValueError, match="Unknown configuration key"):
        SimConfig.from_dict({"tier": "basic", "climat_profile": "arid"})

    # Typo inside climate_shift event params
    with pytest.raises(ValueError, match="Unknown configuration key"):
        SimConfig.from_dict(
            {
                "events": [
                    {
                        "id": "cs1",
                        "type": "climate_shift",
                        "start_tick": 10,
                        "duration": 50,
                        "region": {"kind": "all"},
                        "params": {"delta_tt": 5.0},
                    }
                ]
            }
        )


def test_strict_threshold_ordering_guards() -> None:
    with pytest.raises(ValueError, match="e_sea < e_highlands < e_barrier"):
        SimConfig.from_dict(
            {"map": {"procedural": {"e_sea": 0.50, "e_highlands": 0.40, "e_barrier": 0.88}}}
        )

    with pytest.raises(ValueError, match="m_arid < m_forest"):
        SimConfig.from_dict({"map": {"procedural": {"m_arid": 0.70, "m_forest": 0.50}}})

    with pytest.raises(ValueError, match="t_forest_min < t_forest_max"):
        SimConfig.from_dict({"map": {"procedural": {"t_forest_min": 25.0, "t_forest_max": 10.0}}})

    with pytest.raises(ValueError, match="e_sea must be > 0"):
        SimConfig.from_dict(
            {"map": {"mode": "procedural", "procedural": {"world_archetype": "isolated_island", "e_sea": 0.0}}}
        )


def test_strict_event_validation_params_regions_and_duplicate_ids() -> None:
    # Typo in drought params (m_k instead of m_K)
    with pytest.raises(ValueError, match="Unknown configuration key"):
        SimConfig.from_dict(
            {
                "events": [
                    {
                        "id": "d1",
                        "type": "drought",
                        "start_tick": 10,
                        "duration": 20,
                        "region": {"kind": "all"},
                        "params": {"m_r": 0.3, "m_k": 0.6},
                    }
                ]
            }
        )

    # Typo in blight params
    with pytest.raises(ValueError, match="Unknown configuration key"):
        SimConfig.from_dict(
            {
                "events": [
                    {
                        "id": "b1",
                        "type": "blight",
                        "start_tick": 10,
                        "duration": 1,
                        "region": {"kind": "all"},
                        "params": {"destroy_frac": 0.5},
                    }
                ]
            }
        )

    # Duplicate event IDs
    with pytest.raises(ValueError, match="Duplicate event id"):
        SimConfig.from_dict(
            {
                "events": [
                    {"id": "dup", "type": "drought", "start_tick": 10, "duration": 5, "region": {"kind": "all"}},
                    {"id": "dup", "type": "drought", "start_tick": 20, "duration": 5, "region": {"kind": "all"}},
                ]
            }
        )

    # Invalid circle region missing radius
    with pytest.raises(ValueError, match="missing required key"):
        SimConfig.from_dict(
            {
                "events": [
                    {
                        "id": "bad_reg",
                        "type": "drought",
                        "start_tick": 10,
                        "duration": 5,
                        "region": {"kind": "circle", "cx": 10, "cy": 10},
                    }
                ]
            }
        )
