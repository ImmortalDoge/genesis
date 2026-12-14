"""Pytest fixtures isolating unit tests from developer-local lab_settings.local.yaml."""

from __future__ import annotations

from pathlib import Path

import pytest

from genesis.settings import DEFAULT_LAB_SETTINGS_PATH, ENV_LAB_SETTINGS_PATH

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _isolate_lab_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin GENESIS_SETTINGS to the tracked default config unless a test overrides it."""
    default_cfg = REPO_ROOT / DEFAULT_LAB_SETTINGS_PATH
    if default_cfg.is_file():
        monkeypatch.setenv(ENV_LAB_SETTINGS_PATH, str(default_cfg))
