"""Workspace & tool settings (`lab_settings.yaml`) strictly decoupled from SimConfig / config_hash_sha256."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from genesis.analytics import VALID_TABLE_FORMATS, has_duckdb, has_polars
from genesis.core.decision_log import VALID_DECISIONS_FORMATS, parse_track_auto

VALID_SQL_ENGINES: tuple[str, ...] = ("duckdb", "disabled")
LOCAL_LAB_SETTINGS_PATH = Path("configs/lab_settings.local.yaml")
DEFAULT_LAB_SETTINGS_PATH = Path("configs/lab_settings.yaml")
ENV_LAB_SETTINGS_PATH = "GENESIS_SETTINGS"


def _reject_unknown_keys(data: dict[str, Any], allowed: frozenset[str], ctx: str) -> None:
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping for {ctx}, got {type(data).__name__}.")
    unknown = sorted(set(data.keys()) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown key(s) in {ctx}: {unknown}")


@dataclass
class ToolsSettings:
    """Runtime I/O & analytics tool defaults (never hashed into scientific config_hash_sha256)."""

    table_format: str = "csv"          # csv | parquet | both | auto
    record_replay: bool = False        # default replay recording for run/branch
    replay_stride: int = 1             # >= 1
    decisions_format: str = "bin"      # bin | jsonl
    track_auto: str | None = None      # None | "none" | "sample:K"
    track_descendants: bool = False
    max_tracked: int = 64              # >= 1
    sql_engine: str = "duckdb"         # duckdb | disabled

    def validate(self) -> None:
        if self.table_format not in VALID_TABLE_FORMATS:
            raise ValueError(
                f"tools.table_format must be one of {VALID_TABLE_FORMATS}, got {self.table_format!r}."
            )
        if not isinstance(self.record_replay, bool):
            raise ValueError("tools.record_replay must be a boolean.")
        if int(self.replay_stride) < 1:
            raise ValueError(f"tools.replay_stride must be >= 1, got {self.replay_stride}.")
        self.replay_stride = int(self.replay_stride)
        if self.decisions_format not in VALID_DECISIONS_FORMATS:
            raise ValueError(
                f"tools.decisions_format must be one of {VALID_DECISIONS_FORMATS}, got {self.decisions_format!r}."
            )
        if self.track_auto is not None:
            parse_track_auto(self.track_auto)
        if not isinstance(self.track_descendants, bool):
            raise ValueError("tools.track_descendants must be a boolean.")
        if int(self.max_tracked) < 1:
            raise ValueError(f"tools.max_tracked must be >= 1, got {self.max_tracked}.")
        self.max_tracked = int(self.max_tracked)
        if self.sql_engine not in VALID_SQL_ENGINES:
            raise ValueError(
                f"tools.sql_engine must be one of {VALID_SQL_ENGINES}, got {self.sql_engine!r}."
            )


@dataclass
class LabSettings:
    """Top-level workspace settings container ready for CLI defaults and v0.3 UI Settings panel."""

    tools: ToolsSettings = field(default_factory=ToolsSettings)
    source_path: str | None = None

    def validate(self) -> None:
        self.tools.validate()

    def to_dict(self) -> dict[str, Any]:
        return {"tools": asdict(self.tools)}

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source_path: str | None = None) -> LabSettings:
        _reject_unknown_keys(data, frozenset({"tools"}), "lab_settings")
        raw_tools = data.get("tools", {})
        if raw_tools is None:
            raw_tools = {}
        allowed_tools = frozenset(f.name for f in fields(ToolsSettings))
        _reject_unknown_keys(raw_tools, allowed_tools, "lab_settings.tools")
        tools = ToolsSettings(**raw_tools)
        settings = cls(tools=tools, source_path=source_path)
        settings.validate()
        return settings

    @classmethod
    def from_yaml(cls, path: str | Path) -> LabSettings:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Lab settings file not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw, source_path=str(p))


def load_lab_settings(path: str | Path | None = None) -> LabSettings:
    """Load LabSettings with priority: explicit `path` > `GENESIS_SETTINGS` env > `configs/lab_settings.local.yaml` > `configs/lab_settings.yaml` > defaults."""
    if path is not None:
        return LabSettings.from_yaml(path)

    env_path = os.environ.get(ENV_LAB_SETTINGS_PATH)
    if env_path:
        return LabSettings.from_yaml(env_path)

    if LOCAL_LAB_SETTINGS_PATH.is_file():
        return LabSettings.from_yaml(LOCAL_LAB_SETTINGS_PATH)

    if DEFAULT_LAB_SETTINGS_PATH.is_file():
        return LabSettings.from_yaml(DEFAULT_LAB_SETTINGS_PATH)

    return LabSettings()


def runtime_capabilities(settings: LabSettings | None = None) -> dict[str, Any]:
    """Return installed optional tool capabilities and active LabSettings (ready for CLI & v0.3 UI)."""
    cfg = settings if settings is not None else load_lab_settings()
    polars_ok = has_polars()
    duckdb_ok = has_duckdb()
    return {
        "settings_source": cfg.source_path,
        "has_polars": polars_ok,
        "has_duckdb": duckdb_ok,
        "parquet_available": polars_ok,
        "sql_enabled": cfg.tools.sql_engine == "duckdb" and duckdb_ok,
        "tools": asdict(cfg.tools),
    }
