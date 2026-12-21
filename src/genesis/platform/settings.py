"""Epoch-agnostic workspace & analytics tool settings (`lab_settings.yaml`)."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from genesis.platform.analytics import VALID_TABLE_FORMATS, has_duckdb, has_polars

VALID_SQL_ENGINES: tuple[str, ...] = ("duckdb", "disabled")
LOCAL_LAB_SETTINGS_PATH = Path("configs/lab_settings.local.yaml")
DEFAULT_LAB_SETTINGS_PATH = Path("configs/lab_settings.yaml")
ENV_LAB_SETTINGS_PATH = "GENESIS_SETTINGS"


@dataclass
class PlatformToolsSettings:
    """Epoch-agnostic analytics & storage tool defaults (never hashed into config_hash_sha256)."""

    table_format: str = "csv"          # csv | parquet | both | auto
    sql_engine: str = "duckdb"         # duckdb | disabled

    def validate(self) -> None:
        if self.table_format not in VALID_TABLE_FORMATS:
            raise ValueError(
                f"tools.table_format must be one of {VALID_TABLE_FORMATS}, got {self.table_format!r}."
            )
        if self.sql_engine not in VALID_SQL_ENGINES:
            raise ValueError(
                f"tools.sql_engine must be one of {VALID_SQL_ENGINES}, got {self.sql_engine!r}."
            )


@dataclass
class PlatformSettings:
    """Epoch-agnostic subset of `lab_settings.yaml` for any Genesis kernel."""

    tools: PlatformToolsSettings = field(default_factory=PlatformToolsSettings)
    source_path: str | None = None

    def validate(self) -> None:
        self.tools.validate()

    def to_dict(self) -> dict[str, Any]:
        return {"tools": asdict(self.tools)}

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        *,
        source_path: str | None = None,
        ignore_unknown_tools: bool = True,
    ) -> PlatformSettings:
        if not isinstance(data, dict):
            raise ValueError(f"Expected YAML mapping for lab_settings, got {type(data).__name__}.")
        raw_tools = data.get("tools", {}) or {}
        if not isinstance(raw_tools, dict):
            raise ValueError(f"Expected YAML mapping for lab_settings.tools, got {type(raw_tools).__name__}.")
        allowed = {f.name for f in fields(PlatformToolsSettings)}
        if not ignore_unknown_tools:
            unknown = sorted(set(raw_tools.keys()) - allowed)
            if unknown:
                raise ValueError(f"Unknown key(s) in lab_settings.tools: {unknown}")
        filtered = {k: v for k, v in raw_tools.items() if k in allowed}
        tools = PlatformToolsSettings(**filtered)
        settings = cls(tools=tools, source_path=source_path)
        settings.validate()
        return settings

    @classmethod
    def from_yaml(cls, path: str | Path, *, ignore_unknown_tools: bool = True) -> PlatformSettings:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Lab settings file not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw, source_path=str(p), ignore_unknown_tools=ignore_unknown_tools)


def load_platform_settings(path: str | Path | None = None) -> PlatformSettings:
    """Load epoch-agnostic PlatformSettings with standard workspace priority."""
    if path is not None:
        return PlatformSettings.from_yaml(path)

    env_path = os.environ.get(ENV_LAB_SETTINGS_PATH)
    if env_path:
        return PlatformSettings.from_yaml(env_path)

    if LOCAL_LAB_SETTINGS_PATH.is_file():
        return PlatformSettings.from_yaml(LOCAL_LAB_SETTINGS_PATH)

    if DEFAULT_LAB_SETTINGS_PATH.is_file():
        return PlatformSettings.from_yaml(DEFAULT_LAB_SETTINGS_PATH)

    return PlatformSettings()


def platform_capabilities(settings: PlatformSettings | None = None) -> dict[str, Any]:
    """Return installed optional analytics capabilities and active PlatformSettings."""
    cfg = settings if settings is not None else load_platform_settings()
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
