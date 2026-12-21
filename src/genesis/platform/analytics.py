"""Optional analytics storage layer (CSV default + Parquet zstd via Polars + DuckDB SQL).

Shared across all Genesis epochs (`genesis.platform`), strictly decoupled from Epoch 1 core:
- Base `.venv` requires NO `polars` or `duckdb`; CSV remains the universal zero-extra fallback.
- When `genesis[analytics]` is installed, tables can be written to zstd-compressed Parquet
  via Polars and queried across runs via DuckDB.
"""

from __future__ import annotations

import csv
import importlib.util
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

VALID_TABLE_FORMATS = ("csv", "parquet", "both", "auto")


def has_polars() -> bool:
    """Return True if optional dependency `polars` is importable."""
    return importlib.util.find_spec("polars") is not None


def has_duckdb() -> bool:
    """Return True if optional dependency `duckdb` is importable."""
    return importlib.util.find_spec("duckdb") is not None


def _require_polars() -> Any:
    try:
        import polars as pl
    except ImportError as exc:
        raise ImportError(
            "Polars is required for Parquet support. Install optional analytics extras: "
            '`pip install "genesis[analytics]"` (or `pip install "polars>=1.30" "duckdb>=1.2"`).'
        ) from exc
    return pl


def _require_duckdb() -> Any:
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError(
            "DuckDB is required for SQL analytics queries. Install optional analytics extras: "
            '`pip install "genesis[analytics]"` (or `pip install "polars>=1.30" "duckdb>=1.2"`).'
        ) from exc
    return duckdb


def _sanitize_row_for_parquet(row: dict[str, Any]) -> dict[str, Any]:
    """Convert empty-string missing markers (used in CSV columns) to None."""
    out: dict[str, Any] = {}
    for k, v in row.items():
        if v == "":
            out[k] = None
        else:
            out[k] = v
    return out


def write_table_csv(
    rows: Sequence[dict[str, Any]],
    path: str | Path,
    fieldnames: Sequence[str] | None = None,
) -> Path:
    """Write a sequence of flat dictionaries to UTF-8 CSV (always available without extras)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        if rows:
            keys: list[str] = []
            seen: set[str] = set()
            for r in rows:
                for k in r.keys():
                    if k not in seen:
                        seen.add(k)
                        keys.append(k)
            cols = keys
        else:
            cols = []
    else:
        cols = list(fieldnames)

    with open(out, "w", newline="", encoding="utf-8") as f:
        if cols:
            writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    return out


def validate_table_format(fmt: str) -> None:
    """Validate table format name and fail fast if Parquet is requested without Polars."""
    if fmt not in VALID_TABLE_FORMATS:
        raise ValueError(f"Unsupported table format {fmt!r}; expected one of {VALID_TABLE_FORMATS}.")
    if fmt in ("parquet", "both"):
        _require_polars()


def write_table_parquet(
    rows: Sequence[dict[str, Any]],
    path: str | Path,
    fieldnames: Sequence[str] | None = None,
    compression: str = "zstd",
) -> Path:
    """Write a sequence of flat dictionaries to Parquet (zstd) using optional Polars."""
    pl = _require_polars()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is not None:
        cols = list(fieldnames)
        clean_rows = [
            {c: (None if r.get(c) == "" else r.get(c)) for c in cols}
            for r in rows
        ]
    else:
        cols = None
        clean_rows = [_sanitize_row_for_parquet(r) for r in rows]

    if clean_rows:
        df = pl.DataFrame(clean_rows, infer_schema_length=len(clean_rows))
        if cols is not None:
            df = df.select(cols)
    else:
        df = pl.DataFrame({c: [] for c in (cols or [])})
    df.write_parquet(out, compression=compression)
    return out


def write_table_artifacts(
    rows: Sequence[dict[str, Any]],
    out_dir: str | Path,
    stem: str = "results",
    fmt: str = "csv",
    fieldnames: Sequence[str] | None = None,
    compression: str = "zstd",
) -> dict[str, str]:
    """Write tabular artifacts respecting ADR-0001 C4 dependency policy.

    Formats:
      - `csv` (default): writes `<stem>.csv` only (no optional deps needed).
      - `parquet`: writes `<stem>.parquet` (zstd, requires Polars).
      - `both`: writes both `<stem>.csv` and `<stem>.parquet` (requires Polars).
      - `auto`: always writes `<stem>.csv`, and also writes `<stem>.parquet` if Polars is installed.
    Returns mapping of written artifact keys (`"csv"`, `"parquet"`) to relative filenames.
    """
    validate_table_format(fmt)

    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}

    if fmt in ("csv", "both", "auto"):
        csv_name = f"{stem}.csv"
        write_table_csv(rows, base / csv_name, fieldnames=fieldnames)
        written["csv"] = csv_name

    if fmt in ("parquet", "both") or (fmt == "auto" and has_polars()):
        pq_name = f"{stem}.parquet"
        write_table_parquet(rows, base / pq_name, fieldnames=fieldnames, compression=compression)
        written["parquet"] = pq_name

    return written


def read_table(path: str | Path) -> list[dict[str, Any]]:
    """Read a `.csv` or `.parquet` table into a list of dictionaries."""
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        pl = _require_polars()
        return pl.read_parquet(p).to_dicts()
    with open(p, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@contextmanager
def duckdb_session() -> Iterator[Any]:
    """Open a reusable in-memory DuckDB connection to amortize ~8-9 ms connection startup across queries."""
    duckdb = _require_duckdb()
    con = duckdb.connect(database=":memory:")
    try:
        yield con
    finally:
        con.close()


def query_parquet_duckdb(
    sql: str,
    params: Sequence[Any] | None = None,
    *,
    con: Any | None = None,
) -> list[dict[str, Any]]:
    """Execute an ad-hoc SQL query via DuckDB (optional genesis[analytics]) and return rows as dicts."""
    if con is not None:
        rel = con.execute(sql, list(params)) if params is not None else con.execute(sql)
        cols = [desc[0] for desc in (rel.description or [])]
        return [dict(zip(cols, row)) for row in rel.fetchall()]

    with duckdb_session() as owned_con:
        rel = owned_con.execute(sql, list(params)) if params is not None else owned_con.execute(sql)
        cols = [desc[0] for desc in (rel.description or [])]
        return [dict(zip(cols, row)) for row in rel.fetchall()]
