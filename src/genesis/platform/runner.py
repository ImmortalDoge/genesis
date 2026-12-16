"""Epoch-agnostic resource-bounded parallel SeriesRunner with CSV/Parquet & manifest persistence."""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence, TypeVar

from genesis.platform.analytics import validate_table_format, write_table_artifacts
from genesis.platform.manifests import get_git_commit, save_json
from genesis.platform.settings import load_platform_settings

T_In = TypeVar("T_In")
T_Out = TypeVar("T_Out")

# Default per-worker RAM budget estimate for safe multiprocessing
_EST_WORKER_RAM_MB = 650.0


def compute_safe_workers(
    cpu_frac: float = 0.8,
    max_ram_gb: float = 8.0,
    n_workers: int | None = None,
    *,
    est_worker_ram_mb: float = _EST_WORKER_RAM_MB,
) -> int:
    """Compute worker count bounded by both CPU fraction and total RAM budget."""
    cpus = os.cpu_count() or 2
    max_by_cpu = max(1, int(cpus * cpu_frac))
    max_by_ram = max(1, int((max_ram_gb * 1024.0) // est_worker_ram_mb))
    cap = min(max_by_cpu, max_by_ram)
    if n_workers is not None:
        return max(1, min(n_workers, cap))
    return cap


def _worker_process_init() -> None:
    """Limit per-worker BLAS/OpenMP/Numba threads and lower scheduling priority."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        os.nice(5)
    except OSError:
        pass


@dataclass
class SeriesRunner:
    """Reusable resource-bounded experiment runner with raw table & manifest persistence."""

    out_dir: str | Path
    cpu_frac: float = 0.8
    max_ram_gb: float = 8.0
    n_workers: int | None = None
    table_format: str | None = None
    est_worker_ram_mb: float = _EST_WORKER_RAM_MB
    model_id: str | None = None
    schema_version: str | None = None
    semantics_version: str | None = None

    def _resolve_default_table_format(self) -> str:
        return load_platform_settings().tools.table_format

    def __post_init__(self) -> None:
        if self.table_format is None:
            self.table_format = self._resolve_default_table_format()
        validate_table_format(self.table_format)
        self.out_path = Path(self.out_dir)
        self.out_path.mkdir(parents=True, exist_ok=True)
        self.effective_workers = compute_safe_workers(
            cpu_frac=self.cpu_frac,
            max_ram_gb=self.max_ram_gb,
            n_workers=self.n_workers,
            est_worker_ram_mb=self.est_worker_ram_mb,
        )

    def map(
        self,
        worker_fn: Callable[[T_In], T_Out],
        tasks: Sequence[T_In],
    ) -> tuple[list[T_Out], float]:
        """Execute `worker_fn` across `tasks` in a bounded process pool and return (results, elapsed_sec)."""
        t0 = time.perf_counter()
        if not tasks:
            return [], 0.0
        if self.effective_workers == 1 or len(tasks) == 1:
            res = [worker_fn(t) for t in tasks]
        else:
            with ProcessPoolExecutor(
                max_workers=self.effective_workers,
                initializer=_worker_process_init,
            ) as ex:
                res = list(ex.map(worker_fn, tasks))
        return res, time.perf_counter() - t0

    def save_raw_table(
        self,
        rows: Sequence[dict[str, Any]],
        stem: str = "runs",
        fieldnames: Sequence[str] | None = None,
    ) -> dict[str, str]:
        """Persist raw per-run series table in CSV (default) and/or Parquet (zstd)."""
        return write_table_artifacts(
            rows=rows,
            out_dir=self.out_path,
            stem=stem,
            fmt=self.table_format,
            fieldnames=fieldnames,
        )

    def save_manifest(self, report: dict[str, Any]) -> Path:
        """Enrich report with standard provenance fields and write `series_manifest.json`."""
        if self.schema_version is not None:
            report.setdefault("schema_version", self.schema_version)
        if self.semantics_version is not None:
            report.setdefault("semantics_version", self.semantics_version)
        if self.model_id is not None:
            report.setdefault("model_id", self.model_id)
        report.setdefault("git_commit", get_git_commit())
        report.setdefault("n_workers", self.effective_workers)
        manifest_path = self.out_path / "series_manifest.json"
        save_json(report, manifest_path)
        return manifest_path
