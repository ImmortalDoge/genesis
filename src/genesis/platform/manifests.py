"""Epoch-agnostic provenance, hashing, and manifest persistence utilities."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


def get_git_commit() -> str:
    """Return short HEAD git commit hash, or `'not-a-git-repo'` outside a repository."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "not-a-git-repo"


def file_sha256(path: str | Path) -> str | None:
    """Compute SHA-256 hex digest of a file, returning None if the file does not exist."""
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_config_hash(payload: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hash of a JSON-serializable configuration mapping."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def runtime_env_info() -> dict[str, str]:
    """Return lightweight provenance metadata without eagerly importing heavy JIT runtimes."""
    return {
        "python": platform.python_version(),
        "numpy": _pkg_version("numpy"),
        "numba": _pkg_version("numba"),
        "scipy": _pkg_version("scipy"),
        "platform": f"{sys.platform}-{platform.machine()}",
    }


def save_json(data: dict[str, Any], path: str | Path) -> Path:
    """Persist a dictionary to pretty-printed UTF-8 JSON, creating parent directories."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return out


def build_manifest(
    *,
    model_id: str,
    schema_version: str,
    semantics_version: str,
    experiment_id: str,
    config_hash_sha256: str,
    seeds: dict[str, Any] | None = None,
    artifacts: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    limitations: list[str] | None = None,
    extra: dict[str, Any] | None = None,
    lockfile_path: str | Path = "requirements.lock",
) -> dict[str, Any]:
    """Build a standard Genesis provenance manifest usable by any epoch kernel."""
    manifest: dict[str, Any] = {
        "schema_version": schema_version,
        "semantics_version": semantics_version,
        "model_id": model_id,
        "experiment_id": experiment_id,
        "git_commit": get_git_commit(),
        "lockfile_sha256": file_sha256(lockfile_path),
        "env": runtime_env_info(),
        "seeds": dict(seeds) if seeds is not None else {},
        "config_hash_sha256": config_hash_sha256,
        "artifacts": dict(artifacts) if artifacts is not None else {},
        "result": dict(result) if result is not None else {"status": "running"},
        "limitations": list(limitations) if limitations is not None else [],
    }
    if extra:
        manifest.update(extra)
    return manifest
