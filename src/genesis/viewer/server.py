"""Local read-only HTTP server for Genesis v0.2 Offline Web Viewer (stdlib only)."""

from __future__ import annotations

import gzip
import importlib.resources
import json
import math
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from genesis import REPLAY_FORMAT_VERSION
from genesis.analytics import read_table
from genesis.replay import IncompatibleReplayError
from genesis.settings import runtime_capabilities
from genesis.storage import METRICS_COLUMNS

EXPLICIT_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".jsonl": "application/x-ndjson; charset=utf-8",
    ".bin": "application/octet-stream",
    ".svg": "image/svg+xml",
}

ALLOWED_BIN_NAMES = frozenset({"static", "roster", "frames", "decisions", "ext_replay"})

_INT_METRIC_COLS = frozenset(
    {
        "tick",
        "n_alive",
        "births",
        "deaths_starvation",
        "deaths_age",
        "deaths_load",
        "deaths_ext",
        "act_forage",
        "act_move",
        "act_reproduce",
        "act_share",
        "act_rest",
        "share_events",
        "death_age_sum",
        "active_lineages",
        "mate_pairs",
        "ext_virology_n_active",
        "ext_virology_n_latent",
        "ext_virology_n_erv",
        "ext_virology_env_cells_pos",
        "ext_virology_cum_infections",
        "ext_virology_cum_recoveries",
        "ext_virology_cum_erv",
        "ext_genetics_ext_fixed_lethal_loci",
        "ext_genetics_ext_fixed_mild_loci",
        "ext_genetics_ext_min_load_lethal",
        "ext_genetics_ext_min_load_mild",
        "ext_genetics_ext_min_load_total",
    }
)


def _static_root_dir() -> Path:
    try:
        res = importlib.resources.files("genesis") / "viewer" / "static"
        candidate = Path(str(res))
        if candidate.is_dir():
            return candidate.resolve()
    except Exception:
        pass
    return (Path(__file__).resolve().parent / "static").resolve()


def _validate_run_dir(run_dir: str | Path) -> tuple[Path, dict[str, Any]]:
    p = Path(run_dir).resolve()
    meta_path = p / "replay" / "replay_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"Replay not found in {run_dir}. Re-run with: genesis run ... --record-replay"
        )
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    ver = meta.get("replay_format_version")
    if ver != REPLAY_FORMAT_VERSION:
        raise IncompatibleReplayError(
            f"Replay in {run_dir} has replay_format_version={ver!r}, expected {REPLAY_FORMAT_VERSION!r}."
        )
    return p, meta


def _client_accepts_gzip(header_val: str | None) -> bool:
    """RFC-compliant check whether Accept-Encoding allows gzip (q > 0)."""
    if not header_val:
        return False
    for raw_item in header_val.split(","):
        parts = [seg.strip().lower() for seg in raw_item.split(";")]
        if not parts:
            continue
        enc = parts[0]
        if enc not in ("gzip", "*"):
            continue
        q = 1.0
        for param in parts[1:]:
            if param.startswith("q="):
                try:
                    q = float(param[2:])
                except ValueError:
                    q = 0.0
        if enc == "gzip":
            return q > 0.0
        if enc == "*" and q > 0.0:
            return True
    return False


def _sanitize_metric_value(col: str, raw: Any) -> int | float | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        return int(raw)
    if col in _INT_METRIC_COLS:
        try:
            fv = float(raw)
            if not math.isfinite(fv):
                return None
            return int(fv)
        except (ValueError, TypeError):
            return None
    try:
        fv = float(raw)
        return fv if math.isfinite(fv) else None
    except (ValueError, TypeError):
        return None


def load_columnar_metrics_json_bytes(run_dir: Path) -> bytes:
    """Read metrics.csv (or metrics.parquet per C4) and return strict RFC JSON bytes (allow_nan=False)."""
    pq_path = run_dir / "metrics.parquet"
    csv_path = run_dir / "metrics.csv"
    if pq_path.is_file():
        src_path = pq_path
    elif csv_path.is_file():
        src_path = csv_path
    else:
        empty = {c: [] for c in METRICS_COLUMNS}
        return json.dumps(empty, allow_nan=False, separators=(",", ":")).encode("utf-8")

    rows = read_table(src_path)
    if not rows:
        cols: dict[str, list[Any]] = {c: [] for c in METRICS_COLUMNS}
    else:
        col_names = list(rows[0].keys())
        cols = {c: [_sanitize_metric_value(c, r.get(c)) for r in rows] for c in col_names}
    return json.dumps(cols, allow_nan=False, separators=(",", ":")).encode("utf-8")


class ViewerHTTPServer(ThreadingHTTPServer):
    """Read-only ThreadingHTTPServer bound to 127.0.0.1 holding validated run paths."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        run_slots: dict[str, Path],
        run_metas: dict[str, dict[str, Any]],
        static_root: Path,
    ) -> None:
        self.run_slots = run_slots
        self.run_metas = run_metas
        self.static_root = static_root.resolve()
        super().__init__(server_address, _ViewerRequestHandler)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}/"


class _ViewerRequestHandler(BaseHTTPRequestHandler):
    server: ViewerHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:
        # Keep terminal quiet unless explicitly debugging
        return

    def _send_method_not_allowed(self) -> None:
        body = b'{"error":"Method not allowed (read-only viewer)"}'
        self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
        self.send_header("Allow", "GET, HEAD")
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        self._send_method_not_allowed()

    def do_PUT(self) -> None:
        self._send_method_not_allowed()

    def do_DELETE(self) -> None:
        self._send_method_not_allowed()

    def do_PATCH(self) -> None:
        self._send_method_not_allowed()

    def do_OPTIONS(self) -> None:
        self._send_method_not_allowed()

    def do_HEAD(self) -> None:
        self._handle_read(head_only=True)

    def do_GET(self) -> None:
        self._handle_read(head_only=False)

    def _send_bytes(
        self,
        body: bytes,
        *,
        status: int = 200,
        content_type: str = "application/octet-stream",
        extra_headers: dict[str, str] | None = None,
        head_only: bool = False,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if not head_only:
            self.wfile.write(body)

    def _send_error_json(self, status: int, message: str, *, head_only: bool = False) -> None:
        body = json.dumps({"error": message}, allow_nan=False).encode("utf-8")
        self._send_bytes(
            body,
            status=status,
            content_type="application/json; charset=utf-8",
            extra_headers={"Cache-Control": "no-store"},
            head_only=head_only,
        )

    def _handle_read(self, *, head_only: bool) -> None:
        raw_path = urllib.parse.urlsplit(self.path).path
        decoded = urllib.parse.unquote(raw_path)

        # Reject path traversal or null bytes immediately
        if "\x00" in decoded or ".." in decoded.split("/") or "\\" in decoded:
            self._send_error_json(HTTPStatus.FORBIDDEN, "Forbidden path", head_only=head_only)
            return

        if decoded.startswith("/api/"):
            self._handle_api(decoded, head_only=head_only)
            return

        self._handle_static(decoded, head_only=head_only)

    def _handle_static(self, path: str, *, head_only: bool) -> None:
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        root = self.server.static_root
        target = (root / rel).resolve()
        if not target.is_relative_to(root):
            self._send_error_json(HTTPStatus.FORBIDDEN, "Forbidden static path", head_only=head_only)
            return
        if not target.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, "Not found", head_only=head_only)
            return

        ctype = EXPLICIT_MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
        body = target.read_bytes()
        self._send_bytes(
            body,
            status=HTTPStatus.OK,
            content_type=ctype,
            extra_headers={"Cache-Control": "no-cache"},
            head_only=head_only,
        )

    def _handle_api(self, path: str, *, head_only: bool) -> None:
        no_store = {"Cache-Control": "no-store"}

        if path == "/api/capabilities":
            self._send_bytes(
                json.dumps(runtime_capabilities(), allow_nan=False).encode("utf-8"),
                content_type="application/json; charset=utf-8",
                extra_headers=no_store,
                head_only=head_only,
            )
            return

        if path == "/api/config":
            runs_info: dict[str, Any] = {}
            for slot, run_dir in self.server.run_slots.items():
                m = self.server.run_metas[slot]
                runs_info[slot] = {
                    "slot": slot,
                    "dir_name": run_dir.name,
                    "experiment_id": m.get("experiment_id", run_dir.name),
                    "branch_name": m.get("branch_name", slot),
                    "decisions_format": m.get("decisions_format", "bin"),
                }
            payload = {
                "mode": "compare" if "b" in self.server.run_slots else "single",
                "replay_format_version": REPLAY_FORMAT_VERSION,
                "runs": runs_info,
            }
            self._send_bytes(
                json.dumps(payload, allow_nan=False).encode("utf-8"),
                content_type="application/json; charset=utf-8",
                extra_headers=no_store,
                head_only=head_only,
            )
            return

        parts = [p for p in path.split("/") if p]
        # Expected: ["api", "runs", slot, resource]
        if len(parts) != 4 or parts[0] != "api" or parts[1] != "runs":
            self._send_error_json(HTTPStatus.NOT_FOUND, "Unknown API endpoint", head_only=head_only)
            return

        slot, resource = parts[2], parts[3]
        if slot not in self.server.run_slots:
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown run slot {slot!r}", head_only=head_only)
            return

        run_dir = self.server.run_slots[slot]
        replay_dir = run_dir / "replay"

        if resource == "meta.json":
            meta_file = replay_dir / "replay_meta.json"
            if not meta_file.is_file():
                self._send_error_json(HTTPStatus.NOT_FOUND, "Missing replay_meta.json", head_only=head_only)
                return
            self._send_bytes(
                meta_file.read_bytes(),
                content_type="application/json; charset=utf-8",
                extra_headers=no_store,
                head_only=head_only,
            )
            return

        if resource == "metrics.json":
            try:
                body = load_columnar_metrics_json_bytes(run_dir)
            except ImportError as exc:
                self._send_error_json(
                    HTTPStatus.NOT_IMPLEMENTED,
                    f"{exc} (Install genesis[analytics] or re-run with --format csv)",
                    head_only=head_only,
                )
                return
            self._send_bytes(
                body,
                content_type="application/json; charset=utf-8",
                extra_headers=no_store,
                head_only=head_only,
            )
            return

        if resource == "chronicle.jsonl":
            ch_file = run_dir / "chronicle.jsonl"
            body = ch_file.read_bytes() if ch_file.is_file() else b""
            self._send_bytes(
                body,
                content_type="application/x-ndjson; charset=utf-8",
                extra_headers=no_store,
                head_only=head_only,
            )
            return

        if resource == "decisions.jsonl":
            dec_file = replay_dir / "decisions.jsonl"
            if not dec_file.is_file():
                self._send_error_json(HTTPStatus.NOT_FOUND, "decisions.jsonl not present", head_only=head_only)
                return
            self._send_bytes(
                dec_file.read_bytes(),
                content_type="application/x-ndjson; charset=utf-8",
                extra_headers=no_store,
                head_only=head_only,
            )
            return

        if resource.endswith(".bin"):
            stem = resource[:-4]
            if stem not in ALLOWED_BIN_NAMES:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown binary resource {resource!r}", head_only=head_only)
                return
            gz_path = replay_dir / f"{stem}.bin.gz"
            if not gz_path.is_file():
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Missing {stem}.bin.gz", head_only=head_only)
                return

            accepts_gz = _client_accepts_gzip(self.headers.get("Accept-Encoding"))
            if accepts_gz:
                compressed = gz_path.read_bytes()
                self._send_bytes(
                    compressed,
                    content_type="application/octet-stream",
                    extra_headers={
                        "Cache-Control": "no-store",
                        "Content-Encoding": "gzip",
                        "Vary": "Accept-Encoding",
                    },
                    head_only=head_only,
                )
            else:
                with gzip.open(gz_path, "rb") as f:
                    decompressed = f.read()
                self._send_bytes(
                    decompressed,
                    content_type="application/octet-stream",
                    extra_headers={
                        "Cache-Control": "no-store",
                        "Vary": "Accept-Encoding",
                    },
                    head_only=head_only,
                )
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown resource {resource!r}", head_only=head_only)


def create_viewer_server(
    run_a: str | Path,
    run_b: str | Path | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> ViewerHTTPServer:
    """Validate replay directories and instantiate a read-only ViewerHTTPServer."""
    path_a, meta_a = _validate_run_dir(run_a)
    slots: dict[str, Path] = {"a": path_a}
    metas: dict[str, dict[str, Any]] = {"a": meta_a}
    if run_b is not None:
        path_b, meta_b = _validate_run_dir(run_b)
        slots["b"] = path_b
        metas["b"] = meta_b
    return ViewerHTTPServer((host, int(port)), slots, metas, _static_root_dir())


def serve_viewer(
    run_a: str | Path,
    run_b: str | Path | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    open_browser: bool = True,
) -> None:
    """Start local read-only HTTP server for Genesis Offline Web Viewer and block until Ctrl+C."""
    srv = create_viewer_server(run_a, run_b, host=host, port=port)
    mode_str = "A/B Compare" if run_b is not None else "Single Run"
    print(f"Genesis v0.2 Offline Viewer ({mode_str}) serving at {srv.url}")
    print(f"  Run A: {srv.run_slots['a']}")
    if "b" in srv.run_slots:
        print(f"  Run B: {srv.run_slots['b']}")
    print("Press Ctrl+C to stop.")
    if open_browser:
        try:
            webbrowser.open(srv.url)
        except Exception:
            pass
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nViewer stopped.")
    finally:
        srv.server_close()
