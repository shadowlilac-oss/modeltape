"""Real TensorBoard TBPlugin & TBLoader WSGI endpoints for ModelTape XProf."""

from __future__ import annotations

import gzip
import json
import mimetypes
import os
import urllib.parse
from pathlib import Path
from typing import Any, Callable

from modeltape.profile.server.store import (
    PROFILE_FILENAME,
    ProfileStore,
    build_overview_response,
    build_precision_hw_response,
    build_trace_response,
)

# Strictly ZERO torch / tensorflow / jax imports!
# Gracefully import ONLY tensorboard.plugins.base_plugin & werkzeug when inside TensorBoard.
try:
    from tensorboard.plugins import base_plugin  # type: ignore
    _TBPluginBase: type = base_plugin.TBPlugin
    _TBLoaderBase: type = base_plugin.TBLoader
    _HAS_TENSORBOARD = True
except ImportError:
    base_plugin = None
    _TBPluginBase = object
    _TBLoaderBase = object
    _HAS_TENSORBOARD = False

try:
    from werkzeug import wrappers as _wz_wrappers  # type: ignore
    _HAS_WERKZEUG = True
except ImportError:
    _wz_wrappers = None
    _HAS_WERKZEUG = False

PLUGIN_NAME = "modeltape_xprof"
PLUGIN_VERSION = "0.1.0"
STATIC_DIR = Path(__file__).resolve().parents[1] / "static"

API_ENDPOINTS: tuple[str, ...] = (
    "version", "runs", "run", "overview", "precision_hw", "op_profile",
    "roofline", "trace", "memory", "graph", "input_pipeline",
)

_CONTENT_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
}


class _SimpleRequest:
    """Minimal WSGI request wrapper used when Werkzeug is not installed."""

    def __init__(self, environ: dict[str, Any]) -> None:
        self.environ = environ
        self.method = environ.get("REQUEST_METHOD", "GET")
        self.path = environ.get("PATH_INFO", "/")
        parsed = urllib.parse.parse_qs(environ.get("QUERY_STRING", ""), keep_blank_values=True)
        self.args: dict[str, str] = {k: v[0] for k, v in parsed.items() if v}
        self.headers: dict[str, str] = {"Accept-Encoding": environ.get("HTTP_ACCEPT_ENCODING", "")}


def _make_response(
    body: Any,
    content_type: str,
    status: int = 200,
    *,
    allow_gzip: bool = True,
    accept_encoding: str = "",
) -> tuple[str, list[tuple[str, str]], bytes]:
    if content_type.startswith("application/json") and not isinstance(body, (bytes, str)):
        body = json.dumps(body, separators=(",", ":"))
    raw = body.encode("utf-8") if isinstance(body, str) else bytes(body)

    status_texts = {
        200: "200 OK", 400: "400 Bad Request", 403: "403 Forbidden",
        404: "404 Not Found", 500: "500 Internal Server Error",
    }
    status_line = status_texts.get(status, f"{status} OK")
    headers: list[tuple[str, str]] = [
        ("Content-Type", content_type),
        ("X-Content-Type-Options", "nosniff"),
        ("Cache-Control", "no-cache"),
    ]
    if allow_gzip and "gzip" in accept_encoding.lower() and len(raw) > 1024:
        raw = gzip.compress(raw, compresslevel=5)
        headers.append(("Content-Encoding", "gzip"))
    headers.append(("Content-Length", str(len(raw))))
    return status_line, headers, raw


def _wrap_wsgi(handler: Callable[[Any], tuple[str, list[tuple[str, str]], bytes]]):
    """Wrap a handler as a standard WSGI app (using Werkzeug if available, else pure PEP-3333)."""
    if _HAS_WERKZEUG and _wz_wrappers is not None:
        @_wz_wrappers.Request.application
        def _app(request: Any) -> Any:
            status_line, headers, raw = handler(request)
            code = int(status_line.split(" ", 1)[0])
            resp = _wz_wrappers.Response(raw, status=code)
            for k, v in headers:
                if k.lower() != "content-length":
                    resp.headers[k] = v
            return resp
        return _app

    def _pure_wsgi(environ: dict[str, Any], start_response: Callable[..., Any]) -> list[bytes]:
        status_line, headers, raw = handler(_SimpleRequest(environ))
        start_response(status_line, headers)
        return [raw]

    return _pure_wsgi


class ModelTapeXProfPlugin(_TBPluginBase):
    """TensorBoard plugin implementing XProf-quality GB10 SM121A profiling & Model Graph explorer."""

    plugin_name = PLUGIN_NAME

    def __init__(self, context: Any) -> None:
        logdir = getattr(context, "logdir", None)
        if not logdir and hasattr(context, "flags"):
            logdir = getattr(context.flags, "logdir", ".")
        self.logdir = str(logdir or ".")
        self.store = ProfileStore(self.logdir)

    def is_active(self) -> bool:
        """Return True iff at least one `modeltape_profile.json` exists under logdir."""
        return bool(self.store.discover_runs())

    def frontend_metadata(self) -> Any:
        if _HAS_TENSORBOARD and base_plugin is not None:
            return base_plugin.FrontendMetadata(es_module_path="/index.js", tab_name="ModelTape XProf")
        return {"es_module_path": "/index.js", "tab_name": "ModelTape XProf"}

    def _read_static(self, rel_path: str) -> tuple[bytes, str] | None:
        clean = rel_path.lstrip("/") or "index.html"
        base = os.path.abspath(str(STATIC_DIR))
        target = os.path.abspath(os.path.join(base, clean))
        try:
            if os.path.commonpath([base, target]) != base:
                return None
        except ValueError:
            return None
        p = Path(target)
        if not p.is_file():
            return None
        ctype = _CONTENT_TYPES.get(p.suffix.lower()) or mimetypes.guess_type(str(p))[0] or "application/octet-stream"
        return p.read_bytes(), ctype

    def _handle_static(self, rel_path: str, req: Any) -> tuple[str, list[tuple[str, str]], bytes]:
        res = self._read_static(rel_path)
        if res is None:
            return _make_response({"error": f"Static asset not found: {rel_path}"}, "application/json", status=404)
        raw, ctype = res
        ae = req.headers.get("Accept-Encoding", "") if hasattr(req, "headers") else ""
        return _make_response(raw, ctype, status=200, allow_gzip=True, accept_encoding=ae)

    def _handle_api(self, endpoint: str, req: Any) -> tuple[str, list[tuple[str, str]], bytes]:
        ae = req.headers.get("Accept-Encoding", "") if hasattr(req, "headers") else ""
        args = getattr(req, "args", {}) or {}

        if endpoint == "version":
            return _make_response(
                {
                    "plugin": PLUGIN_NAME, "version": PLUGIN_VERSION,
                    "tensorboard_installed": _HAS_TENSORBOARD,
                    "hardware": "NVIDIA Grace-Blackwell GB10 (SM121A)",
                },
                "application/json", accept_encoding=ae,
            )
        if endpoint == "runs":
            return _make_response({"runs": self.store.list_runs_summary()}, "application/json", accept_encoding=ae)

        run_id = args.get("run", "")
        step_param = args.get("step", "all")
        data = self.store.load_run(run_id)
        if data is None:
            return _make_response(
                {"error": "No profile run found", "requested_run": run_id, "available_runs": list(self.store.discover_runs())},
                "application/json", status=404, accept_encoding=ae,
            )

        handlers: dict[str, Callable[[], Any]] = {
            "run": lambda: data,
            "overview": lambda: build_overview_response(data, step_param),
            "precision_hw": lambda: build_precision_hw_response(data, step_param),
            "op_profile": lambda: data.get("op_profile", {}),
            "roofline": lambda: data.get("roofline", {}),
            "trace": lambda: build_trace_response(data, step_param),
            "memory": lambda: data.get("memory", {}),
            "graph": lambda: data.get("graph", {}),
            "input_pipeline": lambda: data.get("input_pipeline", {}),
        }
        fn = handlers.get(endpoint)
        if fn is None:
            return _make_response({"error": f"Unknown API endpoint: {endpoint}"}, "application/json", status=404)
        return _make_response(fn(), "application/json", accept_encoding=ae)

    def get_plugin_apps(self) -> dict[str, Any]:
        """Return TensorBoard WSGI route table for all static UI assets and JSON data endpoints."""
        routes: dict[str, Any] = {
            "/": _wrap_wsgi(lambda req: self._handle_static("index.html", req)),
        }
        for ep in API_ENDPOINTS:
            routes[f"/api/{ep}"] = _wrap_wsgi(lambda req, _ep=ep: self._handle_api(_ep, req))
        # Recursively register every file under static/ (styles/*, views/*, views/graph/*) for TensorBoard's exact-path router
        if STATIC_DIR.is_dir():
            for fp in sorted(STATIC_DIR.rglob("*")):
                if fp.is_file() and not fp.name.startswith("."):
                    rel = fp.relative_to(STATIC_DIR).as_posix()
                    routes[f"/{rel}"] = _wrap_wsgi(lambda req, _rel=rel: self._handle_static(_rel, req))
        return routes


class ModelTapeXProfPluginLoader(_TBLoaderBase):
    """TensorBoard TBLoader entry point registered under `tensorboard_plugins`."""

    def load(self, context: Any) -> ModelTapeXProfPlugin:
        return ModelTapeXProfPlugin(context)


# Backwards-compatible convenience re-exports for callers importing from modeltape.profile.server.tb_plugin
def create_standalone_server(logdir: str | Path, *, host: str = "127.0.0.1", port: int = 6007):
    from modeltape.profile.server.http_server import create_standalone_server as _create
    return _create(logdir, host=host, port=port)


def serve(logdir: str | Path, *, host: str = "127.0.0.1", port: int = 6007, quiet: bool = False) -> None:
    from modeltape.profile.server.http_server import serve as _serve
    _serve(logdir, host=host, port=port, quiet=quiet)


__all__ = [
    "API_ENDPOINTS", "PLUGIN_NAME", "PLUGIN_VERSION", "PROFILE_FILENAME", "STATIC_DIR",
    "ModelTapeXProfPlugin", "ModelTapeXProfPluginLoader", "ProfileStore",
    "create_standalone_server", "serve",
]

if __name__ == "__main__":
    from modeltape.profile.server.http_server import _main
    _main()
