"""Zero-dependency standalone HTTP preview server & CLI for ModelTape XProf."""

from __future__ import annotations

import argparse
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from modeltape.profile.server.tb_plugin import (
    API_ENDPOINTS,
    PLUGIN_NAME,
    ModelTapeXProfPlugin,
    _SimpleRequest,
)


class _DummyContext:
    def __init__(self, logdir: str | Path) -> None:
        self.logdir = str(logdir)


def create_standalone_server(
    logdir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 6007,
) -> tuple[ThreadingHTTPServer, ModelTapeXProfPlugin]:
    """Create a threaded zero-dependency HTTP server backed by ModelTapeXProfPlugin."""
    plugin = ModelTapeXProfPlugin(_DummyContext(logdir))
    api_map = {f"/api/{ep}": ep for ep in API_ENDPOINTS}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path or "/"
            tb_pref = f"/data/plugin/{PLUGIN_NAME}"
            if path.startswith(tb_pref):
                path = path[len(tb_pref):] or "/"
            req = _SimpleRequest({
                "REQUEST_METHOD": "GET",
                "PATH_INFO": path,
                "QUERY_STRING": parsed.query,
                "HTTP_ACCEPT_ENCODING": self.headers.get("Accept-Encoding", ""),
            })
            if path in api_map:
                status_line, headers, raw = plugin._handle_api(api_map[path], req)
            else:
                rel = "index.html" if path == "/" else path.lstrip("/")
                status_line, headers, raw = plugin._handle_static(rel, req)

            code = int(status_line.split(" ", 1)[0])
            self.send_response(code)
            for k, v in headers:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((host, int(port)), _Handler)
    return server, plugin


def serve(
    logdir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 6007,
    quiet: bool = False,
) -> None:
    """Start the standalone ModelTape XProf preview UI server (blocking until Ctrl+C)."""
    server, plugin = create_standalone_server(logdir, host=host, port=port)
    actual_port = server.server_address[1]
    if not quiet:
        runs = plugin.store.list_runs_summary()
        print(f"ModelTape XProf UI listening at http://{host}:{actual_port}/ ({len(runs)} run(s) in {logdir})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _main() -> None:
    ap = argparse.ArgumentParser(description="ModelTape XProf standalone UI server for GB10 SM121A profiles")
    ap.add_argument("--logdir", type=str, required=True, help="Directory containing modeltape_profile.json run folders")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=6007)
    args = ap.parse_args()
    serve(args.logdir, host=args.host, port=args.port)


if __name__ == "__main__":
    _main()
