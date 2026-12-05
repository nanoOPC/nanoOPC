"""Local, read-only layout review over a loopback HTTP connection."""

from __future__ import annotations

import json
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import parse_qs, urlsplit

from nanoopc import _core

_ASSETS = {
    "/": ("index.html", "text/html"),
    "/review.css": ("review.css", "text/css"),
    "/review.js": ("review.js", "text/javascript"),
}
_FORMATS = {".oas": ".oas", ".oasis": ".oas", ".gds": ".gds", ".gdsii": ".gds"}
_MAX_UPLOAD_BYTES = 64 * 1024 * 1024


class ReviewServer(ThreadingHTTPServer):
    """Own the current layout and any files supplied by the browser."""

    def __init__(self, port: int, scratch: Path, layout_path: Path | None = None) -> None:
        self.scratch = scratch
        self.layout_path = layout_path
        self.filename = layout_path.name if layout_path else ""
        self.scene = self._read(layout_path) if layout_path else None
        self._lock = Lock()
        super().__init__(("127.0.0.1", port), _ReviewHandler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"

    @staticmethod
    def _read(path: Path, cell: str | None = None) -> dict[str, Any]:
        return json.loads(_core.read_layout_review_json(str(path), cell))

    def get_scene(self, cell: str | None) -> dict[str, Any] | None:
        with self._lock:
            if self.layout_path and cell and (self.scene is None or self.scene["cell"] != cell):
                self.scene = self._read(self.layout_path, cell)
            if self.scene is None:
                return None
            return {"filename": self.filename, **self.scene}

    def load_upload(self, filename: str, contents: bytes) -> dict[str, Any]:
        suffix = _FORMATS.get(Path(filename).suffix.lower())
        if suffix is None:
            raise ValueError("Choose an OASIS or GDSII layout.")
        with tempfile.NamedTemporaryFile(suffix=suffix, dir=self.scratch, delete=False) as upload:
            path = Path(upload.name)
            upload.write(contents)
        try:
            scene = self._read(path)
        except (OSError, ValueError):
            path.unlink(missing_ok=True)
            raise
        with self._lock:
            if self.layout_path and self.layout_path.parent == self.scratch:
                self.layout_path.unlink(missing_ok=True)
            self.layout_path, self.filename, self.scene = path, filename, scene
        return {"filename": filename, **scene}


class _ReviewHandler(BaseHTTPRequestHandler):
    server: ReviewServer
    timeout = 15

    def _send(self, status: int, payload: bytes, mime: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def _json(self, status: int, payload: Any) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

    def _local_request(self) -> bool:
        if self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}" and self.headers.get(
            "Origin"
        ) in (None, self.server.url):
            return True
        self._json(403, {"error": "Open the review URL printed by nanoOPC."})
        return False

    def do_GET(self) -> None:
        if not self._local_request():
            return
        url = urlsplit(self.path)
        if asset := _ASSETS.get(url.path):
            filename, mime = asset
            content = files("nanoopc").joinpath("_web_assets", filename).read_bytes()
            self._send(200, content, mime)
        elif url.path == "/api/review":
            cell = parse_qs(url.query).get("cell", [None])[0]
            try:
                self._json(200, self.server.get_scene(cell))
            except (OSError, ValueError) as err:
                self._json(400, {"error": str(err)})
        else:
            self._json(404, {"error": "Page not found."})

    def do_POST(self) -> None:
        if not self._local_request():
            return
        url = urlsplit(self.path)
        if url.path != "/api/review":
            self._json(404, {"error": "Page not found."})
            return
        if self.headers.get_content_type() != "application/octet-stream":
            self._json(415, {"error": "Send the layout file as binary data."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= _MAX_UPLOAD_BYTES:
            self._json(413, {"error": "Choose a nonempty layout of up to 64 MiB."})
            return
        filename = parse_qs(url.query).get("filename", [""])[0]
        try:
            contents = self.rfile.read(size)
            if len(contents) != size:
                raise ValueError("The file transfer ended early.")
            self._json(200, self.server.load_upload(filename, contents))
        except (OSError, ValueError) as err:
            self._json(400, {"error": str(err)})
