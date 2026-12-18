"""Local history-aware pencil editor API."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
import logging
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlsplit

from .core import Drawing, FieldError, LAYERS, canonical, require
from .operator import DEMO_PROMPT, apply_edit, export, generate
from .project import LIMIT, Store
from .render import Renderer, encode_image

STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/studio.css": ("studio.css", "text/css; charset=utf-8"),
          "/studio.js": ("studio.js", "text/javascript; charset=utf-8")}
MIME = {"png": "image/png", "pdf": "application/pdf", "svg": "image/svg+xml", "json": "application/json"}
LOG = logging.getLogger(__name__)


def info(snapshot):
    drawing = snapshot.drawing
    return {"id": snapshot.identity, "drawing_id": drawing.identity, "parent": snapshot.parent,
            "action": snapshot.action, "engine": drawing.engine, "scene": drawing.to_dict()["scene"],
            "strokes": [{"id": s.id, "layer": s.layer, "pressure": s.pressure, "frame": s.frame,
                         "subject": s.subject} for s in drawing.strokes],
            "patches": len(drawing.patches), "layer_order": list(LAYERS)}


def serve(directory, port, engine=None, host="127.0.0.1"):
    store = Store(Path(directory))
    renderer = Renderer()
    concurrency = threading.BoundedSemaphore(2)
    generation_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(18)

        def log_message(self, template, *args):
            LOG.debug(template, *args)

        def respond(self, data, typ="application/json", status=200, *, filename=None, immutable=False):
            self.send_response(status)
            self.send_header("Content-Type", typ)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "private, max-age=86400, immutable" if immutable else "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
            self.send_header("X-Content-Type-Options", "nosniff")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(data)

        def error(self, status, code, message):
            self.respond(canonical({"error": {"code": code, "message": message}}), status=status)

        def body(self):
            content_type = self.headers.get_content_type()
            size = int(self.headers.get("Content-Length", "0"))
            require(content_type == "application/json" and 0 < size <= LIMIT, "body", "Require a bounded JSON request.")
            value = json.loads(self.rfile.read(size))
            require(isinstance(value, dict), "body", "Require a JSON object.")
            return value

        def guarded(self, operation):
            try:
                actual = self.headers.get("Host", "")
                allowed = {f"localhost:{httpd.server_port}", f"127.0.0.1:{httpd.server_port}"}
                require(actual in allowed, "host", "Use the local editor URL.")
                origin = self.headers.get("Origin")
                if origin is not None:
                    require(origin == f"http://{actual}", "origin", "Cross-origin editor requests are disabled.")
                if self.path.partition("?")[0] in STATIC or self.path in ("/api/config", "/favicon.ico"):
                    operation()
                    return
                if not concurrency.acquire(blocking=False):
                    self.error(503, "busy", "Two requests are running. Retry shortly.")
                    return
                try:
                    operation()
                finally:
                    concurrency.release()
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return
            except FieldError as exc:
                status = 404 if exc.code == "snapshot_missing" else 400
                self.error(status, exc.code, str(exc))
            except (KeyError, ValueError, TypeError, RecursionError):
                self.error(400, "input", "Malformed editor request.")
            except Exception:
                LOG.exception("Editor request failed")
                self.error(500, "internal", "Editor request failed. See the local server log.")

        def do_GET(self):
            self.guarded(self.get)

        def do_POST(self):
            self.guarded(self.post)

        def get(self):
            url = urlsplit(self.path)
            if url.path in STATIC:
                name, typ = STATIC[url.path]
                self.respond(files("graphite_field").joinpath("web", name).read_bytes(), typ)
                return
            if url.path == "/favicon.ico":
                self.respond(b"", "image/x-icon", status=204)
                return
            if url.path == "/api/config":
                self.respond(canonical({"demo_prompt": DEMO_PROMPT, "engine": engine.identity if engine else "reference",
                                        "max_patches": 24, "version": 1}))
                return
            pieces = url.path.strip("/").split("/")
            if pieces[:2] != ["api", "snapshot"] or len(pieces) not in (3, 4):
                self.error(404, "route", "Unknown editor path.")
                return
            snapshot = store.get(pieces[2])
            if len(pieces) == 3:
                self.respond(canonical(info(snapshot)))
                return
            operation = pieces[3]
            if operation == "history":
                self.respond(canonical(store.lineage(snapshot.identity)))
                return
            params = parse_qs(url.query, max_num_fields=10, keep_blank_values=True)
            width = int(params.get("w", ["850"])[0])
            height = int(params.get("h", ["680"])[0])
            frame = int(params["frame"][0]) if "frame" in params else None
            layers = [part for part in params["layers"][0].split(",") if part] if "layers" in params else None
            if operation == "image":
                mode = params.get("medium", ["graphite"])[0]
                image = renderer.render(snapshot.drawing, width, height, mode=mode, layers=layers, frame=frame)
                self.respond(encode_image(image), "image/png", immutable=True)
                return
            if operation == "export":
                fmt = params.get("format", ["png"])[0]
                require(fmt in MIME, "format", "Choose PNG, PDF, SVG or drawing JSON.")
                dpi = int(params.get("dpi", ["300"])[0])
                payload = snapshot.drawing.encode() if fmt == "json" else export(snapshot.drawing, renderer, fmt, width, height, dpi)
                self.respond(payload, MIME[fmt], filename=f"graphite-field.{fmt}", immutable=True)
                return
            self.error(404, "route", "Unknown snapshot operation.")

        def post(self):
            body = self.body()
            if self.path == "/api/generate":
                with generation_lock:
                    drawing = generate(body["prompt"], body.get("controls"), engine)
                snapshot = store.put(drawing)
            elif self.path == "/api/import":
                snapshot = store.put(Drawing.decode(body), action="import")
            elif self.path == "/api/edit":
                base = store.get(body["id"])
                action = body["action"]
                with generation_lock:
                    drawing = apply_edit(base.drawing, action, body, engine)
                snapshot = store.put(drawing, base.identity, action)
            else:
                self.error(404, "route", "Unknown editor path.")
                return
            self.respond(canonical(info(snapshot)), status=201)

    class LocalServer(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 8

    with LocalServer((host, port), Handler) as httpd:
        print(f"Graphite Field at http://{host}:{httpd.server_port}", flush=True)
        httpd.serve_forever()
