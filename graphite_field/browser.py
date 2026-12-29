"""Asset-only browser reference studio: no server, network or disk store."""
from __future__ import annotations

from collections import OrderedDict
import base64
import json

from .core import Drawing, FieldError, LAYERS, canonical, digest, require
from .operator import DEMO_PROMPT, apply_edit, export, generate
from .render import Renderer, encode_image

MAX_SNAPSHOTS = 32
MAX_BYTES = 32_000_000
MAX_IMPORT = 12_000_000
MIME = {"png": "image/png", "pdf": "application/pdf", "svg": "image/svg+xml", "json": "application/json"}


class BrowserStudio:
    """Keep exactly one tab's history, using the native snapshot digest format."""

    def __init__(self):
        self.history = OrderedDict()
        self.bytes = 0
        self.renderer = Renderer(max_tiles=80)

    def put(self, drawing, parent=None, action="generate"):
        drawing.validate()
        require(drawing.engine == "reference", "engine", "The browser studio supports reference-engine drawings only.")
        record = canonical({"version": 1, "drawing": drawing.to_dict(), "parent": parent, "action": action})
        key = digest(record)
        if key not in self.history:
            require(len(self.history) < MAX_SNAPSHOTS and self.bytes + len(record) <= MAX_BYTES,
                    "history_limit", "This tab's history is full. Download your drawing and reload to begin a new session.")
            self.history[key] = (drawing, parent, action)
            self.bytes += len(record)
        return self.info(key)

    def info(self, key):
        require(key in self.history, "snapshot_missing", "Drawing is not available in this browser session.")
        drawing, parent, action = self.history[key]
        return {"id": key, "drawing_id": drawing.identity, "parent": parent, "action": action,
                "engine": drawing.engine, "scene": drawing.to_dict()["scene"],
                "strokes": [{"id": s.id, "layer": s.layer, "pressure": s.pressure, "frame": s.frame,
                             "subject": s.subject} for s in drawing.strokes],
                "patches": len(drawing.patches), "layer_order": list(LAYERS)}

    def handle(self, operation, body):
        if operation == "config":
            return {"demo_prompt": DEMO_PROMPT, "engine": "reference", "max_patches": 24, "version": 1}
        if operation == "generate":
            return self.put(generate(body["prompt"], body.get("controls")))
        if operation == "import":
            require(len(canonical(body)) <= MAX_IMPORT, "size", "Drawing file exceeds the size limit.")
            return self.put(Drawing.decode(body), action="import")
        key = body["id"]
        result = self.info(key)
        if operation == "snapshot":
            return result
        drawing = self.history[key][0]
        if operation == "edit":
            return self.put(apply_edit(drawing, body["action"], body), key, body["action"])
        if operation in ("image", "export"):
            p = body["params"]
            w, h = int(p.get("w", 960)), int(p.get("h", 768))
            if operation == "image":
                frame = int(p["frame"]) if "frame" in p else None
                layers = [v for v in p["layers"].split(",") if v] if "layers" in p else None
                image = self.renderer.render(drawing, w, h, mode=p.get("medium", "graphite"),
                                             layers=layers, frame=frame)
                data, fmt = encode_image(image), "png"
            else:
                fmt = p["format"]
                require(fmt in MIME, "format", "Choose PNG, PDF, SVG or drawing JSON.")
                data = drawing.encode() if fmt == "json" else export(drawing, self.renderer, fmt, w, h, int(p.get("dpi", 300)))
            return {"mime": MIME[fmt], "bytes": base64.b64encode(data).decode("ascii")}
        raise FieldError("route", "Unknown browser operation.")


studio = BrowserStudio()


def dispatch(operation, body_json):
    try:
        body = json.loads(body_json)
        if operation == "import" and isinstance(body, str):
            require(len(body.encode("utf-8")) <= MAX_IMPORT, "size", "Drawing file exceeds the size limit.")
            body = json.loads(body)
        require(isinstance(body, dict), "body", "Require a JSON object.")
        return json.dumps({"value": studio.handle(operation, body)}, allow_nan=False)
    except FieldError as exc:
        return json.dumps({"error": str(exc)})
    except (KeyError, TypeError, ValueError, RecursionError):
        return json.dumps({"error": "Malformed drawing request."})
