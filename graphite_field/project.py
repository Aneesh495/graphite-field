"""Atomic snapshot storage and local branch lineage."""
from __future__ import annotations

from dataclasses import dataclass
import re

from .core import Drawing, atomic_write, canonical, digest, read_json, require

LIMIT = 12_000_000


@dataclass(frozen=True)
class Snapshot:
    drawing: Drawing
    parent: str | None
    action: str

    def encode(self):
        return canonical({"version": 1, "drawing": self.drawing.to_dict(),
                          "parent": self.parent, "action": self.action})

    @property
    def identity(self):
        return digest(self.encode())


class Store:
    def __init__(self, directory):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    def _path(self, identity):
        require(isinstance(identity, str) and re.fullmatch(r"[a-f0-9]{64}", identity),
                "snapshot_id", "Invalid snapshot ID.")
        return self.directory / (identity + ".json")

    def get(self, identity):
        path = self._path(identity)
        require(path.is_file(), "snapshot_missing", "Snapshot was not found.")
        row = read_json(path, LIMIT)
        require(isinstance(row, dict) and set(row) == {"version", "drawing", "parent", "action"} and
                row["version"] == 1, "snapshot", "Invalid snapshot schema.")
        value = Snapshot(Drawing.decode(row["drawing"]), row["parent"], row["action"])
        require(value.identity == identity, "snapshot_hash", "Snapshot digest does not match its name.")
        return value

    def put(self, drawing, parent=None, action="generate"):
        drawing.validate()
        if parent is not None:
            self.get(parent)
        require(action in ("generate", "import", "redraw", "erase", "stroke"),
                "action", "Invalid project action.")
        snap = Snapshot(drawing, parent, action)
        payload = snap.encode()
        require(len(payload) <= LIMIT, "size", "Snapshot is too large.")
        path = self._path(snap.identity)
        if not path.exists():
            atomic_write(path, payload)
        else:
            self.get(snap.identity)
        return snap

    def lineage(self, identity):
        path = []
        for _ in range(128):
            item = self.get(identity)
            path.append({"id": identity, "action": item.action, "parent": item.parent})
            if item.parent is None:
                return path
            identity = item.parent
        return path
