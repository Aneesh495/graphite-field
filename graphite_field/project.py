"""Atomic snapshot storage and local branch lineage."""
from __future__ import annotations

from dataclasses import dataclass
import fcntl
import os
import re

from .core import Drawing, atomic_write, canonical, digest, read_json, require

LIMIT = 12_000_000
STORE_LIMIT = 384_000_000
ACTIONS = ("generate", "import", "redraw", "erase", "stroke")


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
                type(row["version"]) is int and row["version"] == 1 and
                (row["parent"] is None or isinstance(row["parent"], str) and
                 re.fullmatch(r"[a-f0-9]{64}", row["parent"])) and
                row["action"] in ACTIONS, "snapshot", "Invalid snapshot schema.")
        value = Snapshot(Drawing.decode(row["drawing"]), row["parent"], row["action"])
        require(value.identity == identity, "snapshot_hash", "Snapshot digest does not match its name.")
        return value

    def put(self, drawing, parent=None, action="generate"):
        drawing.validate()
        if parent is not None:
            self.get(parent)
        require(action in ACTIONS,
                "action", "Invalid project action.")
        snap = Snapshot(drawing, parent, action)
        payload = snap.encode()
        require(len(payload) <= LIMIT, "size", "Snapshot is too large.")
        path = self._path(snap.identity)
        with (self.directory / ".write-lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                with os.scandir(self.directory) as entries:
                    usage = sum(item.stat().st_size for item in entries
                                if item.name.endswith(".json") and item.is_file(follow_symlinks=False))
                require(usage + len(payload) <= STORE_LIMIT, "store_limit",
                        "Local sketch history is full. Start a new store or export earlier drawings.")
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
