"""Attributed Quick, Draw! inputs for broad stroke pretraining."""
from collections import Counter
import gzip
from importlib.resources import files
import io
import json
import math
import re

from .core import canonical, digest, require
from .geometry import resample

MANIFEST = "quickdraw-manifest.json"
DATA = "quickdraw-strokes.json.gz"
MAX_BYTES = 2_000_000
SHA256 = re.compile(r"[0-9a-f]{64}")


def resources():
    package = files("graphite_field")
    return {name: package.joinpath(name).read_bytes() for name in (MANIFEST, DATA)}


def load_subset(blobs=None):
    blobs = resources() if blobs is None else blobs
    manifest = json.loads(blobs[MANIFEST])
    with gzip.GzipFile(fileobj=io.BytesIO(blobs[DATA])) as stream:
        payload = stream.read(MAX_BYTES + 1)
    require(len(payload) <= MAX_BYTES and manifest["schema"] == 1 and
            manifest["license"] == "CC-BY-4.0" and manifest["role"] == "decoder_pretraining_only" and
            digest(payload) == manifest["payload_sha256"],
            "quickdraw_lineage", "Quick, Draw! attribution or frozen input does not match.")
    rows = json.loads(payload)
    counts = Counter(row["category"] for row in rows)
    require(len(rows) == manifest["rows"] and counts == manifest["per_category"] and
            set(counts) == {source["category"] for source in manifest["sources"]},
            "quickdraw_lineage", "Quick, Draw! manifest row or category counts differ.")
    unique = set()
    for row in rows:
        strokes = row["strokes"]
        require(0 < len(strokes) <= 32 and all(
            len(s) == 2 and 2 <= len(s[0]) == len(s[1]) <= 128 and
            all(type(v) is int and 0 <= v <= 255 for axis in s for v in axis) for s in strokes),
            "quickdraw_input", "Quick, Draw! strokes are outside the simplified XY input contract.")
        identity = digest(canonical(strokes))
        require(identity not in unique and identity == row["geometry_sha256"] and
                SHA256.fullmatch(row["record_sha256"]), "quickdraw_lineage",
                "Quick, Draw! drawing is duplicated or has invalid provenance.")
        unique.add(identity)
    return manifest, rows


def windows(strokes, limit):
    """Resample ordered strokes into adjacent five-vertex windows with lifts."""
    result = []
    for xs, ys in strokes:
        points = [(x / 255., y / 255.) for x, y in zip(xs, ys)]
        count = max(1, math.ceil((len(points) - 1) / 6))
        vertices = resample(points, 4 * count + 1)
        for i in range(count):
            result.append((vertices[i * 4:i * 4 + 5], int(i == 0)))
            if len(result) == limit:
                return result
    return result
