"""Freeze a bounded, attributed Quick, Draw! pretraining slice."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from graphite_field.core import canonical, digest

UPSTREAM = "https://github.com/googlecreativelab/quickdraw-dataset"
REVISION = "5fe6c0a910b3732bc3db7639d3c9e7c287617f2f"
HOST = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"
CATEGORIES = ("circle", "face", "house", "light bulb", "square", "tree", "triangle", "vase")
PREFIX_BYTES = 196_608
PER_CATEGORY = 64


def fetch(category, generation=None):
    url = f"{HOST}{quote(category)}.ndjson"
    request = Request(f"{url}?generation={generation}" if generation else url,
                      headers={"Range": f"bytes=0-{PREFIX_BYTES - 1}", "Accept-Encoding": "identity"})
    with urlopen(request, timeout=25) as response:
        body = response.read(PREFIX_BYTES + 1)
        source_gen = response.headers.get("X-Goog-Generation")
        if response.status != 206 or len(body) != PREFIX_BYTES or not source_gen:
            raise ValueError(f"Unexpected partial object for {category}")
    source = {"category": category, "url": url, "generation": source_gen,
              "prefix_bytes": PREFIX_BYTES, "prefix_sha256": digest(body)}
    return source, body[:body.rfind(b"\n")].splitlines()


def freeze(expected=None):
    rows = []
    sources = []
    seen = set()
    pins = {source["category"]: source for source in expected["sources"]} if expected else {}
    for category in CATEGORIES:
        pin = pins.get(category)
        source, lines = fetch(category, pin["generation"] if pin else None)
        if pin and pin != source:
            raise ValueError(f"Pinned prefix changed for {category}")
        sources.append(source)
        count = 0
        for line in lines:
            record = json.loads(line)
            if record["word"] != category or record["recognized"] is not True:
                continue
            strokes = [stroke for stroke in record["drawing"] if
                       len(stroke) == 2 and len(stroke[0]) == len(stroke[1]) and 2 <= len(stroke[0]) <= 128]
            if not strokes or len(strokes) > 32:
                continue
            identity = digest(canonical(strokes))
            if identity in seen:
                continue
            seen.add(identity)
            rows.append({"category": category, "strokes": strokes,
                         "record_sha256": digest(line), "geometry_sha256": identity})
            count += 1
            if count == PER_CATEGORY:
                break
        if count != PER_CATEGORY:
            raise ValueError(f"Only {count} recognized examples for {category}")
    payload = canonical(rows)
    report = {
        "schema": 1, "name": "The Quick, Draw! Dataset", "attribution": "Google, Inc. and Quick, Draw! contributors",
        "license": "CC-BY-4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "upstream": UPSTREAM, "upstream_revision": REVISION,
        "changes": "Recognized unique prefix samples, retaining category and simplified ordered XY strokes. "
                   "Removed country, timestamps and upstream key IDs. Discarded invalid or over-limit strokes.",
        "role": "decoder_pretraining_only", "sources": sources, "rows": len(rows),
        "per_category": dict(sorted(Counter(row["category"] for row in rows).items())),
        "payload_sha256": digest(payload),
    }
    return report, payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true", help="Replay the pinned upstream generations.")
    args = parser.parse_args()
    manifest_path = args.output / "quickdraw-manifest.json"
    data_path = args.output / "quickdraw-strokes.json.gz"
    if args.verify:
        current = json.loads(manifest_path.read_bytes())
        actual, payload = freeze(current)
        if current != actual or gzip.decompress(data_path.read_bytes()) != payload:
            raise ValueError("Frozen subset did not reproduce")
        print(f"Verified {actual['rows']} pinned Quick, Draw! examples.")
    else:
        if manifest_path.exists() or data_path.exists():
            raise FileExistsError("Use an empty output directory for a new freeze.")
        report, payload = freeze()
        args.output.mkdir(parents=True, exist_ok=True)
        manifest_path.write_bytes(canonical(report) + b"\n")
        data_path.write_bytes(gzip.compress(payload, mtime=0))
        print(f"Froze {report['rows']} Quick, Draw! examples.")


if __name__ == "__main__":
    main()
