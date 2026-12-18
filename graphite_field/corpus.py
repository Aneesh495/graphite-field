"""Original synthetic corpus and frozen prompt suite."""
from __future__ import annotations

from collections import defaultdict
from importlib.resources import files
from random import Random

from .core import LOCATIONS, SHADOWS, SUBJECTS, VIEWS, canonical, digest, require
from .geometry import mask, outline_windows, shade_windows

DATA_VERSION = 1
FAMILIES = {
    "shape": ("sphere", "cube", "cone"),
    "character": ("figure", "lamp", "cone"),
    "habitat": ("pine", "house", "figure"),
    "still-life": ("vase", "lamp", "sphere"),
}
SPLITS = {"train": (0, 1, 2, 3), "validation": (4,), "test": (5, 6)}
SUITE_VERSION = 1
LICENSE = "CC0-1.0"


def group(variant):
    split = next(name for name, variants in SPLITS.items() if variant in variants)
    return split, f"synthetic-style-{variant}", f"silhouette-recipe-{variant}"


def manifest():
    rows = []
    for kind in SUBJECTS:
        for view in VIEWS:
            for variant in range(7):
                split, author, template = group(variant)
                label = {
                    "subject": kind, "split": split, "author_group": author, "template": template,
                    "source_object": f"{kind}-recipe-{variant}", "orientation": view,
                    "id": f"{kind}/{view}/{variant}", "variant": variant,
                    "permission": "Original analytic geometry, granted under CC0-1.0",
                    "annotation": f"one {kind}, {view} viewpoint",
                    "tags": ["contour", "hatch", "crosshatch"],
                }
                pixels = mask(kind, view, variant).tobytes()
                geometry = outline_windows(kind, view, variant)
                shading = list(shade_windows(kind, view, variant, .68, 35))
                label["target_sha256"] = digest(pixels + canonical([geometry, shading]))
                rows.append(label)
    return {"version": DATA_VERSION, "license": LICENSE, "origin": "synthetic", "rows": rows}


def validate_manifest(value):
    require(isinstance(value, dict) and value.get("version") == DATA_VERSION and
            value.get("license") == LICENSE and value.get("origin") == "synthetic",
            "data_manifest", "Invalid corpus manifest header.")
    source_splits = defaultdict(set)
    for row in value["rows"]:
        for key in ("author_group", "template", "source_object", "target_sha256"):
            source_splits[(key, row[key])].add(row["split"])
    # Some exact views share a sphere silhouette by design. Those are tracked by
    # content hash and excluded from held-out metric denominators.
    require(all(len(splits) == 1 for (key, _), splits in source_splits.items() if key != "target_sha256"),
            "split_leak", "Source, style or template appears in multiple splits.")
    require(value == manifest(), "data_lineage", "Manifest differs from the frozen synthetic recipes.")
    return source_splits


def duplicate_targets(value):
    index = validate_manifest(value)
    return {identity for (kind, identity), splits in index.items()
            if kind == "target_sha256" and "train" in splits and len(splits) > 1}


def suite():
    import json
    return json.loads(files("graphite_field").joinpath("prompts.json").read_bytes())


def make_suite():
    rand = Random(281991)
    rows = []
    seen = set()
    shadow = ("right", "down-left", "up-right", "up-left", "down", "left", "up", "down-right")
    locations = ("left", "right", "center", "upper-left", "lower-right", "upper-right", "lower-left", "top", "bottom")
    for family, kinds in FAMILIES.items():
        for i in range(80):
            n = 1 + (i % 6)
            subjects = []
            phrase = []
            positions = []
            for place in rand.sample(locations, n):
                kind = rand.choice(kinds)
                phrase.append(f"one {kind} at {place}")
                subjects.append(kind)
                positions.append(list(LOCATIONS[place]))
            text = i % 10 == 0
            suffix = f". {VIEWS[i % 3]} viewpoint. Shadows {shadow[i % 8]}."
            suffix += " Sign reads FIELD." if text else ""
            prompt = ", ".join(phrase) + suffix
            if prompt in seen:
                x = round(.17 + len(rows) / 605, 4)
                phrase[-1] = f"one {subjects[-1]} at {x:.4f},0.5400"
                prompt = ", ".join(phrase) + suffix
                positions[-1] = [x, .54]
            seen.add(prompt)
            scene_seed = (5, 6)[i % 2] + 7 * (700 + len(rows))
            rows.append({"id": f"{family}-{i:02d}", "prompt": prompt, "seed": scene_seed,
                         "family": family, "drawn_text_probe": text, "drawn_text_expected": "FIELD" if text else None,
                         "subjects": subjects,
                         "positions": positions, "shadow": SHADOWS[shadow[i % 8]]})
    return {"version": SUITE_VERSION, "canonical_generator_seed": 281991, "rows": rows}
