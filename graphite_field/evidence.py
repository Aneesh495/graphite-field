"""Capture and independently check editor and model evidence."""
from __future__ import annotations

from dataclasses import asdict
from importlib.resources import files
import math
import platform
from pathlib import Path
import re
import resource
import shutil
import statistics
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

from .core import Box, Drawing, FieldError, LAYERS, atomic_write, canonical, digest, read_json, require
from .corpus import duplicate_targets, suite, validate_manifest
from .operator import demo, engine_for, generate
from .project import Store
from .quickdraw import load_subset, resources as quickdraw_resources
from .render import Renderer, redraw
from .texture import texture_spectrum_tv

VERSION = 3
FIXED_REPORTS = ("local-11", "local-23", "local-47", "simple-11", "transfer-11")
BENCHMARK_SIDE = 96
ALLOWED_FILE = re.compile(r"(?:demo/|training/|blind/)?[a-zA-Z0-9._-]{1,100}")


def source_tree():
    root = files("graphite_field")
    parts = [entry for entry in root.iterdir() if entry.name.endswith((".py", ".json", ".gz"))]
    parts.extend(root.joinpath("web").iterdir())
    return {entry.name: digest(entry.read_bytes()) for entry in sorted(parts, key=lambda p: p.name)}


def pixel_hash(image):
    return digest(np.ascontiguousarray(image).tobytes())


def outside_mask(region, protected, width, height):
    """Independent rectangle rasterization using array slices."""
    permitted = np.zeros((height, width), dtype=bool)

    def indices(box):
        return slice(math.floor(box.y0 * height), math.ceil(box.y1 * height)), \
            slice(math.floor(box.x0 * width), math.ceil(box.x1 * width))

    permitted[indices(region)] = True
    for box in protected:
        permitted[indices(box)] = False
    return ~permitted


def inspect_marks(drawing):
    """Check storage invariants without the domain validator."""
    previous = (-1, -1)
    ids = set()
    bounds = []
    count = len(drawing.scene.subjects)
    for stroke in drawing.strokes:
        require(stroke.id not in ids and stroke.layer in LAYERS and -1 <= stroke.subject < count,
                "validation", "Independent stroke identity check failed.")
        ids.add(stroke.id)
        key = (LAYERS.index(stroke.layer), stroke.frame)
        require(key >= previous and 0 <= stroke.frame <= 100_000,
                "layer_order", "Independent layer order check failed.")
        previous = key
        require(0 <= stroke.pressure <= 1 and -1 <= stroke.tilt <= 1 and .0002 <= stroke.width <= .08,
                "pressure", "Independent medium range check failed.")
        xs, ys = zip(*stroke.points)
        bounds.extend((min(xs), max(xs), min(ys), max(ys)))
    require(bounds and min(bounds) >= 0 and max(bounds) <= 1, "bounds", "Independent bounds check failed.")
    return ids


def canvas_case(index, row, renderer, store=None):
    original = generate(row["prompt"], {"seed": 84_000 + index})
    restored = Drawing.decode(original.to_dict())
    require(restored == original, "roundtrip", "Drawing changed after reload.")
    width, height = BENCHMARK_SIDE + index % 4 * 18, 80 + index % 3 * 37
    region = Box(.17, .19, .84, .90)
    protected = (Box(.41, .36, .59, .66), Box(.74, .64, .90, .76))
    edited = redraw(restored, region, protected, (original.scene.shadow + 114) % 360,
                    original.scene.density)
    base_ids = inspect_marks(restored)
    patch_marks = edited.patches[-1].strokes
    inspect_marks(Drawing(original.scene, patch_marks))
    require(edited.strokes == original.strokes and
            base_ids.intersection({s.id for s in patch_marks}) ==
            {s.id for s in original.strokes if s.layer in ("construction", "contour", "grain", "eraser")},
            "edit_strokes", "Region edit changed the original mark list or dropped retained marks.")
    before = np.asarray(renderer.render(original, width, height))
    after = np.asarray(renderer.render(edited, width, height))
    if store is not None:
        first = store.put(original)
        next_version = store.put(edited, first.identity, "redraw")
        parent = store.get(store.get(next_version.identity).parent)
        restored = parent.drawing
    replayed = np.asarray(Renderer(max_tiles=0).render(restored, width, height))
    require(np.array_equal(before, replayed), "undo", "Fresh tiles differ after undo.")
    delta = np.any(before != after, axis=-1)
    outside = outside_mask(region, protected, width, height)
    require(not (delta & outside).any(), "collision", "Redraw collided with a pinned pixel.")
    return {"id": index, "seed": original.scene.seed, "prompt_id": row["id"], "size": [width, height],
            "drawing": original.identity, "stroke_count": len(base_ids), "before_pixels": pixel_hash(before),
            "after_pixels": pixel_hash(after), "undo_pixels": pixel_hash(replayed),
            "changed_pixels": int(delta.sum()), "pinned_pixels": int(outside.sum())}


def cosine_angle(a, b):
    aa, bb = np.linalg.norm(a), np.linalg.norm(b)
    if aa == 0 or bb == 0:
        return 0.0
    return math.acos(float(np.clip(np.dot(a, b) / (aa * bb), -1, 1)))


def direction(drawing):
    for stroke in drawing.strokes:
        # Cast geometry is identified by explicit cast IDs in learned mode. Use
        # the center cast line, where the stroke vector has greatest extent.
        if stroke.id.startswith("cast-") and stroke.layer == "hatch" and len(stroke.points) == 2:
            (x0, y0), (x1, y1) = stroke.points
            if abs(x1 - x0) + abs(y1 - y0) > .01:
                return math.degrees(math.atan2((y1 - y0) / .56, x1 - x0)) % 360
    return None


def image_pair(renderer, candidate, control):
    return tuple(renderer.render(drawing, 144, 115) for drawing in (candidate, control))


def lettering_result(drawing, expected, image, renderer):
    from dataclasses import replace
    letters = [mark for mark in drawing.strokes if mark.id.startswith("sign-")]
    if expected is None:
        require(not letters, "sign_evidence", "A prompt without a sign produced lettering marks.")
        return None
    symbols = {}
    for mark in letters:
        _, slot, ordinal, _ = mark.id.split("-")
        symbol = chr(int(ordinal))
        index = int(slot)
        require(symbols.setdefault(index, symbol) == symbol and mark.layer == "contour" and
                mark.subject == -1 and all(.9 <= y <= .97 for _, y in mark.points),
                "sign_evidence", "Lettering has inconsistent glyph identity or geometry.")
    expected_symbols = {i: letter for i, letter in enumerate(expected) if letter != " "}
    require(symbols == expected_symbols, "sign_evidence", "Editable lettering does not spell the frozen caption.")
    undecorated = replace(drawing, strokes=tuple(mark for mark in drawing.strokes
                                                if not mark.id.startswith("sign-")))
    without = np.asarray(renderer.render(undecorated, 144, 115))
    changed = np.any(without != np.asarray(image), axis=-1)
    count = int(changed.sum())
    require(count >= len(expected_symbols), "sign_evidence", "Lettering strokes are not visible in the raster.")
    return {"expected": expected, "editable_strokes": len(letters), "changed_pixels": count}


def _tonal_histogram(image):
    """Exact 16 equal-width tone bins for the renderer's 8-bit grayscale."""
    values = np.asarray(image)
    if values.dtype != np.uint8:
        raise ValueError("tonal histogram expects 8-bit grayscale")
    # Shifting by four is floor(value / 16), matching [0, 256) bins.
    return np.bincount(np.right_shift(values, 4).ravel(), minlength=16)


def prompt_case(row, engine, renderer, blind_directory=None, index=0):
    start = time.monotonic_ns()
    learned = generate(row["prompt"], {"seed": row["seed"]}, engine)
    elapsed = (time.monotonic_ns() - start) / 1e6
    control = generate(row["prompt"], {"seed": row["seed"]})
    actual = [s.kind for s in learned.scene.subjects]
    positions = [[s.x, s.y] for s in learned.scene.subjects]
    correct = actual == row["subjects"] and positions == row["positions"] and learned.scene.shadow == row["shadow"]
    contours = [s for s in learned.strokes if s.layer == "contour" and s.id.startswith("ml-")]
    bends = []
    for stroke in contours:
        vertices = np.array(stroke.points)
        vectors = np.diff(vertices, axis=0)
        bends.extend(cosine_angle(a, b) for a, b in zip(vectors, vectors[1:]))
    shadow = direction(learned)
    cast_error = None if shadow is None else round(abs((shadow - row["shadow"] + 180) % 360 - 180), 5)
    first, second = image_pair(renderer, learned, control)
    grayscale = [np.asarray(image.convert("L")) for image in (first, second)]
    histograms = [_tonal_histogram(image) for image in grayscale]
    texture_distance = texture_spectrum_tv(*grayscale)
    hist_distance = float(np.abs(histograms[0] - histograms[1]).sum() / (144 * 115 * 2))
    if blind_directory is not None and index % 10 == 0:
        from .render import encode_image
        swap = int(digest(row["id"].encode())[0], 16) % 2
        pair = (second, first) if swap else (first, second)
        for label, image in zip(("a", "b"), pair):
            atomic_write(blind_directory / f"{row['id']}-{label}.png", encode_image(image))
    record = {
        "id": row["id"], "drawing": learned.identity, "marks": len(learned.strokes),
        "learned_contour_windows": len(contours), "slot_adherence": correct,
        "explicit_subject_count": len(actual), "casts_direction_absolute_error_deg": cast_error,
        "mean_contour_turn_rad": round(statistics.mean(bends), 6) if bends else None,
        "tonal_histogram_tv": round(hist_distance, 6),
        "texture_spectrum_tv": round(texture_distance, 6), "learned_pixels": pixel_hash(first),
        "reference_pixels": pixel_hash(second),
        "drawn_text": lettering_result(learned, row["drawn_text_expected"], first, renderer),
    }
    return record, elapsed


def hardware():
    system = platform.system()
    name = platform.processor()
    if system == "Darwin":
        name = subprocess.run(["sysctl", "-n", "hw.model"], capture_output=True, text=True, check=True).stdout.strip()
    elif Path("/proc/cpuinfo").is_file():
        line = next((s for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")), "")
        name = line.partition(":")[2].strip() or name
    return {"system": system, "release": platform.release(), "machine": platform.machine(),
            "hardware": name, "python": platform.python_version()}


def training_evidence(directory, run_path, checkpoint):
    target = directory / "training"
    target.mkdir(exist_ok=True)
    require(run_path is not None, "runs", "Supply the directory with all five fitted model reports.")
    for stem in FIXED_REPORTS:
        for ext in ("json", "pt"):
            shutil.copyfile(run_path / f"{stem}.{ext}", target / f"{stem}.{ext}")
    shutil.copyfile(run_path / "corpus.json", target / "corpus.json")
    for name, data in quickdraw_resources().items():
        atomic_write(target / name, data)
    matched = [stem for stem in FIXED_REPORTS if stem.startswith("local") and digest(checkpoint.read_bytes()) ==
               digest((target / f"{stem}.pt").read_bytes())]
    require(len(matched) == 1, "checkpoint_lineage", "Chosen checkpoint is not one of the captured runs.")
    verify_training(target)
    return matched[0]


def verify_training(training):
    from .net import PAD, Planner, WindowDecoder, load_checkpoint
    from .train import config_samples, evaluate, pretrain_decoder, targets, training_sha, weights_digest
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    frozen = read_json(training / "corpus.json")
    validate_manifest(frozen)
    duplicates = sorted(duplicate_targets(frozen))
    train = targets(config_samples("train", 330, 82))
    unseen = targets(config_samples("test", 80, 301, set(duplicates)))
    baseline_mask = train[1].mean(0) > .5
    baseline_tokens = torch.mode(train[4], dim=0).values.clamp_max(PAD - 1)
    frozen_quickdraw = quickdraw_resources()
    require(all((training / name).read_bytes() == data for name, data in frozen_quickdraw.items()),
            "quickdraw_lineage", "Evidence contains a different Quick, Draw! slice.")
    attribution, _ = load_subset(frozen_quickdraw)
    control = read_json(training / "local-11.json")
    hashes = set()
    for stem in FIXED_REPORTS:
        report = read_json(training / f"{stem}.json")
        planner, decoder, meta, identity = load_checkpoint(training / f"{stem}.pt", digest(canonical(frozen)))
        schema = {"train": 330, "validation": 54, "test": 80}
        require(meta["training_sha256"] == training_sha() and meta == report["lineage"] and
                meta["seed"] == report["seed"] == int(stem.split("-")[1]) and
                meta["local"] == report["local_transformer"] == (not stem.startswith("simple")) and
                report["split_counts"] == schema and report["test"]["samples"] == 80 and
                report["excluded_cross_split_exact_targets"] == duplicates and
                report["checkpoint_sha256"] == identity and report["checkpoint"] == stem + ".pt",
                "checkpoint_lineage", "Training report and checkpoint lineage differ.")
        if stem.startswith("transfer"):
            pretrained = report["pretraining"]
            steps = pretrained["steps"]
            require(type(steps) is int and 1 <= steps <= 3000 and
                    pretrained["dataset_sha256"] == attribution["payload_sha256"] and
                    pretrained["samples"] == attribution["rows"] and
                    meta["pretraining"] == {key: value for key, value in pretrained.items() if key != "curves"} and
                    meta["steps"] == control["steps"] and
                    report["initial_weights_sha256"] == control["initial_weights_sha256"],
                    "quickdraw_lineage", "Transfer and scratch runs do not share the declared comparison inputs.")
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(report["seed"])
                start_planner, start_decoder = Planner(), WindowDecoder()
                require(weights_digest(start_planner, start_decoder) == report["initial_weights_sha256"],
                        "quickdraw_lineage", "Scratch and transfer initialization could not be reproduced.")
                rerun = pretrain_decoder(start_decoder, report["seed"], steps)
            require(rerun == pretrained, "quickdraw_lineage", "Quick, Draw! pretraining did not reproduce.")
        else:
            require("pretraining" not in report and "pretraining" not in meta,
                    "quickdraw_lineage", "A from-scratch control includes pretraining.")
        metric = evaluate(planner, decoder, unseen, baseline_mask, baseline_tokens)
        require(set(metric) == set(report["test"]) and
                all(math.isclose(value, report["test"][key], rel_tol=0.0001, abs_tol=0.0001)
                    for key, value in metric.items()), "training_result",
                "Held-out model metrics do not reproduce from the checkpoint.")
        curve = report["curves"]
        require(len(curve) >= 2 and curve[0]["step"] == 1 and curve[-1]["step"] == meta["steps"] == report["steps"] and
                all(a["step"] < b["step"] for a, b in zip(curve, curve[1:])),
                "training_steps", "Incomplete optimizer trace.")
        require(identity not in hashes, "checkpoint_lineage", "Two runs share one checkpoint.")
        hashes.add(identity)
    return len(hashes)


def verify_demo(directory, engine=None, *, portable=False):
    row = read_json(directory / "demo.json")
    files_expected = {"before.png", "after.png", "alpha-control.png", "construction.png", "original.json", "edited.json",
                      "changed-mask.png", "print.pdf", "centerlines.svg"}
    require(set(row["sha256"]) == files_expected and all(
        digest((directory / name).read_bytes()) == identity for name, identity in row["sha256"].items()),
        "asset", "Demo asset digest mismatch.")
    before_drawing = Drawing.decode(read_json(directory / "original.json"))
    after_drawing = Drawing.decode(read_json(directory / "edited.json"))
    require(before_drawing.identity == row["original_drawing"] and after_drawing.identity == row["edited_drawing"] and
            len(after_drawing.patches) == 1 and before_drawing.strokes == after_drawing.strokes and
            before_drawing.scene == after_drawing.scene and before_drawing.engine == after_drawing.engine == row["engine"],
            "demo_drawing", "Demo lineage or original stroke preservation failed.")
    patch = after_drawing.patches[0]
    require(patch.shadow == row["shadow_after"] and row["shadow_before"] == before_drawing.scene.shadow and
            asdict(patch.region) == row["region"] and [asdict(b) for b in patch.protect] == row["protect"],
            "demo_drawing", "Demo edit controls differ from the saved patch.")
    ids = inspect_marks(before_drawing)
    touched = {s.id for s in patch.strokes} - ids
    require(set(row["replacement_ids"]) == touched and set(row["base_stroke_ids"]) == ids,
            "demo_detail", "Wrong original or changed mark IDs.")
    exact_marks = None
    if engine is not None:
        learned_ids = [s.id for s in before_drawing.strokes if s.layer == "contour" and s.id.startswith("ml-")]
        require(len(learned_ids) >= 21 and any("-ml-" in item for item in touched), "demo_detail",
                "Learned marks are absent from the actual drawing or redraw.")
        regenerated = generate(before_drawing.scene.prompt, {"seed": before_drawing.scene.seed}, engine)
        reapplied = redraw(regenerated, patch.region, patch.protect, patch.shadow, patch.detail, engine)
        exact_marks = {"original": regenerated.identity == before_drawing.identity,
                       "edited": reapplied.identity == after_drawing.identity}
        if not portable:
            require(exact_marks["original"], "demo_detail", "Checkpoint does not reproduce the recorded mark data.")
            require(exact_marks["edited"], "demo_detail", "Checkpoint does not reproduce the recorded patch marks.")
    w, h = row["width"], row["height"]
    require((w, h) == (960, 768), "demo_size", "Unexpected demo render resolution.")
    renderer = Renderer(0)
    images = {}
    actual = {}
    drift = {}
    for name, drawing, mode in (("before", before_drawing, "graphite"),
                                ("after", after_drawing, "graphite"),
                                ("alpha-control", before_drawing, "alpha")):
        actual[name] = np.asarray(renderer.render(drawing, w, h, mode=mode))
        with Image.open(directory / (name + ".png")) as stored:
            require(stored.size == (w, h) and stored.mode == "RGB",
                    "demo_pixels", "Demo raster has an unexpected size or channel format.")
            images[name] = np.asarray(stored)
        drift[name] = int(np.any(actual[name] != images[name], axis=-1).sum())
        if not portable:
            require(drift[name] == 0, "demo_pixels", f"{name} raster does not reproduce saved strokes.")
    original, edited, alpha = (images[name] for name in ("before", "after", "alpha-control"))
    control = row["same_stroke_alpha_control"]
    expected_samples = [(i, mode) for i in range(4) for mode in
                        (("graphite", "alpha") if i % 2 == 0 else ("alpha", "graphite"))]
    samples = control["samples"]
    mode_hashes = {"graphite": pixel_hash(original), "alpha": pixel_hash(alpha)}
    require([(s["replicate"], s["mode"]) for s in samples] == expected_samples and
            all(s["rgb_sha256"] == mode_hashes[s["mode"]] and math.isfinite(s["ms"]) and s["ms"] > 0
                for s in samples) and
            control["different_pixels"] == int(np.any(original != alpha, axis=-1).sum()) > 0,
            "demo_alpha", "The same-stroke alpha comparison did not reproduce.")
    delta = np.any(original != edited, axis=-1)
    outside = outside_mask(patch.region, patch.protect, w, h)
    require((delta & outside).sum() == row["outside_changed_pixels"] == 0 and
            delta.sum() == row["changed_pixels"] > 0 and (~outside).sum() == row["eligible_pixels"],
            "demo_collision", "Pinned pixel or region counters are invalid.")
    with Image.open(directory / "changed-mask.png") as changed_mask:
        require(np.array_equal(np.asarray(changed_mask) > 0, delta), "demo_mask", "Captured pixel-difference mask is wrong.")
    page = (directory / "print.pdf").read_bytes()
    require(page.startswith(b"%PDF") and re.search(rb"/MediaBox\s*\[\s*0\s+0\s+576(?:\.0)?\s+460\.8\s*\]", page),
            "demo_print", "PDF page dimensions do not match the 300 DPI export.")
    if portable:
        local_delta = np.any(actual["before"] != actual["after"], axis=-1)
        require(local_delta.any() and not (local_delta & outside).any(), "demo_collision",
                "Local rendering violated the protected region.")
        return {"captured_changed_pixels": int(delta.sum()), "local_changed_pixels": int(local_delta.sum()),
                "local_changed_pixels_outside_region": 0, "raster_drift_pixels": drift,
                "checkpoint_exact_marks": exact_marks}
    return int(delta.sum())


def evidence_files(directory):
    return {str(path.relative_to(directory)): digest(path.read_bytes())
            for path in sorted(directory.rglob("*")) if path.is_file() and path.name != "evidence.json"
            and ALLOWED_FILE.fullmatch(str(path.relative_to(directory)))}


def aggregate(records, timings):
    shadows = [r["casts_direction_absolute_error_deg"] for r in records
               if r["casts_direction_absolute_error_deg"] is not None]
    return {"prompts": len(records), "slot_adherence_count": sum(r["slot_adherence"] for r in records),
            "verified_text_probes": sum(r["drawn_text"] is not None for r in records),
            "mean_cast_direction_error_deg": round(statistics.mean(shadows), 5) if shadows else None,
            "mean_tonal_histogram_tv": round(statistics.mean(r["tonal_histogram_tv"] for r in records), 6),
            "mean_texture_spectrum_tv": round(statistics.mean(r["texture_spectrum_tv"] for r in records), 6),
            "time_to_first_usable_stroke_ms_median": round(statistics.median(round(t, 4) for t in timings), 4)}


def save_report(path, value):
    atomic_write(path, canonical(value) + b"\n")


def capture(directory, source, checkpoint=None, runs=None):
    require(re.fullmatch(r"[0-9a-f]{40}", source), "source", "Use a full Git commit SHA.")
    require(checkpoint is not None, "checkpoint", "Acceptance requires the learned checkpoint.")
    directory.mkdir(parents=True, exist_ok=True)
    require(not any(directory.iterdir()), "output", "Use an empty evidence directory.")
    meta_start = time.monotonic_ns()
    name = training_evidence(directory, runs, checkpoint)
    engine = engine_for(directory / "training" / f"{name}.pt")
    cold_load = (time.monotonic_ns() - meta_start) / 1e6
    demo_result = demo(directory / "demo", engine)
    changed = verify_demo(directory / "demo", engine)
    frozen = suite()
    require(len(frozen["rows"]) == 320, "suite", "The frozen suite is incomplete.")
    save_report(directory / "frozen-prompts.json", frozen)
    renderer = Renderer()
    with tempfile.TemporaryDirectory(prefix="undo-", dir=directory) as tmp:
        store = Store(Path(tmp))
        canvas = [canvas_case(index, frozen["rows"][index % 320], renderer, store) for index in range(400)]
    save_report(directory / "canvases.json", canvas)
    blind = directory / "blind"
    blind.mkdir()
    records, timings = [], []
    for index, row in enumerate(frozen["rows"]):
        record, elapsed = prompt_case(row, engine, renderer, blind, index)
        records.append(record)
        timings.append(elapsed)
    save_report(directory / "prompt-results.json", records)
    save_report(blind / "assignments.json", {row["id"]: ("B" if int(digest(row["id"].encode())[0], 16) % 2 else "A")
                                             for row in frozen["rows"][::10]})
    atomic_write(blind / "ratings.csv", ("id,reviewer,adherence_a,detail_a,adherence_b,detail_b\n" +
                 "".join(f"{r['id']},,,,,\n" for r in frozen["rows"][::10])).encode())
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = aggregate(records, timings)
    performance = {"hardware": hardware(), "max_process_rss_bytes": rss if platform.system() == "Darwin" else rss * 1024,
                   "provenance_and_checkpoint_load_ms": round(cold_load, 3),
                   "prompt_generation_ms": [round(t, 4) for t in timings],
                   "demo_render_pair_ms": demo_result["render_pair_ms"]}
    save_report(directory / "performance.json", performance)
    report = {"version": VERSION, "source": source, "source_tree": source_tree(), "selected": name,
              "counts": {"canvas_cases": len(canvas), "learned_runs": len(FIXED_REPORTS),
                         "blinded_pairs_prepared": 32, "human_ratings": 0, "demo_changed_pixels": changed},
              "prompt_summary": summary, "files": evidence_files(directory)}
    save_report(directory / "evidence.json", report)
    return report["counts"] | summary


def read_evidence(directory, source):
    report = read_json(directory / "evidence.json")
    require(report["version"] == VERSION and report["source"] == source and report["source_tree"] == source_tree(),
            "source", "Evidence does not bind to the requested source and installed files.")
    require(report["files"] == evidence_files(directory), "asset", "Evidence file inventory or content changed.")
    require(report["selected"] in FIXED_REPORTS and report["selected"].startswith("local"),
            "checkpoint_lineage", "Invalid selected model run.")
    return report


def verify_portable_demo(directory, source):
    report = read_evidence(directory, source)
    engine = engine_for(directory / "training" / f"{report['selected']}.pt")
    demo_proof = verify_demo(directory / "demo", engine, portable=True)
    require(demo_proof["captured_changed_pixels"] == report["counts"]["demo_changed_pixels"],
            "counters", "Demo pixel count differs from the evidence summary.")
    return {"portable_demo_verified": True, "source": source, "files_checked": len(report["files"]),
            **demo_proof}


def verify(directory, source):
    report = read_evidence(directory, source)
    models = verify_training(directory / "training")
    engine = engine_for(directory / "training" / f"{report['selected']}.pt")
    changed = verify_demo(directory / "demo", engine)
    frozen = read_json(directory / "frozen-prompts.json")
    require(frozen == suite(), "suite", "Captured prompt suite differs from the frozen source.")
    require(report["counts"] == {"canvas_cases": 400, "learned_runs": models, "blinded_pairs_prepared": 32,
                                 "human_ratings": 0, "demo_changed_pixels": changed},
            "counters", "Acceptance counter mismatch.")
    canvas = read_json(directory / "canvases.json")
    prompts = read_json(directory / "prompt-results.json")
    require(len(canvas) == 400 and len(prompts) == 320, "counters", "Workload row count mismatch.")
    renderer = Renderer()
    for index, recorded in enumerate(canvas):
        actual = canvas_case(index, frozen["rows"][index % 320], renderer)
        require(actual == recorded, "canvas_result", f"Canvas {index} does not reproduce.")
    for index, (recorded, row) in enumerate(zip(prompts, frozen["rows"])):
        actual, _ = prompt_case(row, engine, renderer, index=index)
        require(actual == recorded, "prompt_result", f"Prompt {row['id']} does not reproduce.")
    perf = read_json(directory / "performance.json")
    times = perf["prompt_generation_ms"]
    require(len(times) == 320 and all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in times) and
            perf["max_process_rss_bytes"] > 0 and perf["hardware"]["hardware"] and perf["demo_render_pair_ms"] > 0,
            "performance", "Invalid performance observations.")
    require(aggregate(prompts, times) == report["prompt_summary"], "counters", "Prompt summary differs from raw data.")
    return {"verified": True, "source": source, **report["counts"], **report["prompt_summary"]}
