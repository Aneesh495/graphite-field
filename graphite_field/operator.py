"""Shared generation and editing commands."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
from PIL import Image

from .core import Box, Drawing, FieldError, atomic_write, canonical, change_stroke, digest, parse_prompt, require
from .geometry import reference_drawing
from .render import Renderer, clip_mask, encode_image, erase, redraw, svg_lines

DEMO_PROMPT = "Moonlit one lamp at center, one sphere at left and one vase at right. Rough paper, soft pencil, deep crosshatching. Shadows down-right."


def engine_for(checkpoint):
    if checkpoint is None:
        return None
    try:
        from .net import LearnedEngine
    except ImportError as exc:
        raise FieldError("ml_dependency", "Install the learn extra to load a checkpoint.") from exc
    return LearnedEngine(Path(checkpoint))


def generate(prompt, controls=None, engine=None):
    controls = {} if controls is None else controls
    require(isinstance(controls, dict) and not set(controls) - {"seed", "paper", "softness", "shadow", "density", "view"},
            "controls", "Unsupported drawing controls.")
    scene = parse_prompt(prompt, **controls)
    return reference_drawing(scene) if engine is None else engine.generate(scene)


def rectangle(value):
    try:
        if isinstance(value, dict):
            return Box(**value).validate()
        return Box(*value).validate()
    except (TypeError, ValueError) as exc:
        if isinstance(exc, FieldError):
            raise
        raise FieldError("box", "Use four normalized rectangle coordinates.") from exc


def apply_edit(drawing, action, data, engine=None):
    if action == "redraw":
        protect = data.get("protect", [])
        require(isinstance(protect, list) and len(protect) <= 12, "protect", "Use at most 12 keep-out rectangles.")
        return redraw(drawing, rectangle(data["region"]), tuple(rectangle(b) for b in protect),
                      data["shadow"], data["detail"], engine=engine)
    if action == "erase":
        points = data["points"]
        require(isinstance(points, list) and 1 <= len(points) <= 128 and
                all(isinstance(p, list) and len(p) == 2 for p in points),
                "erase", "Use 1 to 128 eraser points.")
        return erase(drawing, points, data.get("pressure", .76), data.get("width", .019))
    if action == "stroke":
        return change_stroke(drawing, data["mark"], data.get("pressure"), data.get("delete") is True)
    raise FieldError("action", "Unknown edit action.")


def export(drawing, renderer, fmt, width, height, dpi=300):
    if fmt == "svg":
        return svg_lines(drawing)
    return encode_image(renderer.render(drawing, width, height), fmt, dpi)


def demo(directory, engine=None):
    directory.mkdir(parents=True, exist_ok=True)
    renderer = Renderer()
    start = time.monotonic()
    original = generate(DEMO_PROMPT, {"seed": 42}, engine)
    generation = time.monotonic() - start
    region = Box(.56, .53, .96, .87)
    protect = (Box(.67, .55, .82, .67),)
    edited = redraw(original, region, protect, 178, original.scene.density, engine)
    width, height = 960, 768
    start = time.monotonic()
    before = renderer.render(original, width, height)
    after = renderer.render(edited, width, height)
    render_time = time.monotonic() - start
    a, b = np.asarray(before), np.asarray(after)
    delta = np.any(a != b, axis=-1)
    eligible = clip_mask(region, protect, width, height)
    require(delta.any() and not (delta & ~eligible).any(), "demo", "Demo failed its region invariants.")
    controls = []
    alpha = None
    for replicate in range(4):
        modes = ("graphite", "alpha") if replicate % 2 == 0 else ("alpha", "graphite")
        for mode in modes:
            control_renderer = Renderer(max_tiles=0)
            sample_start = time.monotonic()
            image = control_renderer.render(original, width, height, mode=mode)
            elapsed = (time.monotonic() - sample_start) * 1000
            controls.append({"replicate": replicate, "mode": mode, "ms": round(elapsed, 4),
                             "rgb_sha256": digest(image.tobytes())})
            if mode == "alpha":
                alpha = image
    original_ids = {m.id for m in original.strokes}
    record = {
        "version": 1, "prompt": DEMO_PROMPT, "engine": original.engine,
        "original_drawing": original.identity, "edited_drawing": edited.identity,
        "region": asdict(region), "protect": [asdict(b) for b in protect],
        "shadow_before": original.scene.shadow, "shadow_after": edited.patches[-1].shadow,
        "width": width, "height": height, "changed_pixels": int(delta.sum()),
        "eligible_pixels": int(eligible.sum()), "outside_changed_pixels": int((delta & ~eligible).sum()),
        "base_stroke_ids": sorted(original_ids), "replacement_ids": sorted(
            m.id for m in edited.patches[-1].strokes if m.id not in original_ids),
        "generation_ms": round(generation * 1000, 2), "render_pair_ms": round(render_time * 1000, 2),
        "same_stroke_alpha_control": {"samples": controls,
                                      "different_pixels": int(np.any(a != np.asarray(alpha), axis=-1).sum())},
    }
    assets = {
        "original.json": original.encode(), "edited.json": edited.encode(),
        "before.png": encode_image(before), "after.png": encode_image(after),
        "alpha-control.png": encode_image(alpha),
        "changed-mask.png": encode_image(Image.fromarray(delta.astype(np.uint8) * 255)),
        "construction.png": encode_image(renderer.render(original, width, height, layers=["construction"])),
        "print.pdf": export(edited, renderer, "pdf", 2400, 1920),
        "centerlines.svg": svg_lines(edited),
    }
    record["sha256"] = {name: digest(data) for name, data in assets.items()}
    for name, data in assets.items():
        atomic_write(directory / name, data)
    atomic_write(directory / "demo.json", canonical(record) + b"\n")
    return record
