"""Tiled pigment deposition, paper tooth and clipped edit compositing."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
import io
import math
import threading

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .core import Box, Drawing, LAYERS, Patch, Stroke, finite, require
from .geometry import reference_marks

TILE = 128
HALO = 24
MAX_PIXELS = 8_400_000
MODES = ("graphite", "alpha")
PAPER_BASE = np.array([.927, .879, .792], dtype=np.float32)
INK = np.array([.017, .021, .025], dtype=np.float32)


def view_size(width, height):
    require(type(width) is int and type(height) is int and 64 <= width <= 4096 and
            64 <= height <= 4096 and width * height <= MAX_PIXELS,
            "dimensions", "Use dimensions between 64 and 4,096 pixels and at most 8.4 megapixels.")
    return width, height


def to_srgb(rgb, mode):
    if mode != "alpha":
        rgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055)
    return np.rint(np.clip(rgb, 0., 1.) * 255).astype(np.uint8)


def paper_tooth(x, y, seed, paper):
    x = np.asarray(x, dtype=np.uint32)
    y = np.asarray(y, dtype=np.uint32)
    seed = np.uint32(seed)
    texture = (x * np.uint32(0x1F123BB5)) ^ (y * np.uint32(0x5F356495)) ^ seed
    texture = (texture ^ (texture >> 13)) * np.uint32(0x45D9F3B)
    fine = ((texture ^ (texture >> 16)) & 1023).astype(np.float32) / 1023
    fiber = (np.sin(x * .195 + y * .135) + 1) * .5
    scale = {"smooth": .23, "vellum": .53, "rough": .86}[paper]
    return ((fine * .83 + fiber * .17 - .5) * scale).astype(np.float32)


def tips(stroke, width, height, x0, y0):
    radius = max(.50, stroke.width * min(width, height) * .53)
    squash = 1 + abs(stroke.tilt) * .63
    points = [(x * (width - 1) - x0, y * (height - 1) - y0) for x, y in stroke.points]
    return radius * squash, radius / squash, points


def footprint(stroke, width, height, bounds):
    x0, y0, x1, y1 = bounds
    rx, ry, points = tips(stroke, width, height, x0, y0)
    left = max(0, math.floor(min(x for x, _ in points) - rx - 2))
    right = min(x1 - x0, math.ceil(max(x for x, _ in points) + rx + 3))
    top = max(0, math.floor(min(y for _, y in points) - ry - 2))
    bottom = min(y1 - y0, math.ceil(max(y for _, y in points) + ry + 3))
    if left >= right or top >= bottom:
        return None
    scale = 3
    image = Image.new("L", ((right - left) * scale, (bottom - top) * scale))
    pen = ImageDraw.Draw(image)
    coords = [((x - left) * scale, (y - top) * scale) for x, y in points]
    if len(coords) > 1:
        pen.line(coords, fill=255, width=max(1, round(ry * 2 * scale)), joint="curve")
    for x, y in coords:
        pen.ellipse((x - rx * scale, y - ry * scale, x + rx * scale, y + ry * scale), fill=255)
    mask = image.resize((right - left, bottom - top), Image.Resampling.BOX)
    return (slice(top, bottom), slice(left, right)), np.asarray(mask, dtype=np.float32) / 255


def smear(values, sigma):
    plane = Image.fromarray(np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8))
    return np.asarray(plane.filter(ImageFilter.GaussianBlur(sigma)), dtype=np.float32) / 255


def deposition(strokes, scene, width, height, bounds, mode):
    x0, y0, x1, y1 = bounds
    tooth = paper_tooth(np.arange(x0, x1)[None, :], np.arange(y0, y1)[:, None], scene.seed, scene.paper)
    values = np.zeros_like(tooth)
    wear = np.zeros_like(tooth)
    for stroke in strokes:
        coverage = footprint(stroke, width, height, bounds)
        if coverage is None:
            continue
        index, opacity = coverage
        pressure = stroke.pressure
        mass = values[index]
        surface = wear[index]
        if stroke.layer == "eraser":
            erased = opacity * pressure
            mass *= 1 - erased * (.90 - surface * .25)
            surface[:] = np.minimum(1, surface + erased * .35)
        elif stroke.layer == "smudge" and mode == "graphite":
            sigma = max(1., min(5., min(width, height) * .004))
            field = smear(values, sigma)[index]
            mass[:] += (field - mass) * opacity * min(.9, pressure * 1.85)
            mass[:] += opacity * pressure * .10
        else:
            influence = opacity * pressure
            if mode == "graphite":
                medium = .64 + scene.softness * .92
                receptive = np.clip(1 + tooth[index] * (1.3 - pressure) * 1.7 - surface * .28, .36, 1.52)
                influence *= medium * receptive * .70
            mass[:] += (1 - mass) * influence
            np.clip(mass, 0, 1, out=mass)
    color = PAPER_BASE[None, None, :] + (tooth[..., None] * .093 - wear[..., None] * .012)
    if mode == "graphite":
        coverage = 1 - np.exp(-3.2 * values[..., None])
    else:
        color = np.broadcast_to(np.array([.966, .946, .902]), (*values.shape, 3))
        coverage = values[..., None]
    return to_srgb(color * (1 - coverage) + INK * coverage, mode)


def intersects(stroke, width, height, bounds):
    x0, y0, x1, y1 = bounds
    rx, ry, points = tips(stroke, width, height, x0, y0)
    xs, ys = zip(*points)
    return max(xs) + rx + 2 >= 0 and min(xs) - rx - 2 < x1 - x0 and \
        max(ys) + ry + 2 >= 0 and min(ys) - ry - 2 < y1 - y0


def clip_mask(region, protect, width, height, x0=0, y0=0, x1=None, y1=None):
    x = np.arange(x0, width if x1 is None else x1)[None, :]
    y = np.arange(y0, height if y1 is None else y1)[:, None]

    def mask(box):
        l, t, r, b = box.pixels(width, height)
        return (x >= l) & (x < r) & (y >= t) & (y < b)

    result = mask(region)
    for box in protect:
        result &= ~mask(box)
    return result


class Renderer:
    def __init__(self, max_tiles=160):
        self.max_tiles = max_tiles
        self.cache = OrderedDict()
        self.lock = threading.Lock()

    def tile(self, scene, strokes, width, height, limits, mode):
        x0, y0, x1, y1 = limits
        bounds = max(0, x0 - HALO), max(0, y0 - HALO), min(width, x1 + HALO), min(height, y1 + HALO)
        marks = tuple(s for s in strokes if intersects(s, width, height, bounds))
        key = ((scene.seed, scene.paper, scene.softness), marks, width, height, limits, mode)
        with self.lock:
            cached = self.cache.get(key)
            if cached is not None:
                self.cache.move_to_end(key)
                return cached
        tile = deposition(marks, scene, width, height, bounds, mode)
        ox, oy = x0 - bounds[0], y0 - bounds[1]
        tile = tile[oy:oy + y1 - y0, ox:ox + x1 - x0].copy()
        tile.setflags(write=False)
        with self.lock:
            self.cache[key] = tile
            self.cache.move_to_end(key)
            while len(self.cache) > self.max_tiles:
                self.cache.popitem(last=False)
        return tile

    def render(self, drawing: Drawing, width=850, height=680, mode="graphite", layers=None, frame=None):
        view_size(width, height)
        drawing.validate()
        require(mode in MODES and (layers is None or set(layers) <= set(LAYERS)),
                "render", "Invalid render mode or layer.")
        require(frame is None or (type(frame) is int and 0 <= frame <= 100_000),
                "frame", "Invalid replay frame.")

        def visible(strokes):
            return tuple(s for s in strokes if (layers is None or s.layer in layers)
                         and (frame is None or s.frame <= frame))

        result = np.empty((height, width, 3), dtype=np.uint8)
        base = visible(drawing.strokes)
        patches = [(patch, visible(patch.strokes)) for patch in drawing.patches] if frame is None else []
        for y in range(0, height, TILE):
            for x in range(0, width, TILE):
                right, bottom = min(x + TILE, width), min(y + TILE, height)
                bounds = (x, y, right, bottom)
                cell = result[y:bottom, x:right]
                cell[:] = self.tile(drawing.scene, base, width, height, bounds, mode)
                for patch, marks in patches:
                    l, t, r, b = patch.region.pixels(width, height)
                    if l >= right or r <= x or t >= bottom or b <= y:
                        continue
                    pixels = clip_mask(patch.region, patch.protect, width, height, *bounds)
                    if pixels.any():
                        replacement = self.tile(drawing.scene, marks, width, height, bounds, mode)
                        cell[pixels] = replacement[pixels]
        return Image.fromarray(result)


def redraw(drawing, region: Box, protect, shadow, detail, engine=None):
    region.validate()
    require(type(shadow) is int and 0 <= shadow < 360 and finite(detail), "patch", "Invalid shadow or detail.")
    require(len(drawing.patches) < 24, "limit", "Undo a patch before adding another.")
    changed_scene = replace(drawing.scene, shadow=shadow, density=detail)
    if drawing.engine.startswith("learned:"):
        require(engine is not None and engine.identity == drawing.engine,
                "checkpoint", "Reload the original checkpoint before regenerating marks.")
    fresh = engine.generate(changed_scene).strokes if drawing.engine.startswith("learned:") else reference_marks(changed_scene)
    keep_layers = {"construction", "contour", "grain", "eraser"}
    retained = [mark for mark in drawing.strokes if mark.layer in keep_layers]
    prefix = f"p{len(drawing.patches)}-"
    retained.extend(replace(mark, id=prefix + mark.id) for mark in fresh if mark.layer not in keep_layers)
    retained.sort(key=lambda s: (LAYERS.index(s.layer), s.frame))
    patch = Patch(region, tuple(protect), tuple(retained), shadow, detail)
    return replace(drawing, patches=(*drawing.patches, patch)).validate()


def erase(drawing, points, pressure=.76, width=.019):
    index = len(drawing.strokes)
    mark = Stroke(f"erase-{index}-{drawing.identity[:8]}", "eraser", -1,
                  tuple(tuple(p) for p in points), pressure, .0, width, 99999)
    patches = tuple(replace(p, strokes=(*p.strokes, mark)) for p in drawing.patches)
    return replace(drawing, strokes=(*drawing.strokes, mark), patches=patches).validate()


def encode_image(image, fmt="png", dpi=300):
    require(fmt in ("png", "pdf") and type(dpi) is int and 72 <= dpi <= 1200,
            "export", "Choose PNG or PDF and a DPI between 72 and 1,200.")
    buffer = io.BytesIO()
    image.save(buffer, format=fmt.upper(), dpi=(dpi, dpi))
    return buffer.getvalue()


def svg_lines(drawing):
    """Export editable centerlines for the construction and contour layers."""
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1000">']
    for layer in ("construction", "contour"):
        lines.append(f'<g id="{layer}" fill="none" stroke="#2e2925" stroke-linecap="round">')
        for mark in drawing.strokes:
            if mark.layer != layer:
                continue
            # SVG polylines with only one vertex have no visible segment.
            # Emit an explicit round dot for single-point centerlines.
            if len(set(mark.points)) == 1:
                x, y = mark.points[0]
                lines.append(f'<circle id="{mark.id}" cx="{x * 1000:.4f}" cy="{y * 1000:.4f}" '
                             f'r="{mark.width * 500:.3f}" fill="#2e2925" stroke="none" '
                             f'fill-opacity="{mark.pressure:.4f}"/>')
                continue
            coords = " ".join(f"{x * 1000:.4f},{y * 1000:.4f}" for x, y in mark.points)
            lines.append(f'<polyline id="{mark.id}" points="{coords}" stroke-width="{mark.width * 1000:.3f}" '
                         f'stroke-opacity="{mark.pressure:.4f}"/>')
        lines.append("</g>")
    lines.append("</svg>")
    return "\n".join(lines).encode()
