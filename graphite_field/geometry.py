"""Reference scene geometry and supervised mark targets."""
from __future__ import annotations

from dataclasses import dataclass
import math
from random import Random

from PIL import Image, ImageDraw

from .core import Drawing, LAYERS, Stroke, canonical, digest
from .lettering import lettering


@dataclass(frozen=True)
class Shape:
    exterior: tuple[tuple[float, float], ...]
    details: tuple[tuple[tuple[float, float], ...], ...] = ()


def ellipse(cx, cy, rx, ry, n=44):
    return tuple((cx + rx * math.cos(i / n * math.tau), cy + ry * math.sin(i / n * math.tau))
                 for i in range(n + 1))


def shape(kind, view="three-quarter", variant=0):
    a = (-.05, .03, .00, .06, -.025, .045, -.035)[variant % 7]
    if kind == "sphere":
        return Shape(ellipse(.5, .5, .43 + a / 3, .43 - a / 3))
    if kind == "cube":
        if view == "front":
            return Shape(((.12, .12), (.88, .12), (.88, .88), (.12, .88)))
        peak = .56 if view == "overhead" else .42
        return Shape(((.10, .27), (.42 + a, .085), (.88, .21), (.88, .74), (.54, .93), (.10, .77)),
                     (((.10, .27), (.54, peak), (.88, .21)), ((.54, peak), (.54, .93))))
    if kind == "cone":
        base = ellipse(.5, .80, .41, .115)
        return Shape(((.52 + a, .07), *base[:23][::-1]), (base,))
    if kind == "lamp":
        # Shade, stem and foot share a single closed silhouette.
        return Shape(((.34 + a, .08), (.66 - a, .08), (.89, .50), (.56, .55), (.56, .83),
                      (.76, .88), (.77, .93), (.23, .93), (.24, .88), (.44, .83), (.44, .55), (.11, .50)),
                     (((.11, .50), (.28, .46), (.53, .46), (.74, .47), (.89, .50)),
                      ((.34 + a, .08), (.28, .46)), ((.66 - a, .08), (.74, .47)),
                      ((.24, .88), (.49, .90), (.76, .88))))
    if kind == "vase":
        return Shape(((.35, .10), (.65, .10), (.66, .14), (.60, .20), (.61, .34), (.73, .48),
                      (.82 + a, .62), (.82 + a, .75), (.76, .85), (.65, .92), (.36, .92),
                      (.24, .86), (.18 - a, .75), (.18 - a, .62), (.26, .48), (.39, .34),
                      (.40, .20), (.34, .14)),
                     (ellipse(.50, .115, .15, .027, 24), ((.23, .79), (.40, .81), (.64, .81), (.78, .79))))
    if kind == "pine":
        return Shape(((.50 + a, .04), (.63, .27), (.59, .27), (.75, .44), (.69, .44), (.85, .62),
                      (.77, .62), (.94, .80), (.56, .76), (.55, .95), (.45, .95), (.44, .76),
                      (.06, .80), (.23, .62), (.15, .62), (.31, .44), (.25, .44), (.41, .27), (.37, .27)),
                     (((.50, .25), (.50, .77)),))
    if kind == "house":
        return Shape(((.06, .42), (.38 + a, .12), (.66, .15), (.93, .41), (.86, .44), (.86, .83),
                      (.32, .91), (.13, .82), (.13, .44)),
                     (((.06, .42), (.35, .51), (.93, .41)), ((.35, .51), (.32, .91)),
                      ((.53, .87), (.53, .63), (.68, .61), (.68, .85)),
                      ((.17, .55), (.27, .58), (.27, .70), (.17, .68), (.17, .55))))
    if kind == "figure":
        return Shape(((.42, .06), (.57, .06), (.64, .14), (.62, .27), (.57, .32),
                      (.69, .36), (.79, .56), (.72, .61), (.63, .47), (.62, .65), (.67, .92),
                      (.55, .94), (.50, .71), (.45, .94), (.33, .92), (.38, .65), (.37, .47),
                      (.28, .61), (.21, .56), (.31, .36), (.43, .32), (.38, .27), (.36, .14)),
                     (((.40, .19), (.60, .19)), ((.43, .40), (.57, .40)), ((.38, .63), (.63, .63))))
    raise KeyError(kind)


def closed(points):
    return points if points[0] == points[-1] else (*points, points[0])


def mask(kind, view, variant, size=24):
    bitmap = Image.new("L", (size, size))
    ImageDraw.Draw(bitmap).polygon([(round(x * (size - 1)), round(y * (size - 1)))
                                    for x, y in shape(kind, view, variant).exterior], fill=255)
    return bitmap


def unit(value):
    return round(float(min(1., max(0., value))), 7)


def project(subject, points, view):
    scale_x = subject.size * (0.78 if subject.kind in {"lamp", "pine", "figure"} else 1)
    scale_y = subject.size * (0.80 if view == "overhead" else 1.0)
    return tuple((unit(subject.x + (x - .5) * scale_x), unit(subject.y + (y - .5) * scale_y))
                 for x, y in points)


def contained(point, polygon):
    x, y = point
    inside = False
    for (x1, y1), (x2, y2) in zip(polygon, (*polygon[1:], polygon[0])):
        if ((y1 > y) != (y2 > y)) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def line_segments(polygon, angle, spacing):
    """Intersect equally spaced lines with the polygon using an even-odd fill."""
    dx, dy = math.cos(angle), math.sin(angle)
    projected = [(x * dx + y * dy, y * dx - x * dy) for x, y in polygon]
    cursor = min(y for _, y in projected) + spacing / 2
    end = max(y for _, y in projected)
    while cursor < end:
        cuts = []
        for (x1, y1), (x2, y2) in zip(projected, (*projected[1:], projected[0])):
            if (y1 > cursor) != (y2 > cursor):
                cuts.append(x1 + (x2 - x1) * (cursor - y1) / (y2 - y1))
        cuts.sort()
        for left, right in zip(cuts[::2], cuts[1::2]):
            if right - left > .024:
                yield tuple((unit(x * dx - cursor * dy), unit(x * dy + cursor * dx)) for x in (left, right))
        cursor += spacing


def resample(points, count):
    distances = [math.dist(a, b) for a, b in zip(points, points[1:])]
    total = sum(distances)
    if not total:
        return [points[0]] * count
    result = []
    start = 0.0
    edge = 0
    for index in range(count):
        distance = total * index / (count - 1)
        while edge < len(distances) - 1 and distance > start + distances[edge]:
            start += distances[edge]
            edge += 1
        factor = (distance - start) / distances[edge] if distances[edge] else 0
        a, b = points[edge:edge + 2]
        result.append(tuple(unit(x + (y - x) * factor) for x, y in zip(a, b)))
    return result


def outline_windows(kind, view, variant):
    form = shape(kind, view, variant)
    outer = resample(closed(form.exterior), 29)
    details = [resample(line, 5) for line in form.details]
    return [outer[i:i + 5] for i in range(0, 28, 4)] + details


def shade_windows(kind, view, variant, density, shadow):
    form = shape(kind, view, variant)
    angle = math.radians(shadow + 18)
    for mode, slope in enumerate((angle, angle + math.radians(67))):
        paths = list(line_segments(form.exterior, slope, .115 - .077 * density + mode * .016))
        yield paths[:24]


def ordered(strokes):
    return tuple(sorted(strokes, key=lambda stroke: (LAYERS.index(stroke.layer), stroke.frame)))


def random_for(*inputs):
    return Random(int(digest(canonical(inputs))[:16], 16))


def reference_marks(scene, *, include_cast=True):
    marks = []
    rand = random_for(scene.seed, "paper-marks")
    for slot, subject in enumerate(scene.subjects):
        frame = slot * 800
        variant = scene.seed % 7
        form = shape(subject.kind, scene.view, variant)

        def add(layer, line, pressure, width, *, absolute=False, tilt=0.0):
            number = len(marks)
            marks.append(Stroke(f"ref-{number}", layer, slot, tuple(line) if absolute else project(subject, line, scene.view),
                                round(pressure, 5), tilt, width, frame + number))

        if include_cast:
            cast_marks(scene, slot, add)
        for line in (ellipse(.5, .5, .46, .455, 32), ((.50, .04), (.50, .96)),
                     ((.04, .49), (.96, .49))):
            add("construction", line, .14, .0011)
        for i, line in enumerate((closed(form.exterior), *form.details)):
            add("contour", line, .76 if i == 0 else .56, .0024 if i == 0 else .0017)
        for mode, paths in enumerate(shade_windows(subject.kind, scene.view, variant, scene.density, scene.shadow)):
            for line in paths:
                center = (line[0][0] + line[1][0]) / 2
                add(("hatch", "crosshatch")[mode], line, .27 + .34 * center + rand.uniform(-.05, .05),
                    .0017 + mode * .0002, tilt=.28)
        for _ in range(int(22 + scene.density * 48)):
            x, y = rand.uniform(.07, .93), rand.uniform(.08, .92)
            if contained((x, y), form.exterior) and rand.random() < x + .12:
                add("grain", ((x, y),), rand.uniform(.16, .48), rand.uniform(.0009, .0035), tilt=.61)
        for y in (.61, .70, .78):
            if contained((.63, y), form.exterior) and contained((.72, y), form.exterior):
                add("smudge", ((.63, y), (.72, y)), .20, .011, tilt=.55)
    if scene.atmosphere == "moon":
        marks.extend(atmosphere_marks(scene))
    marks.extend(lettering(scene))
    return ordered(marks)


def cast_marks(scene, slot, add):
    subject = scene.subjects[slot]
    size = subject.size
    foot = (subject.x + .02 * size, subject.y + .40 * size)
    angle = math.radians(scene.shadow)
    dx, dy = math.cos(angle), math.sin(angle)
    for i in range(17):
        offset = (i - 8) * size / 82
        length = size * (0.66 - abs(i - 8) * .040)
        x, y = foot[0] - dy * offset, foot[1] + dx * offset
        add("hatch" if i % 2 == 0 else "crosshatch",
            ((unit(x), unit(y)), (unit(x + dx * length), unit(y + dy * length * .56))),
            .42 - abs(i - 8) * .030, .0024, absolute=True, tilt=.44)
    add("smudge", (tuple(map(unit, foot)), (unit(foot[0] + dx * size * .31), unit(foot[1] + dy * size * .23))),
        .33, .017, absolute=True, tilt=.62)


def atmosphere_marks(scene):
    rand = random_for(scene.seed, "sky")
    marks = []
    moon = (.21, .24)
    for i in range(26):
        y = .13 + i * .026
        x = .09 + rand.random() * .055
        far = .91 - rand.random() * .12
        points = [(unit(x), unit(y)), (unit(far), unit(y - .026))]
        for subject in scene.subjects:
            if abs(subject.y - y) < subject.size * .47:
                points = [(unit(x), unit(y)), (unit(min(far, max(x, subject.x - .57 * subject.size))), unit(y - .012))]
                break
        if math.dist((.21, y), moon) > .048:
            marks.append(Stroke(f"sky-{i}", "construction", -1, tuple(points), .075, .1, .001, i))
    marks.append(Stroke("moon-rim", "contour", -1, ellipse(*moon, .047, .047, 36), .23, .4, .0016, 35))
    return marks


def reference_drawing(scene):
    return Drawing(scene, reference_marks(scene)).validate()
