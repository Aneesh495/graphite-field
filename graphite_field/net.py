"""Layout prediction and local causal stroke decoding."""
from __future__ import annotations

import math
import pickle
import statistics
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .core import Drawing, SUBJECTS, Stroke, VIEWS, canonical, digest, require
from .corpus import DATA_VERSION, manifest
from .geometry import ordered, project, random_for, reference_marks, resample, unit

FORMAT = 2
MASK = 24
COARSE = 6
BINS = 64
PAD = BINS
FIELDS = 14
WINDOWS = 25
LOCAL_HISTORY = 7
FEATURES = 19
WIDTH = 64
MAX_CHECKPOINT = 12_000_000


def scene_features(kind, view, density, softness, shadow, x, y, size, count):
    phase = math.radians(shadow)
    f = [float(kind == k) for k in SUBJECTS] + [float(view == v) for v in VIEWS]
    return [*f, density, softness, math.cos(phase), math.sin(phase), x, y, size, count / 6]


class Planner(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(FEATURES, 96), nn.GELU(), nn.Linear(96, 96), nn.GELU())
        self.mask = nn.Linear(96, MASK * MASK)
        self.depth_density = nn.Linear(96, 2)

    def forward(self, context):
        shared = self.shared(context)
        return self.mask(shared), self.depth_density(shared)


class WindowDecoder(nn.Module):
    def __init__(self, local=True):
        super().__init__()
        self.local = local
        self.token = nn.Embedding(PAD + 1, 12)
        self.previous = nn.Linear(FIELDS * 12, WIDTH)
        self.step = nn.Embedding(WINDOWS, WIDTH)
        self.material = nn.Linear(FEATURES + COARSE * COARSE, WIDTH)
        self.layer = nn.Embedding(3, WIDTH)
        basic = nn.TransformerEncoderLayer(WIDTH, 4, 128, dropout=0, activation="gelu",
                                            batch_first=True, norm_first=True)
        self.causal = nn.TransformerEncoder(basic, num_layers=2, enable_nested_tensor=False)
        self.simple = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
        self.head = nn.Linear(WIDTH, FIELDS * BINS)
        self.end = nn.Linear(WIDTH, 1)

    def _state(self, context, layer, tokens, offset=0):
        length = tokens.shape[1]
        steps = torch.arange(offset, offset + length, device=tokens.device)
        features = self.previous(self.token(tokens).flatten(-2))
        features = features + self.step(steps) + self.material(context)[:, None] + self.layer(layer)[:, None]
        if self.local:
            earlier = steps[:, None] - steps[None, :]
            attention = (earlier < 0) | (earlier > LOCAL_HISTORY)
            state = self.causal(features, mask=attention)
        else:
            state = features + self.simple(features)
        return state

    def forward(self, context, layer, tokens):
        state = self._state(context, layer, tokens)
        return self.head(state).unflatten(-1, (FIELDS, BINS)), self.end(state).squeeze(-1)

    def forward_last(self, context, layer, tokens):
        """Inference-only final position; keep the original absolute position indices.

        Each local causal layer can reach at most LOCAL_HISTORY earlier positions.
        Stacking layers composes that radius; pointwise decoding needs one token.
        Prefix positions outside that receptive field cannot change the final state.
        """
        length = tokens.shape[1]
        span = 1 + LOCAL_HISTORY * len(self.causal.layers) if self.local else 1
        offset = max(0, length - span)
        state = self._state(context, layer, tokens[:, offset:], offset)[:, -1:]
        return self.head(state).unflatten(-1, (FIELDS, BINS)), self.end(state).squeeze(-1)


def coarse_mask(values):
    return values.reshape(-1, COARSE, MASK // COARSE, COARSE, MASK // COARSE).mean((2, 4)).flatten(1)


def quantize(line, pressure, tilt, width, lift):
    values = [v for point in line for v in point]
    return [round(min(1, max(0, v)) * (BINS - 1))
            for v in (*values, pressure, (tilt + 1) / 2, width / .008, lift)]


def hatch_basis(shadow, layer):
    angle = math.radians(shadow + 18 + (layer - 1) * 67)
    return math.cos(angle), math.sin(angle)


def hatch_coordinates(points, shadow, layer):
    dx, dy = hatch_basis(shadow, layer)
    scale = math.sqrt(2)
    return [(0.5 + ((x - .5) * dx + (y - .5) * dy) / scale,
             0.5 + ((y - .5) * dx - (x - .5) * dy) / scale) for x, y in points]


def hatch_segment(values, shadow, layer, mask):
    """Decode one predicted ruled line and clip it to the learned silhouette."""
    dx, dy = hatch_basis(shadow, layer)
    scale = math.sqrt(2)
    start, end = sorted((values[0], values[8]))
    offset = statistics.median(values[1:10:2])
    along = (np.linspace(start, end, 45) - .5) * scale
    across = (offset - .5) * scale
    x = .5 + along * dx - across * dy
    y = .5 + along * dy + across * dx
    ix = np.clip(np.rint(x * (MASK - 1)).astype(int), 0, MASK - 1)
    iy = np.clip(np.rint(y * (MASK - 1)).astype(int), 0, MASK - 1)
    inside = (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1) & (mask[iy, ix] > .46)
    cuts = np.flatnonzero(np.diff(np.r_[False, inside, False])).reshape(-1, 2)
    return [((float(x[a]), float(y[a])), (float(x[b - 1]), float(y[b - 1])))
            for a, b in cuts if b - a >= 4 and end - start >= .022]


def silhouette_boundary(mask):
    """Trace the outer directed pixel edges of a predicted occupancy mask."""
    inside = mask > .53
    adjacency = {}
    for y, x in zip(*np.nonzero(inside)):
        for (adjacent_x, adjacent_y), a, b in (
            ((x, y - 1), (x, y), (x + 1, y)),
            ((x + 1, y), (x + 1, y), (x + 1, y + 1)),
            ((x, y + 1), (x + 1, y + 1), (x, y + 1)),
            ((x - 1, y), (x, y + 1), (x, y)),
        ):
            if not (0 <= adjacent_x < MASK and 0 <= adjacent_y < MASK and inside[adjacent_y, adjacent_x]):
                adjacency.setdefault(a, []).append(b)
    # Directed edges have occupied pixels on their right. At a corner
    # shared by diagonal pixels, follow the right-turn continuation instead
    # of the insertion order, which can splice separate loops together.
    def direction(a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        return 0 if dx > 0 else 1 if dy > 0 else 2 if dx < 0 else 3

    turn_priority = {1: 0, 0: 1, 3: 2, 2: 3}
    contours = []
    while adjacency:
        start = min(adjacency)
        point = start
        previous = None
        polygon = [start]
        while point in adjacency:
            options = adjacency[point]
            index = 0
            if previous is not None and len(options) > 1:
                incoming = direction(previous, point)
                index = min(range(len(options)), key=lambda i: turn_priority[
                    (direction(point, options[i]) - incoming) % 4])
            target = options.pop(index)
            if not options:
                del adjacency[point]
            polygon.append(target)
            previous, point = point, target
            if point == start:
                contours.append(polygon[:-1])
                break
    if not contours:
        return []
    polygon = max(contours, key=len)
    # Relax the stair steps without moving the recognizable corners far from
    # the occupied mask. Average over neighboring pixel edges in contour order.
    averaged = []
    for index, vertex in enumerate(polygon):
        a, b = polygon[index - 1], polygon[(index + 1) % len(polygon)]
        averaged.append(tuple(unit((a[j] + 2 * vertex[j] + b[j]) / (4 * MASK)) for j in range(2)))
    return averaged


def guide_contour(rows, mask):
    boundary = silhouette_boundary(mask)
    if not boundary or len(rows) < 7:
        return None
    first = tuple(v / (BINS - 1) for v in rows[0][:2])
    start = min(range(len(boundary)), key=lambda i: math.dist(first, boundary[i]))
    rotated = boundary[start:] + boundary[:start]
    guides = resample([*rotated, rotated[0]], 29)
    reverse = list(reversed(guides))
    decoded = [[tuple(v / (BINS - 1) for v in row[i:i + 2]) for i in range(0, 10, 2)]
               for row in rows[:7]]
    def mismatch(path):
        return sum(math.dist(path[window * 4 + point], pair)
                   for window, sequence in enumerate(decoded) for point, pair in enumerate(sequence))
    anchors = min((guides, reverse), key=mismatch)
    result = []
    for window, points in enumerate(decoded):
        sequence = []
        for index, (raw_x, raw_y) in enumerate(points):
            x, y = anchors[window * 4 + index]
            if index in (0, 4):
                sequence.append((x, y))
            else:
                sequence.append((unit(x + max(-.021, min(.021, (raw_x - x) * .12))),
                                 unit(y + max(-.021, min(.021, (raw_y - y) * .12)))))
        result.append(sequence)
    return result


def infer_batch(decoder, context, layer, cap, random=None):
    n = len(layer)
    tokens = torch.full((n, 1, FIELDS), PAD, dtype=torch.long)
    result = [[] for _ in range(n)]
    ended = [False for _ in range(n)]
    for step in range(cap):
        output, stop = decoder.forward_last(context, layer, tokens)
        values = output[:, -1].argmax(dim=-1)
        for item in range(n):
            if stop[item, -1].item() > .40 and step >= (7 if layer[item] == 0 else 5):
                ended[item] = True
            if not ended[item]:
                row = values[item].tolist()
                if random is not None:
                    # Preserve geometry while varying medium-related tokens only.
                    for field in (10, 11):
                        choices = output[item, -1, field].topk(3).indices.tolist()
                        row[field] = random.choices(choices, [8, 2, 1])[0]
                result[item].append(row)
        if all(ended):
            break
        tokens = torch.cat((tokens, values[:, None]), dim=1)
    return result


def load_checkpoint(path: Path, expected_data=None):
    require(path.is_file() and 0 < path.stat().st_size <= MAX_CHECKPOINT,
            "checkpoint", "Checkpoint is missing or exceeds 12 MiB.")
    raw = path.read_bytes()
    try:
        import io
        data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        require(isinstance(data, dict) and set(data) == {"meta", "planner", "decoder"},
                "checkpoint", "Invalid checkpoint schema.")
        meta = data["meta"]
        expected = expected_data or digest(canonical(manifest()))
        require(meta["format"] == FORMAT and meta["data_version"] == DATA_VERSION and
                meta["dataset"] == expected, "checkpoint_lineage", "Checkpoint corpus or format mismatch.")
        require(type(meta["local"]) is bool and type(meta["steps"]) is int and meta["steps"] > 0
                and type(meta["seed"]) is int and isinstance(meta["training_sha256"], str)
                and len(meta["training_sha256"]) == 64,
                "checkpoint", "Incomplete training provenance.")
        planner, decoder = Planner(), WindowDecoder(meta["local"])
        planner.load_state_dict(data["planner"], strict=True)
        decoder.load_state_dict(data["decoder"], strict=True)
        require(all(torch.isfinite(param).all().item() for model in (planner, decoder) for param in model.parameters()),
                "checkpoint", "Checkpoint contains nonfinite parameters.")
    except (KeyError, TypeError, RuntimeError, EOFError, ValueError, OSError, IndexError, pickle.UnpicklingError) as exc:
        from .core import FieldError
        if isinstance(exc, FieldError):
            raise
        raise FieldError("checkpoint", f"Checkpoint could not be loaded ({type(exc).__name__}).") from exc
    return planner.eval(), decoder.eval(), meta, digest(raw)


class LearnedEngine:
    def __init__(self, checkpoint):
        torch.set_num_threads(1)
        self.planner, self.decoder, self.meta, identity = load_checkpoint(Path(checkpoint))
        self.identity = "learned:" + identity

    @torch.inference_mode()
    def plan(self, scene):
        x = torch.tensor([scene_features(s.kind, scene.view, scene.density, scene.softness, scene.shadow,
                                         s.x, s.y, s.size, len(scene.subjects)) for s in scene.subjects])
        logits, traits = self.planner(x)
        return x, logits.sigmoid(), traits.sigmoid()

    @torch.inference_mode()
    def generate(self, scene):
        scene.validate()
        x, masks, traits = self.plan(scene)
        context = torch.cat((x, coarse_mask(masks)), dim=-1).repeat_interleave(3, dim=0)
        layers = torch.tensor([0, 1, 2] * len(scene.subjects))
        rng = random_for(scene.seed, "learned")
        windows = infer_batch(self.decoder, context, layers, 19, rng)
        # The compositor still owns construction, cast shadow, grain and smudge.
        # It never supplies subject contours to a learned render.
        fixed = reference_marks(scene)
        marks = [s for s in fixed if s.layer in ("construction", "grain", "smudge")
                 or s.subject < 0]
        for slot, subject in enumerate(scene.subjects):
            for layer, label in enumerate(("contour", "hatch", "crosshatch")):
                previous = None
                rows = windows[slot * 3 + layer]
                occupancy = masks[slot].numpy().reshape(MASK, MASK)
                guides = guide_contour(rows, occupancy) if label == "contour" else None
                for index, row in enumerate(rows):
                    vals = [v / (BINS - 1) for v in row]
                    if label == "contour":
                        segment = list(zip(vals[:10:2], vals[1:10:2]))
                        if guides is not None and index < len(guides):
                            segment = guides[index]
                        elif index >= 7:
                            gap = math.dist(segment[0], segment[-1])
                            length = sum(math.dist(a, b) for a, b in zip(segment, segment[1:]))
                            if length > max(.28, gap * 1.9):
                                continue
                        elif vals[13] < .5 and previous is not None:
                            segment[0] = previous
                        previous = segment[-1]
                        segments = [segment]
                    else:
                        segments = hatch_segment(vals, scene.shadow, layer, occupancy)
                    for part, segment in enumerate(segments):
                        points = project(subject, segment, scene.view)
                        pigment = .75 + .32 * traits[slot, 1].item()
                        if label != "contour":
                            facing = sum(x for x, _ in segment) / len(segment)
                            pigment *= .54 + .32 * facing
                        marks.append(Stroke(f"ml-{slot}-{label}-{index}-{part}", label, slot, points,
                                            round(vals[10] * pigment, 5),
                                            2 * vals[11] - 1, max(.0004, vals[12] * .008),
                                            round(traits[slot, 0].item() * 700) + index * 7))
        # Cast marks are a declared reference overlay. Their direction is explicit.
        from .geometry import cast_marks
        for slot, subject in enumerate(scene.subjects):
            def put(layer, line, pressure, width, *, absolute, tilt):
                serial = len(marks)
                marks.append(Stroke(f"cast-{serial}", layer, slot, tuple(line),
                                    pressure, tilt, width, 5600 + serial))

            cast_marks(scene, slot, put)
        return Drawing(scene, ordered(marks), engine=self.identity).validate()
