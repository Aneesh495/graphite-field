"""Versioned drawing and prompt contracts."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

VERSION = 1
SUBJECTS = ("sphere", "cube", "cone", "lamp", "vase", "pine", "house", "figure")
LAYERS = ("construction", "contour", "hatch", "crosshatch", "grain", "smudge", "eraser")
PAPERS = ("smooth", "vellum", "rough")
VIEWS = ("front", "three-quarter", "overhead")
SHADOWS = {"right": 0, "down-right": 35, "down": 90, "down-left": 145,
           "left": 180, "up-left": 215, "up": 270, "up-right": 325}
LOCATIONS = {
    "left": (0.24, 0.59), "center": (0.50, 0.49), "right": (0.76, 0.60),
    "upper-left": (0.24, 0.29), "upper-right": (0.76, 0.29),
    "lower-left": (0.25, 0.73), "lower-right": (0.75, 0.73),
    "top": (0.50, 0.28), "bottom": (0.50, 0.74),
}
NUMBER = dict(zip(("one", "two", "three", "four", "five", "six"), range(1, 7)))
ALIASES = {"circle": "sphere", "ball": "sphere", "box": "cube", "tree": "pine",
           "cabin": "house", "person": "figure", "character": "figure"}
SIGN_CLAUSE = re.compile(r'\bsign\s+reads\s*:?\s*', re.IGNORECASE | re.ASCII)
SIGN_TEXT = re.compile(r"[A-Za-z0-9 &'!?.+\-]{1,24}", re.ASCII)


class FieldError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def require(condition, code, message):
    if not condition:
        raise FieldError(code, message)


def finite(value, low=0.0, high=1.0):
    # Python integers are finite without a binary64 conversion. Range-check
    # them directly so out-of-range JSON integers raise our domain error.
    if type(value) is int:
        return low <= value <= high
    return type(value) is float and math.isfinite(value) and low <= value <= high


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path, limit=12_000_000):
    require(path.stat().st_size <= limit, "size", "JSON file exceeds the input limit.")
    try:
        return json.loads(path.read_bytes())
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise FieldError("json", "Invalid JSON document.") from exc


def atomic_write(path: Path, data: bytes):
    handle = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".graphite-", delete=False) as file:
            handle = Path(file.name)
            file.write(data)
            file.flush()
            import os
            os.fsync(file.fileno())
        handle.replace(path)
    finally:
        if handle is not None:
            handle.unlink(missing_ok=True)


@dataclass(frozen=True)
class Box:
    x0: float
    y0: float
    x1: float
    y1: float

    def validate(self):
        require(all(finite(v) for v in (self.x0, self.y0, self.x1, self.y1))
                and self.x0 < self.x1 and self.y0 < self.y1, "box", "Invalid canvas rectangle.")
        return self

    def pixels(self, width, height):
        return (math.floor(self.x0 * width), math.floor(self.y0 * height),
                math.ceil(self.x1 * width), math.ceil(self.y1 * height))


@dataclass(frozen=True)
class Subject:
    kind: str
    x: float
    y: float
    size: float

    def validate(self):
        require(self.kind in SUBJECTS and finite(self.x, 0.09, 0.91)
                and finite(self.y, 0.09, 0.91) and finite(self.size, 0.07, 0.42),
                "subject", "Invalid subject, position or scale.")
        return self


@dataclass(frozen=True)
class Scene:
    prompt: str
    subjects: tuple[Subject, ...]
    seed: int = 42
    paper: str = "vellum"
    softness: float = 0.68
    shadow: int = 35
    density: float = 0.74
    view: str = "three-quarter"
    atmosphere: str = "day"

    def validate(self):
        require(isinstance(self.prompt, str) and 1 <= len(self.prompt) <= 1000
                and 1 <= len(self.subjects) <= 6, "prompt", "Use 1 to 6 supported subjects.")
        require(type(self.seed) is int and 0 <= self.seed < 2**32, "seed", "Seed must be a 32-bit unsigned integer.")
        require(self.paper in PAPERS and self.view in VIEWS and self.atmosphere in ("day", "moon"),
                "medium", "Invalid paper, viewpoint or atmosphere.")
        require(finite(self.softness) and finite(self.density)
                and type(self.shadow) is int and 0 <= self.shadow < 360,
                "medium", "Invalid softness, density or shadow angle.")
        for subject in self.subjects:
            subject.validate()
        return self


def sign_request(prompt):
    """Read one explicit sign clause and isolate it from subject parsing."""
    clauses = list(SIGN_CLAUSE.finditer(prompt))
    if not clauses:
        return prompt, None
    require(len(clauses) == 1, "sign_text", "Use one sign clause per drawing.")
    clause = clauses[0]
    tail = prompt[clause.end():]
    if tail.startswith('"'):
        quoted = re.match(r'"([^"\n]+)"', tail)
        require(quoted is not None, "sign_text", "Close the sign text with double quotes.")
        caption, end = quoted.group(1), quoted.end()
    else:
        end = re.search(r"[.,;\n]", tail)
        end = end.start() if end else len(tail)
        caption = tail[:end]
    caption = " ".join(caption.split())
    require(SIGN_TEXT.fullmatch(caption) is not None, "sign_text",
            "Use 1 to 24 letters, digits, spaces or supported punctuation in a sign.")
    return prompt[:clause.start()] + " " + tail[end:], caption.upper()


def parse_prompt(prompt: str, **controls) -> Scene:
    require(isinstance(prompt, str) and 0 < len(prompt) <= 1000,
            "prompt", "Enter a prompt of up to 1,000 characters.")
    composition, _ = sign_request(prompt)
    words = composition.lower()
    alternatives = "|".join((*SUBJECTS, *ALIASES))
    expression = (
        rf"\b(?:(one|two|three|four|five|six|[1-6])\s+)?"
        rf"({alternatives})(?:s|es)?\b"
        rf"(?:\s+(?:at\s+(?:the\s+)?|on\s+the\s+|in\s+the\s+)?"
        rf"(\d*\.\d+)\s*[,/]\s*(\d*\.\d+)"
        rf"|\s+(?:(?:at|on|in)\s+(?:the\s+)?)?({'|'.join(sorted(LOCATIONS, key=len, reverse=True))})\b)?"
    )
    tokens = list(re.finditer(expression, words))
    count = sum(NUMBER.get(t[1], int(t[1]) if t[1] and t[1].isdigit() else 1) for t in tokens)
    require(1 <= count <= 6, "prompt", "Name up to six subjects: sphere, cube, cone, lamp, vase, pine, house or figure.")
    default = {1: [(0.50, 0.54)], 2: [(0.33, 0.58), (0.67, 0.58)],
               3: [(0.24, 0.61), (0.50, 0.48), (0.76, 0.62)]}
    defaults = default.get(count, [(0.24 + i % 3 * 0.26, 0.34 + i // 3 * 0.34) for i in range(count)])
    subjects = []
    for token in tokens:
        n = NUMBER.get(token[1], int(token[1]) if token[1] and token[1].isdigit() else 1)
        for index in range(n):
            x, y = defaults[len(subjects)]
            if token[3]:
                x, y = float(token[3]), float(token[4])
            elif token[5]:
                x, y = LOCATIONS[token[5]]
            if token[3] or token[5]:
                x += (index - (n - 1) / 2) * 0.13
            kind = ALIASES.get(token[2], token[2])
            size = {"lamp": 0.37, "house": 0.29, "pine": 0.28, "figure": 0.27}.get(kind, 0.23)
            subjects.append(Subject(kind, round(x, 6), round(y, 6), size * (0.76 if count > 3 else 1)))
    shadow = re.search(r"\bshadows?\s+(?:(?:to|toward|cast|from|the)\s+)*(" +
                       "|".join(sorted(SHADOWS, key=len, reverse=True)) + r")\b", words)
    defaults = dict(
        paper=next((paper for paper in PAPERS if re.search(rf"\b{paper}\b", words)), "vellum"),
        view=next((view for view in VIEWS if re.search(rf"\b{view}\b", words)), "three-quarter"),
        softness=0.88 if "soft" in words or "6b" in words else 0.32 if "hard" in words or "2h" in words else 0.68,
        shadow=SHADOWS[shadow[1]] if shadow else 35,
        density=0.92 if "deep" in words else 0.38 if "light hatching" in words else 0.74,
        atmosphere="moon" if re.search(r"\b(moonlit|moonlight|night)\b", words) else "day",
    )
    return Scene(prompt, tuple(subjects), **(defaults | controls)).validate()


@dataclass(frozen=True)
class Stroke:
    id: str
    layer: str
    subject: int
    points: tuple[tuple[float, float], ...]
    pressure: float
    tilt: float
    width: float
    frame: int

    def validate(self, subjects: int):
        require(isinstance(self.id, str) and re.fullmatch(r"[a-zA-Z0-9._-]{1,96}", self.id)
                and self.layer in LAYERS and type(self.subject) is int
                and -1 <= self.subject < subjects, "stroke", "Invalid stroke identity or layer.")
        require(1 <= len(self.points) <= 128 and all(len(p) == 2 and all(finite(v) for v in p) for p in self.points),
                "bounds", "Stroke points must be normalized canvas coordinates.")
        require(finite(self.pressure) and finite(self.tilt, -1, 1) and finite(self.width, .0002, .08)
                and type(self.frame) is int and 0 <= self.frame <= 100_000,
                "mark", "Invalid pressure, tilt, width or frame.")
        return self


@dataclass(frozen=True)
class Patch:
    region: Box
    protect: tuple[Box, ...]
    strokes: tuple[Stroke, ...]
    shadow: int
    detail: float

    def validate(self, count):
        self.region.validate()
        require(len(self.protect) <= 12 and len(self.strokes) <= 3000, "patch", "Patch exceeds the limit.")
        for box in self.protect:
            box.validate()
        require(type(self.shadow) is int and 0 <= self.shadow < 360 and finite(self.detail),
                "patch", "Invalid patch shadow or detail.")
        validate_strokes(self.strokes, count)
        return self


def validate_strokes(strokes, count):
    require(len(strokes) <= 6000, "limit", "Too many strokes.")
    ids = set()
    last = (-1, -1)
    for stroke in strokes:
        stroke.validate(count)
        key = (LAYERS.index(stroke.layer), stroke.frame)
        require(key >= last and stroke.id not in ids, "stroke_order", "Duplicate stroke ID or invalid layer order.")
        ids.add(stroke.id)
        last = key


@dataclass(frozen=True)
class Drawing:
    scene: Scene
    strokes: tuple[Stroke, ...]
    patches: tuple[Patch, ...] = ()
    version: int = VERSION
    engine: str = "reference"

    def validate(self):
        require(type(self.version) is int and self.version == VERSION, "version", "Unsupported drawing version.")
        require(isinstance(self.engine, str) and (self.engine == "reference" or
                re.fullmatch(r"learned:[a-f0-9]{64}", self.engine)), "engine", "Invalid drawing engine.")
        count = len(self.scene.validate().subjects)
        require(len(self.patches) <= 24, "limit", "A drawing supports at most 24 patches.")
        validate_strokes(self.strokes, count)
        for patch in self.patches:
            patch.validate(count)
        return self

    def to_dict(self):
        return asdict(self)

    def encode(self):
        return canonical(self.to_dict())

    @property
    def identity(self):
        return digest(self.encode())

    @classmethod
    def decode(cls, data):
        def stroke(row):
            return Stroke(**(row | {"points": tuple(tuple(p) for p in row["points"])}))

        try:
            scene = data["scene"]
            parsed = Scene(**(scene | {"subjects": tuple(Subject(**s) for s in scene["subjects"])}))
            patches = tuple(Patch(
                **(p | {"region": Box(**p["region"]), "protect": tuple(Box(**b) for b in p["protect"]),
                        "strokes": tuple(stroke(s) for s in p["strokes"])})) for p in data["patches"])
            return cls(**(data | {"scene": parsed, "strokes": tuple(stroke(s) for s in data["strokes"]),
                                  "patches": patches})).validate()
        except (AttributeError, KeyError, TypeError, RecursionError) as exc:
            raise FieldError("drawing", "Malformed drawing data.") from exc


def change_stroke(drawing, mark_id, pressure=None, delete=False):
    require(any(s.id == mark_id for s in drawing.strokes), "stroke_id", "Stroke ID does not exist.")
    linked = {s.id for patch in drawing.patches for s in patch.strokes}
    require(mark_id not in linked, "patch_stroke", "Undo the patch before editing a stroke used by it.")
    strokes = tuple(replace(s, pressure=pressure) if s.id == mark_id else s
                    for s in drawing.strokes if not (delete and s.id == mark_id))
    return replace(drawing, strokes=strokes).validate()
