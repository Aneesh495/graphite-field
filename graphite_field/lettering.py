"""Original single-line lettering emitted as ordinary editable pencil strokes."""
from .core import Stroke, sign_request

# Each pair locates a pen vertex on a four-by-six grid. Pen lifts separate subpaths.
GLYPHS = {
    "A": "05 20 45|14 34", "B": "05 00 30 41 42 32 02|32 43 44 35 05",
    "C": "41 30 10 01 04 15 35 44", "D": "05 00 20 41 44 25 05",
    "E": "40 00 05 45|02 32", "F": "40 00 05|02 32",
    "G": "41 30 10 01 04 15 35 44 43 23", "H": "00 05|40 45|02 42",
    "I": "10 30|20 25|15 35", "J": "10 40 44 35 15 04",
    "K": "00 05|40 02 45", "L": "00 05 45", "M": "05 00 22 40 45",
    "N": "05 00 45 40", "O": "10 30 41 44 35 15 04 01 10",
    "P": "05 00 30 41 42 33 03", "Q": "10 30 41 44 35 15 04 01 10|33 46",
    "R": "05 00 30 41 42 33 03|23 45", "S": "41 30 10 01 02 13 33 44 35 15 04",
    "T": "00 40|20 25", "U": "00 04 15 35 44 40", "V": "00 25 40",
    "W": "00 15 23 35 40", "X": "00 45|40 05", "Y": "00 22 40|22 25", "Z": "00 40 05 45",
    "0": "10 30 41 44 35 15 04 01 10|04 41", "1": "11 20 25|15 35",
    "2": "01 10 30 41 42 04 05 45", "3": "01 10 30 41 32 22|32 43 44 35 15 04",
    "4": "30 03 43|30 35", "5": "40 00 02 32 43 44 35 15 04",
    "6": "41 30 10 01 04 15 35 44 43 32 12 03", "7": "00 40 15",
    "8": "10 30 41 32 12 01 10|12 03 04 15 35 44 43 32",
    "9": "42 32 12 01 10 30 41 44 35 15 04",
    "&": "45 04 02 30 40 41 02 04 15 25 43", "'": "20 21",
    "!": "20 23|25", "?": "01 10 30 41 42 23|25", ".": "25",
    "+": "21 24|02 42", "-": "13 33",
}


def lettering(scene):
    _, caption = sign_request(scene.prompt)
    if caption is None:
        return ()
    spacing = min(.045, .76 / len(caption))
    height = min(.048, spacing * 1.35)
    origin = .5 - spacing * (len(caption) - 1) / 2 - spacing / 3
    marks = []
    for index, char in enumerate(caption):
        if char == " ":
            continue
        for part, path in enumerate(GLYPHS[char].split("|")):
            points = tuple((round(origin + spacing * (index + int(x) / 6), 7),
                            round(.906 + height * int(y) / 6, 7)) for x, y in path.split())
            marks.append(Stroke(f"sign-{index}-{ord(char)}-{part}", "contour", -1, points,
                                .73, .18, .0019, 4850 + index * 4 + part))
    return tuple(marks)
