import json
from functools import lru_cache
from pathlib import Path
from unicodedata import normalize
from uuid import uuid4

from ..canvas.items import Stroke
from ..canvas.qt import QPointF, QTransform


@lru_cache(maxsize=1)
def _glyphs():
    source = Path(__file__).parents[1] / "assets" / "fonts" / "brush-hershey.json"
    glyphs = {}
    offset = ord("R")
    for char, glyph in json.loads(source.read_text(encoding="utf-8")).items():
        left, right = (ord(value) - offset for value in glyph[:2])
        paths = []
        for data in glyph[2:].split():
            path = iter(data)
            paths.append([(ord(x) - offset - left, ord(y) - offset) for x, y in zip(path, path)])
        glyphs[char] = (right - left, paths)
    for char, base in (("Ё", "Е"), ("ё", "е")):
        width, paths = glyphs[base]
        top = min(y for path in paths for _, y in path)
        glyphs[char] = width, [*paths, [(width / 2 - 3, top - 4)], [(width / 2 + 3, top - 4)]]
    return glyphs


def _lettering_text(text):
    return normalize("NFC", text).translate(str.maketrans({
        "«": '"', "»": '"', "“": '"', "”": '"',
        "‘": "'", "’": "'", "—": "-", "–": "-", "−": "-",
        "…": "...", "\u00a0": " ",
    }))


def supports_lettering(text):
    return bool(text.strip()) and all(char in _glyphs() for char in _lettering_text(text))


def brush_lettering(text, center, angle, width, height, style_from):
    glyphs = _glyphs()
    text = _lettering_text(text)
    paths = []
    advance = 0
    for char in text:
        if char not in glyphs:
            return []
        char_width, char_paths = glyphs[char]
        paths.extend([[(x + advance, y) for x, y in path] for path in char_paths])
        advance += char_width
    if not paths:
        return []

    left = min(x for path in paths for x, _ in path)
    right = max(x for path in paths for x, _ in path)
    top = min(y for path in paths for _, y in path)
    bottom = max(y for path in paths for _, y in path)
    spans = [(size, span) for size, span in ((width, right - left), (height, bottom - top)) if span > 0]
    if not spans:
        return []
    width_limit = max(width * 0.06, min(width * 0.5, height * 0.055))
    pen_width = min(style_from.width, height * 0.095, width_limit)
    scale = min((size - pen_width) / span for size, span in spans)
    transform = QTransform().translate(center.x(), center.y()).rotate(angle).scale(scale, scale)
    transform.translate(-(left + right) / 2, -(top + bottom) / 2)
    group = style_from.group or uuid4().hex[:8]
    strokes = []
    for path in paths:
        points = [transform.map(QPointF(x, y)) for x, y in path]
        strokes.append(Stroke(
            points=[(point.x(), point.y()) for point in points],
            width=pen_width, color=style_from.color, opacity=style_from.opacity,
            layer=style_from.layer, group=group, smoothing=0,
        ))
    return strokes
