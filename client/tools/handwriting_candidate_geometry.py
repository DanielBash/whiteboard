"""An experimental, geometry-first local handwriting recognizer.

This module is deliberately independent of the interactive handwriting tool.  It
uses only the supplied pixels and pen coordinates, and never needs reference text.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import cv2
import numpy as np

from .paddle_ocr import PaddleOCR


def _ink(image):
    mask = image < 185
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return image[:0, :0]
    return image[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _pad(image):
    if not image.size:
        return np.full((16, 16), 255, np.uint8)
    margin = max(4, round(image.shape[0] * .12))
    return cv2.copyMakeBorder(image, margin, margin, margin, margin,
                              cv2.BORDER_CONSTANT, value=255)


def _orientation(strokes):
    """Estimate the writing baseline from stroke-centre positions.

    Long distances suppress the direction of individual letter strokes.  The
    circular median rejects jumps to another line and occasional outliers.
    """
    centers = []
    for stroke in strokes:
        pts = stroke.get('points', [])
        if not pts:
            continue
        xs = [float(p['x']) for p in pts]
        ys = [float(p['y']) for p in pts]
        centers.append(((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2,
                        max(ys) - min(ys)))
    if len(centers) < 3:
        return 0.0
    centers.sort()
    span = centers[-1][0] - centers[0][0]
    typical = np.median([h for _, _, h in centers if h > 0] or [1])
    if span < 2 * typical:
        return 0.0
    angles = []
    for i, (x, y, _) in enumerate(centers):
        for xx, yy, _ in centers[i + 1:]:
            dx = xx - x
            if dx >= max(span * .3, typical * 1.5):
                angle = math.degrees(math.atan2(yy - y, dx))
                if abs(angle) <= 65:
                    angles.append(angle)
    return float(np.median(angles)) if len(angles) >= 2 else 0.0


def _rotate(image, angle):
    h, w = image.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    nw, nh = math.ceil(w * cos + h * sin), math.ceil(h * cos + w * sin)
    matrix[0, 2] += (nw - w) / 2
    matrix[1, 2] += (nh - h) / 2
    return _ink(cv2.warpAffine(image, matrix, (nw, nh), borderValue=255))


def _fraction(image):
    """Find a free-standing fraction rule with ink on both sides of it."""
    binary = (image < 185).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    h, w = image.shape
    if count < 4 or w < 12 or h < 12:
        return None
    components = stats[1:]
    for x, y, cw, ch, area in sorted(components, key=lambda a: a[2], reverse=True):
        if cw < .35 * w or cw < 5 * max(ch, 1) or ch > .12 * h:
            continue
        above = components[(components[:, 1] + components[:, 3] <= y + 1)]
        below = components[(components[:, 1] >= y + ch - 1)]
        if not len(above) or not len(below):
            continue
        stacked = np.concatenate((above, below))
        left = stacked[:, 0].min()
        right = (stacked[:, 0] + stacked[:, 2]).max()
        if left >= x - .2 * cw and right <= x + 1.2 * cw:
            top, bottom = _ink(image[:y, :]), _ink(image[y + ch:, :])
            if top.size and bottom.size:
                return top, bottom
    return None


class _Recognizer:
    def __init__(self, models: Path):
        # The model helper checks the local cache; no input is sent to a service.
        self.engines = [PaddleOCR(models, lang) for lang in ('en', 'ru')]

    def _read(self, images):
        prepared = [_pad(im) for im in images if im.size]
        if not prepared:
            return '', 0.0
        choices = []
        for engine in self.engines:
            for text, confidence in engine.predict(prepared):
                text = ' '.join(text.split())
                if text:
                    choices.append((confidence, text))
        if not choices:
            return '', 0.0
        score, text = max(choices)
        return text, score

    def __call__(self, png: bytes, strokes: list[dict]):
        image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise ValueError('Invalid handwriting image')
        if image.ndim == 3:
            if image.shape[2] == 4:
                alpha = image[:, :, 3:4].astype(np.float32) / 255
                image = (image[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = _ink(image)
        if not image.size:
            return '', ''
        angle = _orientation(strokes)
        variants = [image]
        if 3 <= abs(angle) <= 65:
            variants.insert(0, _rotate(image, angle))
        raw, _ = self._read(variants)
        # A fraction is reported only when a distinct horizontal rule divides
        # separate components; ordinary hyphens and equals signs remain text.
        for variant in variants:
            parts = _fraction(variant)
            if parts:
                numerator, ns = self._read([parts[0]])
                denominator, ds = self._read([parts[1]])
                if numerator and denominator and min(ns, ds) >= .65:
                    group = lambda value: value if len(value) == 1 or value.isalnum() else f'({value})'
                    fraction = f'{group(numerator)}/{group(denominator)}'
                    return fraction, fraction
        if re.search(r'[0-9=+*/^<>√∑∫]', raw):
            return raw, raw
        from .handwriting_spelling import correct_text
        return raw, correct_text(raw)


def create(models: Path):
    return _Recognizer(Path(models))
