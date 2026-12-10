"""Bounded, local Paddle OCR preprocessing presets for an offline sweep."""
from functools import lru_cache
from math import atan, degrees
from pathlib import Path

import cv2
import numpy as np

from .handwriting_candidate_paddle import _crop, _rotate
from .handwriting_spelling import correct_text
from .paddle_ocr import PaddleOCR

PRESETS = ('fast', 'margin', 'deskew', 'thin', 'thick', 'stroke', 'rotate', 'consensus')


@lru_cache(maxsize=2)
def _engines(models):
    root = Path(models)
    # The sweep is offline: do not invoke PaddleOCR's downloader for missing files.
    for folder in ('paddle-latin', 'metrika-cyrillic'):
        for name in ('inference.yml', 'inference.onnx'):
            if not (root / folder / name).is_file():
                raise FileNotFoundError(root / folder / name)
    return tuple(PaddleOCR(root, lang) for lang in ('en', 'ru'))


def _deskew_angle(ink):
    points = cv2.findNonZero((ink < 210).astype(np.uint8))
    if points is None:
        return 0.0
    _, (width, height), angle = cv2.minAreaRect(points)
    if height > width:
        angle += 90
    angle = (angle + 90) % 180 - 90
    if max(width, height) < 2 * max(1, min(width, height)) or abs(angle) < 5:
        return 0.0
    return angle


def _stroke_angle(strokes):
    # The centres of separate pen strokes estimate a line's baseline without
    # assuming the target orientation or using labels.
    centers = []
    for stroke in strokes:
        points = stroke.get('points', ())
        if points:
            centers.append((sum(p['x'] for p in points) / len(points),
                            sum(p['y'] for p in points) / len(points)))
    if len(centers) < 3:
        return 0.0
    points = np.asarray(centers, dtype=float)
    x, y = points[:, 0], points[:, 1]
    if np.ptp(x) < 2 * max(1, np.ptp(y)):
        return 0.0
    denominator = np.sum((x - x.mean()) ** 2)
    if denominator <= 0:
        return 0.0
    angle = degrees(atan(float(np.sum((x - x.mean()) * (y - y.mean())) / denominator)))
    return angle if 5 <= abs(angle) <= 35 else 0.0


def _pad(ink, margin):
    size = max(3, round(ink.shape[0] * margin))
    return cv2.copyMakeBorder(ink, size, size, size, size, cv2.BORDER_CONSTANT, value=255)


def create(models: Path, preset: str):
    if preset not in PRESETS:
        raise ValueError(f'Unknown Paddle sweep preset: {preset}')
    engines = _engines(str(Path(models).expanduser().resolve()))

    def recognize(png, strokes):
        image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        ink = _crop(image) if image is not None else None
        if ink is None:
            return '', ''
        if preset in ('deskew', 'rotate', 'consensus'):
            angle = _deskew_angle(ink)
        elif preset == 'stroke':
            angle = _stroke_angle(strokes)
        else:
            angle = 0
        line = _crop(_rotate(ink, angle)) if angle else ink
        if preset == 'thin':
            line = cv2.dilate(line, np.ones((3, 3), np.uint8))
        elif preset == 'thick':
            line = cv2.erode(line, np.ones((3, 3), np.uint8))
        margins = (0.08, 0.20) if preset in ('margin', 'consensus') else (0.10,)
        images = [_pad(line, margin) for margin in margins]
        if preset == 'rotate':
            images.append(_pad(_rotate(line, 180), 0.10))
        groups = {}
        for engine in engines:
            for text, confidence in engine.predict(images):
                text = ' '.join(text.split())
                if text:
                    groups.setdefault(text, []).append(confidence)
        if not groups:
            return '', ''
        if preset == 'consensus':
            raw = max(groups, key=lambda text: max(groups[text]) + 0.035 * min(3, len(groups[text]) - 1))
        else:
            raw = max(groups, key=lambda text: max(groups[text]))
        return raw, correct_text(raw)

    return recognize
