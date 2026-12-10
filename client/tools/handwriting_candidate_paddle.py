"""Experimental, local-only Paddle recognizer with geometric normalization.

Transcription uses model confidence and agreement between image transforms.
Dictionary correction follows transcription, and neither stage sees sample labels.
"""
from pathlib import Path

import cv2
import numpy as np

from .handwriting_spelling import correct_text
from .paddle_ocr import PaddleOCR


def _crop(image):
    mask = image < 210
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return image[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _rotate(image, angle):
    h, w = image.shape
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    c, s = abs(matrix[0, 0]), abs(matrix[0, 1])
    nw, nh = int(np.ceil(h * s + w * c)), int(np.ceil(h * c + w * s))
    matrix[0, 2] += (nw - w) / 2
    matrix[1, 2] += (nh - h) / 2
    return cv2.warpAffine(image, matrix, (nw, nh), borderValue=255)


def _variants(image):
    ink = _crop(image)
    if ink is None:
        return []
    coords = cv2.findNonZero((ink < 210).astype(np.uint8))
    (_, _), (w, h), angle = cv2.minAreaRect(coords)
    if h > w:
        angle += 90
    angle = (angle + 90) % 180 - 90
    # A long text line provides an orientation cue; a single glyph does not.
    angles = [0, 180]
    if max(w, h) > 2 * max(1, min(w, h)) and abs(angle) >= 5:
        angles.extend((angle, angle + 180))
    variants = []
    for rotation in angles:
        line = _crop(_rotate(ink, rotation)) if rotation else ink
        for margin in (0.08, 0.18):
            pad = max(3, round(line.shape[0] * margin))
            variants.append(cv2.copyMakeBorder(line, pad, pad, pad, pad,
                                               cv2.BORDER_CONSTANT, value=255))
    return variants


def create(models: Path):
    # Fail locally rather than triggering the production helper's model download.
    for folder in ('paddle-latin', 'metrika-cyrillic'):
        for name in ('inference.yml', 'inference.onnx'):
            if not (models / folder / name).is_file():
                raise FileNotFoundError(models / folder / name)
    engines = [PaddleOCR(models, lang) for lang in ('en', 'ru')]

    def recognize(png: bytes, strokes: list[dict]):
        image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return '', ''
        variants = _variants(image)
        if not variants:
            return '', ''
        groups = {}
        for engine in engines:
            for text, confidence in engine.predict(variants):
                text = ' '.join(text.split())
                if text:
                    groups.setdefault(text, []).append(confidence)
        if not groups:
            return '', ''
        # Agreement is useful only as modest corroboration: a repeated systematic
        # error must not automatically defeat a much more confident alternative.
        text = max(groups, key=lambda x: max(groups[x]) + 0.025 * min(len(groups[x]) - 1, 3))
        return text, correct_text(text)

    return recognize
