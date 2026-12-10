"""Orientation-searching local handwriting recognizer for evaluation.

Uses the project's two cached PP-OCRv6 recognizers.  Candidate orientation and
language are selected using only recognizer confidence and agreement; input
labels and benchmark examples are never consulted.
"""
from __future__ import annotations

import math
from collections import Counter

import cv2
import numpy as np

from .handwriting_spelling import correct_text
from .paddle_ocr import PaddleOCR


def _rotate(image, angle):
    height, width = image.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width = math.ceil(height * sin + width * cos)
    new_height = math.ceil(height * cos + width * sin)
    matrix[0, 2] += (new_width - width) / 2
    matrix[1, 2] += (new_height - height) / 2
    return cv2.warpAffine(image, matrix, (new_width, new_height), borderValue=255)


def _crop(image):
    points = cv2.findNonZero(cv2.inRange(image, 0, 200))
    if points is None:
        return None
    x, y, w, h = cv2.boundingRect(points)
    return image[y:y+h, x:x+w]


def orient_png(png, *, max_angle=90, margin_ratio=0.12):
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return png
    points = cv2.findNonZero(cv2.inRange(image, 0, 200))
    if points is None:
        return png
    _, (width, height), angle = cv2.minAreaRect(points)
    if height > width:
        angle += 90
    angle = (angle + 90) % 180 - 90
    if max(width, height) < 2 * max(1, min(width, height)) or not 5 <= abs(angle) <= max_angle:
        return png
    ink = _crop(_rotate(image, angle))
    if ink is None:
        return png
    margin = max(4, round(margin_ratio * ink.shape[0]))
    padded = cv2.copyMakeBorder(ink, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255)
    ok, encoded = cv2.imencode(".png", padded)
    return encoded.tobytes() if ok else png


def _prepare(image):
    ink = _crop(image)
    if ink is None:
        return None
    pad = max(3, round(ink.shape[0] * .12))
    return cv2.copyMakeBorder(ink, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)


def _orientations(image):
    points = cv2.findNonZero(cv2.inRange(image, 0, 200))
    if points is None:
        return []
    _, (w, h), angle = cv2.minAreaRect(points)
    if h > w:
        angle += 90
    angle = (angle + 90) % 180 - 90
    # The long axis gives a baseline modulo 180 degrees.  Both directions are
    # tested; original orientation is included for short or irregular ink.
    angles = [0, angle, angle + 180]
    if max(w, h) < 1.7 * max(1, min(w, h)):
        angles += [angle + 90, angle - 90]
    unique = []
    for value in angles:
        if not any(abs((value - old + 180) % 360 - 180) < 3 for old in unique):
            unique.append(value)
    return [_prepare(_rotate(image, value)) for value in unique]


def create(models):
    engines = [PaddleOCR(models, lang) for lang in ('ru', 'en')]

    def recognize(png, strokes):
        del strokes
        image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return '', ''
        variants = _orientations(image)
        if not variants:
            return '', ''
        predictions = []
        for engine in engines:
            for text, confidence in engine.predict(variants):
                text = ' '.join(text.split())
                if text:
                    predictions.append((text, confidence))
        if not predictions:
            return '', ''
        counts = Counter(text.casefold() for text, _ in predictions)
        # A small agreement bonus gives repeated predictions preference while
        # leaving the visual model's confidence as the primary signal.
        text, _ = max(predictions, key=lambda item: item[1] + .025 * min(2, counts[item[0].casefold()] - 1))
        return text, correct_text(text)

    return recognize
