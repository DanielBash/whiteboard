"""Оценка и коррекция угла поворота рукописного текста."""

from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

from .brush_lettering import _glyphs, _lettering_text, supports_lettering


def normalize_angle(angle: float) -> float:
    value = (float(angle) + 180.0) % 360.0 - 180.0
    return 180.0 if value == -180.0 else value


def _axis_diff(a: float, b: float) -> float:
    return abs((a - b + 90.0) % 180.0 - 90.0)


def _orient_axis(axis: float, reference: float) -> float:
    return normalize_angle(reference + ((axis - reference + 90.0) % 180.0 - 90.0))


def _extract_strokes(strokes) -> list[np.ndarray]:
    extracted = []
    for stroke in strokes or ():
        raw = stroke.points if hasattr(stroke, "points") else stroke.get("points", ()) if isinstance(stroke, dict) else stroke
        if len(raw) == 0:
            continue
        if isinstance(raw[0], dict):
            arr = np.asarray([(float(p["x"]), float(p["y"])) for p in raw], dtype=float)
        else:
            arr = np.asarray([(float(x), float(y)) for x, y in raw], dtype=float)
        if len(arr):
            extracted.append(arr)
    return extracted


def _resample_stroke(points: np.ndarray, step: float = 4.0) -> np.ndarray:
    if len(points) <= 1:
        return points
    deltas = np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))
    total = float(deltas.sum())
    if total < 1e-6:
        return points[:1]
    count = max(2, min(48, round(total / step) + 1))
    cum = np.concatenate(([0.0], np.cumsum(deltas)))
    targets = np.linspace(0.0, total, count)
    return np.column_stack((np.interp(targets, cum, points[:, 0]), np.interp(targets, cum, points[:, 1])))


def ink_pca(png: bytes):
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    ys, xs = np.nonzero(image < 190)
    if len(xs) < 10:
        return None
    pts = np.column_stack((xs.astype(float), ys.astype(float)))
    centered = pts - pts.mean(axis=0)
    cov = (centered.T @ centered) / len(pts)
    vals, vecs = np.linalg.eigh(cov)
    vx, vy = float(vecs[0, 1]), float(vecs[1, 1])
    if vx < 0 or (abs(vx) < 1e-9 and vy < 0):
        vx, vy = -vx, -vy
    angle = math.degrees(math.atan2(vy, vx))
    ratio = math.sqrt(max(float(vals[1]), 1e-9) / max(float(vals[0]), 1e-9))
    return angle, ratio, image


def _stroke_dir_arrays(arrays):
    if not arrays:
        return None
    seq = np.vstack([_resample_stroke(arr) for arr in arrays])
    if len(seq) < 2:
        return None
    buckets = np.array_split(seq, min(12, len(seq)))
    centers = np.asarray([bucket.mean(axis=0) for bucket in buckets], dtype=float)
    weights = np.arange(len(centers), dtype=float) - (len(centers) - 1) / 2.0
    direction = (weights[:, None] * centers).sum(axis=0)
    norm = float(np.hypot(direction[0], direction[1]))
    span = float(np.hypot(*(seq.max(axis=0) - seq.min(axis=0))))
    if norm < 1e-6 or span < 1e-6:
        return None
    net = float(np.hypot(*(centers[-1] - centers[0])))
    return normalize_angle(math.degrees(math.atan2(direction[1], direction[0]))), net / span, seq


def stroke_direction(strokes):
    return _stroke_dir_arrays(_extract_strokes(strokes))


@lru_cache(maxsize=256)
def _ref_pca_bias(text: str) -> float:
    clean = " ".join(text.split())
    if not clean or len(clean.replace(" ", "")) < 2 or not supports_lettering(clean):
        return 0.0
    glyphs = _glyphs()
    mapped = _lettering_text(clean)
    paths, advance = [], 0.0
    for ch in mapped:
        if ch not in glyphs:
            return 0.0
        cw, char_paths = glyphs[ch]
        for path in char_paths:
            paths.append([(x + advance, y) for x, y in path])
        advance += cw
    if not paths:
        return 0.0
    xs = [x for p in paths for x, _ in p]
    ys = [y for p in paths for _, y in p]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    scale = 48.0 / max(y1 - y0, 1.0)
    if (x1 - x0) * scale > 480.0:
        scale = 480.0 / max(x1 - x0, 1.0)
    w = max(8, math.ceil((x1 - x0) * scale) + 16)
    h = max(8, math.ceil((y1 - y0) * scale) + 16)
    canvas = np.full((h, w), 255, dtype=np.uint8)
    thick = max(2, round(scale * 1.5))
    for path in paths:
        pts = np.asarray([(round((x - x0) * scale + 8), round((y - y0) * scale + 8)) for x, y in path], dtype=np.int32)
        if len(pts) == 1:
            cv2.circle(canvas, tuple(pts[0]), max(1, thick // 2), 0, -1)
        else:
            cv2.polylines(canvas, [pts], False, 0, thick)
    iy, ix = np.nonzero(canvas < 190)
    if len(ix) < 10:
        return 0.0
    pts = np.column_stack((ix.astype(float), iy.astype(float)))
    centered = pts - pts.mean(axis=0)
    _, vecs = np.linalg.eigh((centered.T @ centered) / len(pts))
    vx, vy = float(vecs[0, 1]), float(vecs[1, 1])
    if vx < 0 or (abs(vx) < 1e-9 and vy < 0):
        vx, vy = -vx, -vy
    return math.degrees(math.atan2(vy, vx))


def _bottom_flat_at_zero(arrays: list[np.ndarray]) -> bool:
    if len(arrays) < 3:
        return False
    pts = np.vstack(arrays)
    span_x = float(pts[:, 0].max() - pts[:, 0].min())
    span_y = float(pts[:, 1].max() - pts[:, 1].min())
    if span_x < 1.3 * max(span_y, 1.0):
        return False
    items = []
    for arr in arrays:
        h = float(arr[:, 1].max() - arr[:, 1].min())
        w = float(arr[:, 0].max() - arr[:, 0].min())
        if max(w, h) >= 0.15 * span_y:
            items.append((float(arr[:, 0].mean()), float(arr[:, 1].max())))
    if len(items) < 3:
        return False
    items.sort()
    xs = np.array([p[0] for p in items])
    ys = np.array([p[1] for p in items])
    slopes = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            dx = xs[j] - xs[i]
            if dx >= 0.2 * span_x:
                slopes.append((ys[j] - ys[i]) / dx)
    if not slopes:
        return False
    slope_deg = abs(math.degrees(math.atan(float(np.median(slopes)))))
    med_y = float(np.median(ys))
    flat_inliers = np.abs(ys - med_y) <= max(3.0, 0.14 * span_y)
    return slope_deg < 6.0 and float(flat_inliers.mean()) >= 0.65


def estimate_rotation(
    png: bytes,
    strokes=(),
    model_angle: float | None = None,
    *,
    text: str = "",
    used_angle: float | None = None,
) -> float:
    if text and len("".join(text.split())) <= 1:
        return 0.0
    arrays = _extract_strokes(strokes)
    pca = ink_pca(png)
    sdir = _stroke_dir_arrays(arrays)
    if model_angle is not None:
        m = normalize_angle(model_angle)
        if pca is not None:
            pca_angle, ratio, _ = pca
            if ratio >= 1.6 and _axis_diff(pca_angle, m) <= 22.0:
                ref = m
                if sdir is not None and sdir[1] >= 0.35 and abs((sdir[0] - m + 180.0) % 360.0 - 180.0) <= 45.0:
                    ref = sdir[0]
                angle = _orient_axis(pca_angle, ref)
            elif abs(m) <= 5.0 and ratio >= 2.5 and sdir is not None and sdir[1] >= 0.45:
                stroke_angle, _, _ = sdir
                if _axis_diff(pca_angle, stroke_angle) <= 15.0 and abs(stroke_angle) <= 35.0:
                    angle = _orient_axis(pca_angle, stroke_angle)
                else:
                    angle = m
            else:
                angle = m
        else:
            angle = m
    elif pca is not None and sdir is not None:
        pca_angle, ratio, _ = pca
        stroke_angle, strength, _ = sdir
        if ratio >= 1.5 and _axis_diff(pca_angle, stroke_angle) <= 30.0:
            angle = _orient_axis(pca_angle, stroke_angle)
        elif strength >= 0.45:
            angle = stroke_angle
        elif ratio >= 2.2:
            angle = pca_angle
        else:
            angle = 0.0
    elif sdir is not None:
        angle = sdir[0] if sdir[1] >= 0.45 else 0.0
    elif pca is not None:
        pca_angle, ratio, _ = pca
        angle = pca_angle if ratio >= 2.2 else 0.0
    else:
        angle = 0.0

    if model_angle is None:
        if used_angle == 0.0 and abs(angle) >= 55.0:
            return 0.0
        bias = _ref_pca_bias(text)
        if abs(bias) >= 4.0 and abs(angle) >= 4.0:
            angle = normalize_angle(angle - bias)
        if abs(angle) < 25.0 and _bottom_flat_at_zero(arrays):
            return 0.0

    deadzone = 4.0 if model_angle is not None else 8.5
    if abs(angle) < deadzone:
        return 0.0
    return round(float(normalize_angle(angle)), 2)


def pad_png(png: bytes, padding: int = 16) -> bytes:
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or not image.size:
        return png
    padded = cv2.copyMakeBorder(image, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=255)
    ok, encoded = cv2.imencode(".png", padded)
    return encoded.tobytes() if ok else png


def rotate_png(png: bytes, angle: float, *, margin_ratio: float = 0.14) -> bytes:
    if abs(angle) < 1e-3:
        return png
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or not image.size:
        return png
    height, width = image.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width = math.ceil(height * sin + width * cos)
    new_height = math.ceil(height * cos + width * sin)
    matrix[0, 2] += (new_width - width) / 2
    matrix[1, 2] += (new_height - height) / 2
    rotated = cv2.warpAffine(image, matrix, (new_width, new_height), borderValue=255)
    points = cv2.findNonZero(cv2.inRange(rotated, 0, 200))
    if points is None:
        return png
    x, y, w, h = cv2.boundingRect(points)
    ink = rotated[y:y + h, x:x + w]
    margin = max(4, round(ink.shape[0] * margin_ratio))
    padded = cv2.copyMakeBorder(ink, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255)
    ok, encoded = cv2.imencode(".png", padded)
    return encoded.tobytes() if ok else png
