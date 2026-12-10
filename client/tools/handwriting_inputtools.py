"""Онлайн-распознавание почерка по последовательности штрихов (аналогично inkcode)."""

from __future__ import annotations

import json
import math
import re
import urllib.request
from functools import lru_cache
from time import monotonic

import numpy as np

from .handwriting_notation import looks_formula
from .handwriting_rotation import estimate_rotation

_URL = "https://inputtools.google.com/request?ime=handwriting&app=mobilesearch&cs=1&oe=UTF-8"
_ALLOWED_CHAR = re.compile(
    r"""[0-9A-Za-zА-Яа-яЁё\s.,!?;:'"«»“”‘’()\[\]{}—–−\-_/\\+=*<>^%$#@&|~`√π≤≥≠±∑∫°]+"""
)
_CYRILLIC = re.compile(r"[А-Яа-яЁё]")
_LATIN = re.compile(r"[A-Za-z]")


class InputToolsUnavailable(RuntimeError):
    pass


def _boxes(strokes):
    return np.array([[s[:, 0].min(), s[:, 0].max(), s[:, 1].min(), s[:, 1].max()] for s in strokes])


def _gbox(boxes, group):
    b = boxes[group]
    return np.array([b[:, 0].min(), b[:, 1].max(), b[:, 2].min(), b[:, 3].max()])


def segment(strokes):
    n = len(strokes)
    if not n:
        return []
    boxes = _boxes(strokes)
    h = float(np.median(np.maximum(boxes[:, 3] - boxes[:, 2], boxes[:, 1] - boxes[:, 0])))
    h = max(h, 1.0)
    pad = 0.12 * h
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        for j in range(i + 1, n):
            a, b = boxes[i], boxes[j]
            wa, wb = a[1] - a[0] + 2 * pad, b[1] - b[0] + 2 * pad
            overlap = min(a[1], b[1]) - max(a[0], b[0]) + 2 * pad
            if overlap >= 0.45 * min(wa, wb):
                parent[find(i)] = find(j)
    for i in range(n - 1):
        a, b = strokes[i], strokes[i + 1]
        d = np.sqrt(((a[::max(1, len(a) // 30), None, :] - b[None, ::max(1, len(b) // 30), :]) ** 2).sum(-1)).min()
        if d < 0.1 * h:
            parent[find(i)] = find(i + 1)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a, b = boxes[i], boxes[j]
            sb = max(b[1] - b[0], b[3] - b[2])
            if sb > 0.45 * h and abs(i - j) != 1:
                continue
            cx = (b[0] + b[1]) / 2
            vgap = max(a[2] - b[3], b[2] - a[3])
            xgap = max(a[0] - b[1], b[0] - a[1])
            if a[0] - 0.25 * h <= cx <= a[1] + 0.25 * h and xgap <= 0.15 * h and -0.05 * h <= vgap <= 0.8 * h:
                parent[find(i)] = find(j)
    for i in range(n - 1):
        a, b = boxes[i], boxes[i + 1]
        ha, hb = a[3] - a[2], b[3] - b[2]
        if (
            max(ha, hb) < 0.6 * h
            and max(a[1] - a[0], b[1] - b[0]) < 0.3 * h
            and 0.5 <= ha / max(hb, 1e-6) <= 2
            and abs((a[2] + a[3]) / 2 - (b[2] + b[3]) / 2) < 0.3 * max(ha, hb)
            and max(a[0] - b[1], b[0] - a[1]) < 1.0 * max(ha, hb)
        ):
            parent[find(i)] = find(i + 1)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    gs = list(groups.values())
    changed = True
    while changed:
        changed = False
        for i in range(len(gs)):
            for j in range(i + 1, len(gs)):
                a = _gbox(boxes, gs[i])
                b = _gbox(boxes, gs[j])
                wa, wb = a[1] - a[0] + 2 * pad, b[1] - b[0] + 2 * pad
                if min(a[1], b[1]) - max(a[0], b[0]) + 2 * pad >= 0.45 * min(wa, wb):
                    gs[i] = gs[i] + gs.pop(j)
                    changed = True
                    break
            if changed:
                break
    return sorted(gs, key=lambda g: (_gbox(boxes, g)[0] + _gbox(boxes, g)[1]) / 2)


class Gaps:
    def __init__(self):
        self.inner = None

    def threshold(self, gaps):
        valid = [x for x in gaps if x > -0.5]
        if not valid:
            return 0.75
        g = np.log(np.clip(valid, 0.03, None))
        thr = None
        if len(g) >= 3:
            v = np.sort(g)
            best = None
            for k in range(1, len(v)):
                lo, hi = v[:k], v[k:]
                score = len(lo) * len(hi) * (hi.mean() - lo.mean()) ** 2
                if best is None or score > best[0]:
                    best = (score, lo, hi, (v[k - 1] + v[k]) / 2)
            _, lo, hi, mid = best
            if hi.mean() - lo.mean() >= math.log(2.2) and math.exp(hi.min()) > 0.35:
                thr = math.exp(mid)
                inner = math.exp(lo.mean())
                self.inner = inner if self.inner is None else 0.7 * self.inner + 0.3 * inner
            elif len(g) >= 4 and math.exp(v.max()) < 0.9:
                mean_g = math.exp(g.mean())
                self.inner = mean_g if self.inner is None else 0.7 * self.inner + 0.3 * mean_g
        if thr is None:
            thr = max(2.6 * self.inner, 0.6) if self.inner else 0.75
        return float(np.clip(thr, 0.45, 1.8))

    @staticmethod
    def is_space(gap, thr, google_says):
        z = math.log(max(gap, 0.03) / thr)
        return google_says if abs(z) < 0.22 else z > 0


def _google_spaces(text):
    out, sp = [], False
    for ch in text:
        if ch == " ":
            sp = True
        else:
            out.append(sp)
            sp = False
    return out


def _extract_strokes(strokes):
    extracted = []
    t_offset = 0
    for stroke in strokes or ():
        if hasattr(stroke, "points"):
            pts = stroke.points
            raw_times = getattr(stroke, "times", ())
            if pts and raw_times and len(raw_times) == len(pts) and raw_times[-1] > raw_times[0]:
                ts = [round(t_offset + float(t - raw_times[0]) * 1000) for t in raw_times]
            else:
                ts = [t_offset + 12 * k for k in range(len(pts))]
            xy = [(float(x), float(y)) for x, y in pts]
        elif isinstance(stroke, dict):
            pts = stroke.get("points", ())
            if not pts:
                continue
            xy = [(float(p["x"]), float(p["y"])) for p in pts]
            if all("t_ms" in p for p in pts) and pts[-1]["t_ms"] > pts[0]["t_ms"]:
                base = float(pts[0]["t_ms"])
                ts = [round(t_offset + float(p["t_ms"]) - base) for p in pts]
            else:
                ts = [t_offset + 12 * k for k in range(len(pts))]
        else:
            xy = [(float(x), float(y)) for x, y in stroke]
            ts = [t_offset + 12 * k for k in range(len(xy))]
        if not xy:
            continue
        t_offset = ts[-1] + 150
        extracted.append((np.asarray(xy, dtype=float), ts))
    return extracted


def _prepare_ink(extracted, angle):
    all_pts = np.vstack([xy for xy, _ in extracted])
    if abs(angle) >= 4.0:
        center = all_pts.mean(axis=0)
        rad = math.radians(-angle)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        rot = np.array([[cos_a, sin_a], [-sin_a, cos_a]])
        rotated = [((xy - center) @ rot + center, ts) for xy, ts in extracted]
        all_pts = np.vstack([xy for xy, _ in rotated])
    else:
        rotated = extracted

    lo = all_pts.min(axis=0)
    hi = all_pts.max(axis=0)
    span_x = float(hi[0] - lo[0])
    span_y = float(hi[1] - lo[1])
    scale = min(4.0, max(0.25, 100.0 / max(span_y, 24.0)))
    if span_x * scale > 1600.0:
        scale = 1600.0 / max(span_x, 1.0)

    ink = []
    norm_strokes = []
    for xy, ts in rotated:
        norm = (xy - lo) * scale + 20.0
        norm_strokes.append(norm)
        ink.append([
            np.round(norm[:, 0], 1).tolist(),
            np.round(norm[:, 1], 1).tolist(),
            ts,
        ])
    width = max(80.0, span_x * scale + 40.0)
    height = max(80.0, span_y * scale + 40.0)
    return ink, norm_strokes, width, height


@lru_cache(maxsize=2)
def _dictionary(language):
    try:
        from spellchecker import SpellChecker
    except ImportError:
        return {}
    return SpellChecker(language=language).word_frequency.dictionary


@lru_cache(maxsize=1)
def _ru_morph():
    try:
        import pymorphy3
    except ImportError:
        return None
    return pymorphy3.MorphAnalyzer()


def _is_known_word(word, ru_dict, en_dict, morph):
    if _CYRILLIC.search(word) and not _LATIN.search(word):
        if morph is not None:
            return morph.word_is_known(word)
        return ru_dict.get(word, 0) >= 3
    if _LATIN.search(word) and not _CYRILLIC.search(word):
        return en_dict.get(word, 0) >= 3
    return False


def _score_candidate(text, rank, language):
    text = " ".join(text.split())
    if not text or not _ALLOWED_CHAR.fullmatch(text):
        return -1e9
    score = -0.35 * rank
    has_cyr = bool(_CYRILLIC.search(text))
    has_lat = bool(_LATIN.search(text))
    if language == "ru" and has_lat and not has_cyr:
        score -= 2.0
    if language == "en" and has_cyr and not has_lat:
        score -= 2.0

    tokens = re.findall(r"[A-Za-zА-Яа-яЁё]+", text.casefold())
    if tokens:
        ru_dict = _dictionary("ru")
        en_dict = _dictionary("en")
        morph = _ru_morph()
        known = 0
        single_noise = 0
        for token in tokens:
            if len(token) == 1:
                if token in ("а", "и", "в", "к", "о", "с", "у", "я", "a", "i"):
                    known += 1
                elif not looks_formula(text):
                    single_noise += 1
            elif _is_known_word(token, ru_dict, en_dict, morph):
                known += 1
        score += 2.0 * (known / len(tokens)) - 0.35 * single_noise
    if looks_formula(text):
        score += 0.3
    return score


class InputToolsHandwriting:
    def __init__(self):
        self.gaps = Gaps()
        self._cooldown_until = 0.0

    def _query(self, batch):
        if monotonic() < self._cooldown_until:
            raise InputToolsUnavailable("Input Tools temporarily cooled down")
        body = {
            "options": "enable_pre_space",
            "requests": [
                {
                    "writing_guide": {"writing_area_width": float(width), "writing_area_height": float(height)},
                    "pre_context": "",
                    "ink": ink,
                    "language": lang,
                }
                for ink, width, height, lang, _ in batch
            ],
        }
        req = urllib.request.Request(_URL, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=6) as response:
                    res = json.load(response)
                break
            except Exception as error:
                if attempt == 1:
                    self._cooldown_until = monotonic() + 15.0
                    raise InputToolsUnavailable(f"Input Tools request failed: {error}") from error
        if not isinstance(res, list) or res[0] != "SUCCESS" or len(res) < 2:
            raise InputToolsUnavailable(f"Input Tools error: {res}")
        return res[1]

    def _apply_gaps(self, candidate, norm_strokes, segs, gaps, thr):
        cleaned = " ".join(candidate.split())
        if _CYRILLIC.search(cleaned) or " " in cleaned or looks_formula(cleaned):
            return cleaned
        bare = cleaned.replace(" ", "")
        if len(segs) >= 2 and len(bare) == len(segs):
            gsp = _google_spaces(cleaned)
            if len(gsp) == len(segs):
                parts = [bare[0]]
                for i in range(1, len(segs)):
                    space = " " if self.gaps.is_space(gaps[i - 1], thr, gsp[i]) else ""
                    parts.append(space + bare[i])
                return "".join(parts)
        return cleaned

    def read(self, png: bytes, strokes, language: str):
        extracted = _extract_strokes(strokes)
        if not extracted:
            return (), 0.0
        coarse = estimate_rotation(png, strokes)
        orientations = (coarse, 0.0) if abs(coarse) >= 18.0 else (0.0,)
        languages = ("ru", "en") if language == "auto" else (language,)

        batch = []
        prepared = {}
        for orient in orientations:
            ink, norm_strokes, width, height = _prepare_ink(extracted, orient)
            segs = segment(norm_strokes)
            if len(segs) >= 2:
                boxes = _boxes(norm_strokes)
                gb = [_gbox(boxes, g) for g in segs]
                hs = sorted(b[3] - b[2] for b in gb)
                h = max(hs[len(hs) // 2], 1e-3)
                gaps = [(gb[i][0] - gb[i - 1][1]) / h for i in range(1, len(segs))]
                thr = self.gaps.threshold(gaps)
            else:
                gaps, thr = [], 0.75
            prepared[orient] = (norm_strokes, segs, gaps, thr)
            for lang in languages:
                batch.append((ink, width, height, lang, orient))

        results = self._query(batch)

        scored = {}
        best_orient = {}
        lang_tops = {}
        for (_, _, _, req_lang, orient), entry in zip(batch, results):
            norm_strokes, segs, gaps, thr = prepared[orient]
            cands = entry[1] if len(entry) > 1 and isinstance(entry[1], list) else []
            for rank, raw in enumerate(cands):
                txt = self._apply_gaps(raw, norm_strokes, segs, gaps, thr)
                if not txt or not _ALLOWED_CHAR.fullmatch(txt):
                    continue
                if (orient, req_lang) not in lang_tops:
                    lang_tops[(orient, req_lang)] = txt
                s = _score_candidate(txt, rank, language)
                if txt not in scored or s > scored[txt]:
                    scored[txt] = s
                    best_orient[txt] = orient

        if language == "auto":
            for orient in orientations:
                ru_top = lang_tops.get((orient, "ru"))
                en_top = lang_tops.get((orient, "en"))
                if ru_top and en_top and ru_top.casefold() == en_top.casefold():
                    scored[ru_top] = scored.get(ru_top, 0.0) + 0.5

        ordered = tuple(sorted(scored, key=lambda key: -scored[key]))
        best_text = ordered[0] if ordered else ""
        used_angle = best_orient.get(best_text) if best_text else None
        angle = estimate_rotation(png, strokes, text=best_text, used_angle=used_angle)
        return ordered, angle
