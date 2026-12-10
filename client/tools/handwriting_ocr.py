import re
from difflib import SequenceMatcher
from functools import lru_cache
from string import ascii_letters
from time import monotonic

import cv2
import numpy as np

from .handwriting_rotation import estimate_rotation, rotate_png
from .paddle_ocr import PaddleOCR

_LETTERS = {
    "en": frozenset(ascii_letters),
    "ru": frozenset("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя"),
}
_TEXT = re.compile(r"""[\w\s.,!?;:'"«»“”‘’()—–-]+""")
_WORDS = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")


def _tight_ink(image):
    points = cv2.findNonZero(cv2.inRange(image, 0, 180))
    if points is None:
        return image, None
    x, y, w, h = cv2.boundingRect(points)
    return image[y:y + h, x:x + w], points


def _prepare(ink, margin, rotation=0, shear=0):
    padding = max(3, round(ink.shape[0] * margin))
    padded = cv2.copyMakeBorder(ink, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=255)
    if rotation or shear:
        h, w = padded.shape
        transform = cv2.getRotationMatrix2D((w / 2, h / 2), rotation, 1)
        transform[0, 1] += shear
        transform[0, 2] -= shear * h / 2
        padded = cv2.warpAffine(padded, transform, (w, h), borderValue=255)
    return padded


def _deskew(data, ink, strokes=()):
    angle = estimate_rotation(data, strokes)
    if not angle:
        return ink, 0.0
    rotated_png = rotate_png(data, angle, margin_ratio=0.14)
    rotated = cv2.imdecode(np.frombuffer(rotated_png, np.uint8), cv2.IMREAD_GRAYSCALE)
    if rotated is None:
        return ink, 0.0
    cropped, _ = _tight_ink(rotated)
    return cropped, angle


@lru_cache(maxsize=2)
def _word_counts(language):
    try:
        from spellchecker import SpellChecker
    except ImportError:
        return {}
    return SpellChecker(language=language).word_frequency.dictionary


def _common_words(text, language):
    words = _WORDS.findall(text.casefold())
    counts = _word_counts(language)
    return bool(words) and all(counts.get(word, 0) >= 5 for word in words)


def _pick(predictions, language):
    letters = _LETTERS[language]
    candidates = {}
    for text, score in predictions:
        text = " ".join(text.split())
        alpha = [char for char in text if char.isalpha()]
        if not alpha or any(char not in letters for char in alpha) or not _TEXT.fullmatch(text):
            continue
        if score < 0.65:
            continue
        candidates.setdefault(text.casefold(), []).append((score, text, len(alpha)))

    eligible = []
    for matches in candidates.values():
        score, text, count = max(matches)
        votes = len(matches)
        if count == 1:
            confident = (
                (votes >= 2 and score >= 0.90)
                or (votes >= 3 and score >= 0.80)
                or (votes >= 4 and score >= 0.72)
            )
        else:
            confident = votes >= 2 and score >= 0.77
        if confident:
            eligible.append((votes, score, text))

    if not eligible:
        return None
    eligible.sort(reverse=True)
    votes, score, text = eligible[0]
    if len(eligible) > 1 and not _common_words(text, language):
        for alternative in eligible[1:]:
            support, confidence, wording = alternative
            if (support >= 2 and confidence >= score - 0.06
                    and SequenceMatcher(None, text.casefold(), wording.casefold()).ratio() >= 0.75
                    and _common_words(wording, language)):
                return alternative
    if len(eligible) > 1 and eligible[1][:2] >= (votes, score - 0.06):
        return None
    return votes, score, text


def _preserve_diaeresis(text, ink):
    if text not in ("Е", "е"):
        return text
    _, _, stats, _ = cv2.connectedComponentsWithStats((ink <= 180).astype(np.uint8))
    if len(stats) != 4:
        return text
    first, second, body = sorted(stats[1:], key=lambda part: part[1])
    x, y, width, height, _ = body
    if abs(first[1] - second[1]) > 0.08 * height:
        return text
    if all(
        x <= left and left + w <= x + width and top + h < y and max(w, h) <= 0.22 * height
        for left, top, w, h, _ in (first, second)
    ):
        return "Ё" if text == "Е" else "ё"
    return text


class HandwritingOCR:
    def __init__(self, models):
        self._models = models
        self._engines = {}
        self._unavailable = {}
        self._preferred = "en"

    def _engine(self, language):
        if language in self._engines:
            return self._engines[language]
        unavailable_until, message = self._unavailable.get(language, (0, ""))
        if monotonic() < unavailable_until:
            raise OSError(message)
        try:
            engine = PaddleOCR(self._models, language)
        except (OSError, ValueError) as error:
            self._unavailable[language] = monotonic() + 30, str(error)
            raise
        self._unavailable.pop(language, None)
        self._engines[language] = engine
        return engine

    def read(self, data, language, expanded, *, margins=(0.08, 0.14), strokes=()):
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return "", 0
        ink, points = _tight_ink(image)
        if points is None:
            return "", 0
        line, angle = _deskew(data, ink, strokes)
        primary = [_prepare(line, margin) for margin in margins]
        languages = (self._preferred, "ru" if self._preferred == "en" else "en") if language == "auto" else (language,)
        predictions = {}
        uncertain_words = set()
        load_error = None
        for lang in languages:
            try:
                engine = self._engine(lang)
            except (OSError, ValueError) as error:
                load_error = error
                continue
            predictions[lang] = engine.predict(primary)
            best = _pick(predictions[lang], lang)
            if best and not expanded and (language != "auto" or best[1] >= 0.88):
                votes, score, text = best
                if len(text) < 3 or score >= 0.97 or _common_words(text, lang):
                    self._preferred = lang
                    return _preserve_diaeresis(text, line), angle
                uncertain_words.add(lang)

        retries = [
            _prepare(line, 0.04),
            _prepare(line, 0.10, shear=-0.15),
            _prepare(line, 0.14, shear=0.15),
        ]
        if line.shape[1] < line.shape[0] / 4:
            widened = cv2.resize(line, None, fx=1.8, fy=1)
            retries.append(_prepare(widened, 0.10))
        if expanded:
            thinner = cv2.dilate(line, np.ones((3, 3), np.uint8), iterations=max(1, round(line.shape[0] / 125)))
            retries.append(_prepare(thinner, 0.10))
        if angle:
            retries.append(_prepare(ink, 0.08))
        choices = []
        for lang, guesses in predictions.items():
            variants = retries
            if lang in uncertain_words:
                thicker = cv2.erode(line, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
                variants = [*retries, _prepare(line, 0.22), _prepare(thicker, 0.12)]
            guesses.extend(self._engine(lang).predict(variants))
            if best := _pick(guesses, lang):
                votes, score, text = best
                choices.append((score, votes, text, lang))
        if not choices:
            if load_error:
                raise load_error
            return "", angle
        choices.sort(reverse=True)
        score, _, text, lang = choices[0]
        if len(choices) > 1 and score - choices[1][0] < 0.08:
            return "", angle
        self._preferred = lang
        return _preserve_diaeresis(text, line), angle
