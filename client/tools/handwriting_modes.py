"""Выбор моделей распознавания почерка для интерактивной кисти."""

from __future__ import annotations

import logging
import re
from time import monotonic

from .handwriting_gemini import GeminiHandwriting, GeminiUnavailable
from .handwriting_inputtools import InputToolsHandwriting, InputToolsUnavailable
from .handwriting_local_vision import LocalVision, resize_png
from .handwriting_notation import looks_formula
from .handwriting_ocr import HandwritingOCR
from .handwriting_rotation import estimate_rotation, rotate_png
from .handwriting_spelling import correct_text

_CYRILLIC = re.compile("[А-Яа-яЁё]")
_LOGGER = logging.getLogger(__name__)


class HandwritingModes:
    def __init__(self, models):
        self._models = models.parent
        self._inputtools = InputToolsHandwriting()
        self._gemini = GeminiHandwriting()
        self._line = HandwritingOCR(models)
        self._vision = None
        self._russian = None
        self._retry_after = {}
        self._warned_fallback = False

    def _log_fallback(self, name: str, error: Exception):
        if not self._warned_fallback:
            self._warned_fallback = True
            _LOGGER.warning("%s unavailable, using fallback: %s", name, error)

    def fast(self, image, language, strokes=()):
        if strokes:
            try:
                candidates, angle = self._inputtools.read(image, strokes, language)
                return (candidates[0] if candidates else ""), angle
            except InputToolsUnavailable as error:
                self._log_fallback("Input Tools", error)
        try:
            text, model_angle = self._gemini.fast(image, language)
            text = " ".join(text.split())
            angle = estimate_rotation(image, strokes, model_angle, text=text)
            return (correct_text(text), angle) if text else ("", angle)
        except (GeminiUnavailable, ImportError) as error:
            self._log_fallback("Cloud OCR", error)
        text, angle = self._line.read(image, language, expanded=False, margins=(0.08, 0.20), strokes=strokes)
        return correct_text(text), angle

    def long(self, image, language, strokes=()):
        if strokes:
            try:
                candidates, angle = self._inputtools.read(image, strokes, language)
                return candidates[:6], angle
            except InputToolsUnavailable as error:
                self._log_fallback("Input Tools", error)
        try:
            text, alts, model_angle = self._gemini.long(image, language)
            angle = estimate_rotation(image, strokes, model_angle, text=text)
            choices = self._collect_choices((text, *alts))
            return tuple(choices), angle
        except (GeminiUnavailable, ImportError) as error:
            self._log_fallback("Cloud OCR", error)

        angle = estimate_rotation(image, strokes)
        oriented = rotate_png(image, angle) if angle else image
        predictions = []
        if language != "ru":
            predictions.append(self._try(self._read_vision, oriented))
        if language != "en":
            russian = self._try(self._read_russian, oriented)
            if _CYRILLIC.search(russian):
                predictions.append(russian)
        if language == "ru" and not predictions:
            vision = self._try(self._read_vision, oriented)
            if looks_formula(vision):
                predictions.append(vision)
        choices = self._collect_choices(predictions)
        if not choices:
            text, line_angle = self._line.read(
                image, language, expanded=False, margins=(0.08, 0.20), strokes=strokes,
            )
            return ((correct_text(text),) if text else ()), (line_angle or angle)
        return tuple(choices), angle

    def _collect_choices(self, predictions):
        choices = {}
        for prediction in predictions:
            text = " ".join(prediction.split())
            if text:
                choices[correct_text(text)] = None
                choices[text] = None
        return choices

    def _try(self, read, image):
        if monotonic() < self._retry_after.get(read, 0):
            return ""
        try:
            return read(image)
        except Exception:
            self._retry_after[read] = monotonic() + 30
            _LOGGER.exception("Optional handwriting model unavailable: %s", read.__name__)
            return ""

    def _read_vision(self, image):
        if self._vision is None:
            self._vision = LocalVision(self._models / "paddleocr-vl", context=2048)
        try:
            return self._vision.read(resize_png(image, 640), "OCR:", max_tokens=128)
        except Exception:
            self._vision.close()
            self._vision = None
            raise

    def _read_russian(self, image):
        if self._russian is None:
            from .handwriting_candidate_trocr import RussianTrOCR

            self._russian = RussianTrOCR(self._models / "trocr-ru")
        return self._russian.read(image)
