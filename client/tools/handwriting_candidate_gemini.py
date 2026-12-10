"""Кандидат распознавания рукописного ввода через Gemini API для handwriting_eval."""

from __future__ import annotations

from .handwriting_gemini import GeminiHandwriting
from .handwriting_spelling import correct_text


def create(models):
    del models
    engine = GeminiHandwriting()

    def recognize(png, strokes):
        del strokes
        raw, _ = engine.fast(png, "auto")
        return raw, correct_text(raw)

    return recognize
