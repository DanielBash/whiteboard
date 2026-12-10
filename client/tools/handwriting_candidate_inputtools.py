"""Кандидат распознавания почерка по штрихам через Input Tools (как в inkcode)."""

from __future__ import annotations

from .handwriting_inputtools import InputToolsHandwriting


def create(models):
    del models
    engine = InputToolsHandwriting()

    def recognize(png, strokes):
        candidates, _ = engine.read(png, strokes, "auto")
        text = candidates[0] if candidates else ""
        return text, text

    return recognize
