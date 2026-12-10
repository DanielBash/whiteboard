"""Экспериментальное распознавание рукописного ввода через локальный PaddleOCR-VL."""

from .handwriting_candidate_vision import orient_png
from .handwriting_local_vision import CACHE, LocalVision
from .handwriting_spelling import correct_text


def create(models):
    del models
    engine = LocalVision(CACHE / "paddleocr-vl", context=2048)

    def recognize(png, strokes):
        del strokes
        raw = engine.read(orient_png(png), "OCR:", max_tokens=256)
        return raw, correct_text(raw)

    return recognize
