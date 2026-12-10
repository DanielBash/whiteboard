"""Экспериментальное распознавание рукописных формул через локальный GLM-OCR."""

from .handwriting_candidate_vision import orient_png
from .handwriting_local_vision import LocalVision


def create(models):
    engine = LocalVision(
        models / "glm-ocr-gguf", "GLM-OCR-Q8_0.gguf", "mmproj-GLM-OCR-Q8_0.gguf", context=2048,
    )

    def recognize(png, strokes):
        del strokes
        raw = engine.read(orient_png(png), "Formula Recognition:", max_tokens=256)
        return raw, raw

    return recognize
