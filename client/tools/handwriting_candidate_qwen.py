"""Экспериментальное распознавание рукописных строк через локальный Qwen3-VL."""

from .handwriting_candidate_vision import orient_png
from .handwriting_local_vision import CACHE, LocalVision
from .handwriting_spelling import correct_text

_PROMPT = (
    "Transcribe the handwriting exactly. Keep the original language, spelling, case, and punctuation. "
    "For math, preserve operators and the placement of exponents, subscripts, and fractions using LaTeX. "
    "Return only the transcription. Do not translate, spell-check, solve, or explain."
)


def create(models):
    del models
    engine = LocalVision(CACHE / "qwen3-vl-2b")

    def recognize(png, strokes):
        del strokes
        raw = engine.read(orient_png(png, max_angle=70, margin_ratio=0.13), _PROMPT, max_tokens=96)
        return raw, correct_text(raw)

    return recognize
