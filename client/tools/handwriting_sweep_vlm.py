"""Local, label-independent vision-model presets for handwriting evaluation."""

from __future__ import annotations

from pathlib import Path

from .handwriting_candidate_vision import orient_png
from .handwriting_local_vision import CACHE, LocalVision, resize_png
from .handwriting_spelling import correct_text

PRESETS = (
    "paddle_native_640",
    "paddle_deskew_640",
    "paddle_deskew_384",
    "paddle_formula_640",
    "glm_text_640",
    "glm_formula_640",
    "qwen_multilingual_640",
    "qwen_multilingual_deskew_384",
)

_QWEN_PROMPT = (
    "Transcribe the handwriting exactly, including Russian or English letters, "
    "mixed scripts, mathematical symbols, case and punctuation. Preserve spelling. "
    "Use LaTeX for mathematical superscripts, subscripts and fractions. "
    "Return only the transcription; do not translate, correct, solve or explain."
)

# Engine instances are reused when multiple presets are evaluated in one process.
_ENGINES: dict[tuple[Path, str, str], LocalVision] = {}


def _engine(models: Path, family: str) -> LocalVision:
    if family == "paddle":
        folder, model, projector = CACHE / "paddleocr-vl", "model.gguf", "mmproj.gguf"
    elif family == "qwen":
        folder, model, projector = CACHE / "qwen3-vl-2b", "model.gguf", "mmproj.gguf"
    else:
        folder, model, projector = models / "glm-ocr-gguf", "GLM-OCR-Q8_0.gguf", "mmproj-GLM-OCR-Q8_0.gguf"
    key = folder, model, projector
    if key not in _ENGINES:
        _ENGINES[key] = LocalVision(folder, model, projector, context=2048 if family != "qwen" else 4096)
    return _ENGINES[key]


def create(models: Path, preset: str):
    if preset not in PRESETS:
        raise ValueError(f"Unknown vision preset: {preset}")
    family = preset.split("_", 1)[0]
    engine = _engine(Path(models), family)
    deskew = "deskew" in preset
    max_side = 384 if preset.endswith("384") else 640
    if family == "qwen":
        prompt = _QWEN_PROMPT
    elif "formula" in preset:
        prompt = "Formula Recognition:"
    elif family == "glm":
        prompt = "Text Recognition:"
    else:
        prompt = "OCR:"

    def recognize(png: bytes, strokes: list[dict]) -> tuple[str, str]:
        del strokes
        if deskew:
            png = orient_png(png, max_angle=70, margin_ratio=0.13)
        raw = engine.read(resize_png(png, max_side), prompt, max_tokens=128)
        return raw, correct_text(raw)

    return recognize
