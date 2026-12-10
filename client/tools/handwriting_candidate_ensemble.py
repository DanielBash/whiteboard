"""Объединение ответов локальных распознавателей без доступа к эталонному тексту."""

import re
from difflib import SequenceMatcher
from importlib import import_module
from unicodedata import normalize

from .handwriting_notation import canonical_formula, looks_formula

_TOOLS = "client.tools.handwriting_candidate_"
_LINE = (("vision", 0.4), ("paddle", 0.35), ("geometry", 0.25))
_CYRILLIC = re.compile(r"[А-Яа-яЁё]")
PRESETS = {
    "ensemble": _LINE,
    "ensemble-trocr": (("trocr", 0.85), *_LINE),
    "ensemble-vl": (("vl", 0.72), *_LINE),
    "ensemble-vl-trocr": (("trocr", 0.85), ("vl", 0.72), *_LINE),
    "ensemble-math": (("vl", 0.75), ("qwen", 0.70), *_LINE),
}


def members(preset):
    return [(_TOOLS + name, weight) for name, weight in PRESETS[preset]]


def _key(text):
    if looks_formula(text):
        return canonical_formula(text)
    return " ".join(normalize("NFC", text).casefold().split())


def merge(readings):
    choices = [(raw, corrected, weight, _key(corrected))
               for raw, corrected, weight in readings if corrected.strip()]
    if not choices:
        return "", ""

    def rank(choice):
        _, _, weight, key = choice
        agreement = sum(other_weight for _, _, other_weight, other_key in choices if key == other_key)
        proximity = sum(
            other_weight * SequenceMatcher(None, key, other_key, autojunk=False).ratio()
            for _, _, other_weight, other_key in choices if key != other_key
        )
        return agreement + 0.2 * proximity, weight

    raw, corrected, _, _ = max(choices, key=rank)
    return raw, corrected


def _is_cyrillic_prose(text):
    letters = sum(char.isalpha() for char in text)
    cyrillic = len(_CYRILLIC.findall(text))
    return cyrillic >= 2 and 3 * cyrillic >= 2 * letters and not re.search(r"[=√≥≤^+]", text)


def combine(results, preset):
    weights = members(preset)
    specialist = _TOOLS + "trocr"
    independent = _TOOLS + "vl"
    if independent in results and results[independent][0].strip():
        use_specialist = _is_cyrillic_prose(results[independent][0])
    else:
        use_specialist = any(_is_cyrillic_prose(raw) for name, (raw, _) in results.items() if name != specialist)
    return merge([(*results[name], weight) for name, weight in weights if name != specialist or use_specialist])


def create(models, preset="ensemble"):
    recognizers = {name: import_module(name).create(models) for name, _ in members(preset)}

    def recognize(png, strokes):
        return combine({name: read(png, strokes) for name, read in recognizers.items()}, preset)

    return recognize
