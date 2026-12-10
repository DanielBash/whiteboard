"""Нормализация эквивалентных обозначений для сравнения математической записи."""

import re
import unicodedata

SUPERSCRIPT = "⁰¹²³⁴⁵⁶⁷⁸⁹"
SUBSCRIPT = "₀₁₂₃₄₅₆₇₈₉"
DIGITS = "0123456789"
LATEX_COMMAND = re.compile(r"\\(?:left|right)(?![a-z])")

_FORMULA = re.compile(
    rf"[=≥≤≠√±^∑∫{SUPERSCRIPT}{SUBSCRIPT}]|\b(?:log\d*|sin|cos|tan)\s*\(|\d\s*[/×÷*+<>-]\s*\d"
    r"|\\(?:[dt]?frac|sqrt|log|sin|cos|tan|sum|int|lim)\b"
)


def looks_formula(text):
    return bool(_FORMULA.search(text))


def _latex_to_formula(text):
    text = text.strip("$")
    for opening, closing in ((r"\[", r"\]"), (r"\(", r"\)")):
        if text.startswith(opening) and text.endswith(closing):
            text = text[len(opening):-len(closing)]
    text = LATEX_COMMAND.sub("", text)
    text = re.sub(r"\\[,;!]", "", text)
    text = re.sub(r"\\(?:mathrm|operatorname|text)\{([a-zA-Z]+)\}", r"\1", text)
    commands = {
        "log": "log", "sin": "sin", "cos": "cos", "tan": "tan", "pi": "π",
        "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "times": "*", "cdot": "*", "div": "/",
    }
    text = re.sub(r"\\([a-zA-Z]+)", lambda match: commands.get(match[1], match[0]), text)
    text = re.sub(r"\\sqrt\{([^{}]+)\}", r"√(\1)", text)
    text = re.sub(r"\\(?:dfrac|tfrac|frac)\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\^\{([0-9]+)\}", r"^\1", text)

    def log_with_base(match):
        base = match[1] or match[2]
        argument = f"({match[3]})" if match[3] else ""
        return f"log{base}{argument}"

    text = re.sub(r"\blog_(?:\{(\d+)\}|(\d))(\d+|[a-zA-Z])?", log_with_base, text)
    text = re.sub(r"_\{([0-9]+)\}", r"_\1", text)
    return re.sub(r"\(([a-zA-Z0-9]+)\)(?=/)|(?<=/)\(([a-zA-Z0-9]+)\)", r"\1\2", text)


def canonical_formula(text):
    text = unicodedata.normalize("NFC", text)
    text = text.translate(str.maketrans({"−": "-", "⁄": "/", "÷": "/", "×": "*", "·": "*"}))
    text = re.sub(
        f"[{SUBSCRIPT}]+", lambda m: "_{" + m[0].translate(str.maketrans(SUBSCRIPT, DIGITS)) + "}", text,
    )
    text = re.sub(f"[{SUPERSCRIPT}]+", lambda m: "^" + m[0].translate(str.maketrans(SUPERSCRIPT, DIGITS)), text)
    return _latex_to_formula("".join(text.split()))

