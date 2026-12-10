"""Облачное распознавание рукописного ввода через бесплатный уровень Gemini API."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from time import monotonic

from pydantic import BaseModel

from .handwriting_rotation import pad_png

DEFAULT_FAST_MODEL = "gemini-3.5-flash-lite"
DEFAULT_LONG_MODEL = "gemini-4-hydrogen"

_LANGUAGE_HINTS = {
    "auto": "Russian (Cyrillic), English (Latin), mixed Russian and English, or math expressions.",
    "ru": "Russian (Cyrillic), plus digits, punctuation, or math symbols if present.",
    "en": "English (Latin), plus digits, punctuation, or math symbols if present.",
}

_BASE_PROMPT = (
    "Transcribe the handwritten text or math expression in this image exactly as written. "
    "Keep the original language, mixed scripts, spelling, case, and punctuation. "
    "Do not translate, correct spelling, solve equations, or add commentary. "
    "For math expressions, use concise ASCII/Unicode notation when clear (like x^2, 1/2, log2(3), √(x + 1) = 4, t ≥ 0), "
    "or LaTeX when needed for complex fractions or roots. "
    "The handwriting may be tilted or rotated at any angle: read it regardless of orientation, "
    "and set angle_deg to the clockwise baseline angle in degrees from horizontal in (-180, 180] "
    "(0 if horizontal, negative if sloping upward left-to-right, positive if sloping downward left-to-right, "
    "90 if written top-to-bottom, -90 if written bottom-to-top, 180 if upside down)."
)


class GeminiUnavailable(RuntimeError):
    pass


class _FastOutput(BaseModel):
    text: str
    angle_deg: float


class _LongOutput(BaseModel):
    text: str
    alternatives: list[str]
    angle_deg: float


def _read_dotenv(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    try:
        from dotenv import dotenv_values
    except ImportError:
        return {}
    return {k: v for k, v in dotenv_values(path).items() if v is not None}


def _env_values() -> dict[str, str]:
    client_dir = Path(__file__).resolve().parents[1]
    root_env = _read_dotenv(client_dir.parent / ".env")
    client_env = _read_dotenv(client_dir / ".env")
    exe_env = _read_dotenv(Path(sys.executable).with_name(".env")) if getattr(sys, "frozen", False) else {}
    return {**root_env, **os.environ, **client_env, **exe_env}


def _clean_text(text: str) -> str:
    return " ".join(text.split())


def _parse_response(response, long: bool):
    parsed = getattr(response, "parsed", None)
    if parsed is not None:
        text = _clean_text(parsed.text or "")
        angle = float(parsed.angle_deg) if parsed.angle_deg is not None else None
        if long:
            alts = [_clean_text(a) for a in (parsed.alternatives or ()) if _clean_text(a)]
            return text, alts, angle
        return text, angle

    raw = (getattr(response, "text", None) or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    try:
        data = json.loads(raw)
    except ValueError:
        text = _clean_text(raw)
        return (text, [], None) if long else (text, None)
    text = _clean_text(str(data.get("text", "")))
    raw_angle = data.get("angle_deg")
    angle = float(raw_angle) if isinstance(raw_angle, (int, float)) else None
    if long:
        alts = [_clean_text(str(a)) for a in data.get("alternatives", ()) if _clean_text(str(a))]
        return text, alts, angle
    return text, angle


class GeminiHandwriting:
    def __init__(self):
        self._client = None
        self._api_key = ""
        self._cooldown_until = 0.0

    def _settings(self):
        values = _env_values()
        api_key = (values.get("GEMINI_API_KEY") or values.get("GOOGLE_API_KEY") or "").strip()
        override = (values.get("GEMINI_HANDWRITING_MODEL") or "").strip()
        fast_model = override or (values.get("GEMINI_HANDWRITING_FAST_MODEL") or DEFAULT_FAST_MODEL).strip()
        long_model = override or (values.get("GEMINI_HANDWRITING_LONG_MODEL") or DEFAULT_LONG_MODEL).strip()
        return api_key, fast_model, long_model

    def _get_client(self, timeout_ms: int):
        if monotonic() < self._cooldown_until:
            raise GeminiUnavailable("Gemini API temporarily cooled down")
        api_key, fast_model, long_model = self._settings()
        if not api_key:
            raise GeminiUnavailable("GEMINI_API_KEY is not configured")
        from google import genai
        from google.genai import types

        if self._client is None or api_key != self._api_key:
            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
            self._api_key = api_key
        return self._client, types, fast_model, long_model

    def _call(self, png: bytes, language: str, *, long: bool):
        timeout_ms = 20_000 if long else 12_000
        client, types, fast_model, long_model = self._get_client(timeout_ms)
        from google.genai import errors

        primary = long_model if long else fast_model
        secondary = fast_model if long else long_model
        models = (primary,) if primary == secondary else (primary, secondary)

        hint = _LANGUAGE_HINTS.get(language, _LANGUAGE_HINTS["auto"])
        prompt = f"{_BASE_PROMPT}\nExpected content: {hint}"
        if long:
            prompt += "\nIf ambiguous, provide up to 2 plausible alternatives in alternatives."
        image_part = types.Part.from_bytes(data=pad_png(png, padding=16), mime_type="image/png")

        last_error = None
        for index, model in enumerate(models):
            level = types.ThinkingLevel.MINIMAL if "lite" in model.lower() else types.ThinkingLevel.LOW
            config = types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=384 if long else 256,
                response_mime_type="application/json",
                response_schema=_LongOutput if long else _FastOutput,
                thinking_config=types.ThinkingConfig(thinking_level=level),
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=[image_part, prompt],
                    config=config,
                )
                return _parse_response(response, long=long)
            except errors.APIError as error:
                last_error = error
                if error.code in (400, 404) and index + 1 < len(models):
                    continue
                if error.code in (401, 403, 429):
                    self._cooldown_until = monotonic() + 60.0
                else:
                    self._cooldown_until = monotonic() + 15.0
                raise GeminiUnavailable(f"Gemini API error {error.code}: {error.message}") from error
            except Exception as error:
                self._cooldown_until = monotonic() + 15.0
                raise GeminiUnavailable(f"Gemini request failed: {error}") from error
        raise GeminiUnavailable(f"Gemini model unavailable: {last_error}")

    def fast(self, png: bytes, language: str):
        return self._call(png, language, long=False)

    def long(self, png: bytes, language: str):
        return self._call(png, language, long=True)
