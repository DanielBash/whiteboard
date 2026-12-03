import hashlib
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import numpy as np
import onnxruntime as ort
import yaml
from pymorphy3 import MorphAnalyzer


_MODEL_URL = (
    "https://huggingface.co/metrika-labs/PP-OCRv6_medium_rec_cyrillic_onnx/"
    "resolve/4f35024ef590b24c12101abfa5184c7fbb5f7299/"
)
_FILES = {
    "inference.onnx": "997e543cc73c2f99935fce99a79a74a5165602c816e15cf2b3e923e5a3420ac0",
    "inference.yml": "e12f6431b18adab6688549491b4adb99692c8a06b3943955fbed3d4564620628",
}
_WORD = re.compile(r"[А-Яа-яЁё]+")


def _file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _model_file(folder: Path, name):
    path = folder / name
    expected = _FILES[name]
    if path.is_file() and _file_digest(path) == expected:
        return path
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=folder, delete=False) as download:
        temporary = Path(download.name)
    try:
        with urlopen(_MODEL_URL + name, timeout=20) as response, temporary.open("wb") as stream:
            while chunk := response.read(256 * 1024):
                stream.write(chunk)
        if _file_digest(temporary) != expected:
            raise ValueError(f"Incorrect checksum for {name}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _prepare(ink, margin, rotation=0, shear=0):
    padding = max(3, round(ink.shape[0] * margin))
    padded = cv2.copyMakeBorder(ink, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=255)
    if rotation or shear:
        h, w = padded.shape
        transform = cv2.getRotationMatrix2D((w / 2, h / 2), rotation, 1)
        transform[0, 1] += shear
        transform[0, 2] -= shear * h / 2
        padded = cv2.warpAffine(padded, transform, (w, h), borderValue=255)
    return padded


class CyrillicOCR:
    def __init__(self, models):
        config = _model_file(models, "inference.yml")
        symbols = yaml.safe_load(config.read_text(encoding="utf-8"))["PostProcess"]["character_dict"]
        self._symbols = ["", *symbols, " "]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        model = _model_file(models, "inference.onnx")
        self._session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        self._words = MorphAnalyzer(lang="ru")

    def _infer(self, images):
        widths = [min(640, (48 * ink.shape[1] + ink.shape[0] - 1) // ink.shape[0]) for ink in images]
        batch = np.zeros((len(images), 3, 48, max(160, *widths)), dtype=np.float32)
        for i, (ink, width) in enumerate(zip(images, widths)):
            batch[i, :, :, :width] = cv2.resize(ink, (width, 48)).astype(np.float32) / 127.5 - 1
        predictions = []
        for output in self._session.run(None, {self._input: batch})[0]:
            labels = output.argmax(axis=1)
            keep = (labels != 0) & (labels != np.r_[0, labels[:-1]])
            if keep.any():
                text = "".join(self._symbols[label] for label in labels[keep]).strip()
                predictions.append((text, float(output.max(axis=1)[keep].mean())))
            else:
                predictions.append(("", 0))
        return predictions

    def recognize(self, data, upscaled=False):
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        points = cv2.findNonZero(cv2.inRange(image, 0, 180))
        if points is None:
            return []
        x, y, w, h = cv2.boundingRect(points)
        if w < h or h < 8:
            return []
        ink = np.where(image[y:y + h, x:x + w] <= 180, 0, 255).astype(np.uint8)
        center, (width, height), angle = cv2.minAreaRect(points)
        if height > width:
            width, height, angle = height, width, angle + 90
        angle = (angle + 90) % 180 - 90
        variants = [
            _prepare(ink, 0.10),
            _prepare(ink, 0.10, shear=-0.15),
            _prepare(ink, 0.18, shear=0.15),
        ]
        if abs(angle) >= 12:
            variants.append(_prepare(ink, 0.14, rotation=angle))
        if upscaled:
            variants.append(_prepare(ink, 0.035))
        aspect = width / max(height, 1)
        predictions = self._infer(variants)
        text = self._pick(predictions, aspect)
        if not text and aspect >= 1.4:
            # Thick strokes can close handwritten letter openings at the model's 48 px input height.
            thinner = cv2.dilate(ink, np.ones((3, 3), np.uint8), iterations=max(1, round(h / 125)))
            retries = [_prepare(thinner, 0.10, shear=-0.15), _prepare(ink, 0.10, shear=0.10)]
            text = self._pick(predictions + self._infer(retries), aspect)
        if not text:
            return []
        box = cv2.boxPoints((center, (width + 4, height + 4), angle))
        return [(text, box[[1, 2, 3, 0]].tolist())]

    def _pick(self, predictions, aspect):
        eligible = []
        for text, score in predictions:
            words = _WORD.findall(text)
            letters = sum(ch.isalpha() for ch in text)
            if not words or sum(map(len, words)) != letters or letters < 3 or score < 0.75:
                continue
            if letters < 5 and aspect < 1.4:
                continue
            known = all(self._words.word_is_known(word) for word in words)
            agreeing = sum(value.casefold() == text.casefold() and conf >= 0.79 for value, conf in predictions)
            long_match = letters >= 5 and (score >= 0.85 or agreeing >= 2)
            if known and (long_match or agreeing >= 2 and score >= 0.90):
                eligible.append((known, agreeing, score, text))
            elif agreeing >= 2 and letters >= 4 and score >= 0.93:
                eligible.append((known, agreeing, score, text))
        if not eligible:
            return ""
        eligible.sort(reverse=True)
        known, agreeing, score, text = eligible[0]
        if any(other.casefold() != text.casefold() and is_known == known and votes == agreeing
               and other_score > score - 0.06 for is_known, votes, other_score, other in eligible[1:]):
            return ""
        return text
