import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import numpy as np
import onnxruntime as ort
import yaml

_MODELS = {
    "ru": (
        "metrika-cyrillic",
        "metrika-labs/PP-OCRv6_medium_rec_cyrillic_onnx/resolve/4f35024ef590b24c12101abfa5184c7fbb5f7299/",
        "997e543cc73c2f99935fce99a79a74a5165602c816e15cf2b3e923e5a3420ac0",
        "e12f6431b18adab6688549491b4adb99692c8a06b3943955fbed3d4564620628",
    ),
    "en": (
        "paddle-latin",
        "PaddlePaddle/PP-OCRv6_medium_rec_onnx/resolve/50c7eacafc52fa7bcf4194e8cd08e46f8558504b/",
        "9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba",
        "991b700facf5b50a7de193468207d5f4255b538dde0d312ae3b7c7a9b6873129",
    ),
}


def model_file(path: Path, url, expected):
    if path.is_file():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == expected:
                return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as download:
        temporary = Path(download.name)
    try:
        digest = hashlib.sha256()
        with urlopen(url, timeout=12) as response, temporary.open("wb") as stream:
            while chunk := response.read(256 * 1024):
                digest.update(chunk)
                stream.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Incorrect checksum for {path.name}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


class PaddleOCR:
    def __init__(self, models, language):
        folder, source, model_hash, config_hash = _MODELS[language]
        url = f"https://huggingface.co/{source}"
        config = model_file(models / folder / "inference.yml", url + "inference.yml", config_hash)
        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        symbols = yaml.load(config.read_text(encoding="utf-8"), Loader=loader)["PostProcess"]["character_dict"]
        self._symbols = ["", *symbols, " "]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        model = model_file(models / folder / "inference.onnx", url + "inference.onnx?download=true", model_hash)
        self._session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name

    def predict(self, images):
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
