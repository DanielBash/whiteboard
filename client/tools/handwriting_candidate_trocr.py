"""Local quantized TrOCR recognizer for Cyrillic handwriting."""
import re
from io import BytesIO
from os import environ
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer


class RussianTrOCR:
    def __init__(self, root: Path):
        self.tokenizer = Tokenizer.from_file(str(root / 'tokenizer.json'))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.encoder = ort.InferenceSession(str(root / 'onnx/encoder_model_quantized.onnx'), options,
                                             providers=['CPUExecutionProvider'])
        self.decoder = ort.InferenceSession(str(root / 'onnx/decoder_model_quantized.onnx'), options,
                                             providers=['CPUExecutionProvider'])

    def read(self, png: bytes):
        image = Image.open(BytesIO(png)).convert('RGB').resize((384, 384), Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)[None] / 127.5 - 1
        hidden = self.encoder.run(None, {'pixel_values': pixels})[0]
        ids = [0]
        for _ in range(63):
            logits = self.decoder.run(None, {'input_ids': np.array([ids], np.int64),
                                              'encoder_hidden_states': hidden})[0]
            token = int(logits[0, -1].argmax())
            if token == 2:
                break
            ids.append(token)
        raw = self.tokenizer.decode(ids, skip_special_tokens=True).strip()
        return raw

    def __call__(self, png: bytes, strokes: list[dict]):
        raw = self.read(png)
        if re.search(r'[0-9=+*/^<>√∑∫]', raw):
            return raw, raw
        from .handwriting_spelling import correct_text
        return raw, correct_text(raw)


def create(models: Path):
    cache = Path(environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return RussianTrOCR(cache / "whiteboard" / "trocr-ru")
