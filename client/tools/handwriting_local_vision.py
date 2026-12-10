"""Локальный запуск мультимодального OCR через llama-server."""

from __future__ import annotations

import atexit
import base64
import http.client
import json
import os
import shutil
import socket
import subprocess
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryFile

import cv2
import numpy as np

CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "whiteboard"
LOOPBACK = "127.0.0.1"


def resize_png(png: bytes, max_side: int) -> bytes:
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or not image.size:
        return png
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width), (262144 / (height * width)) ** 0.5)
    if scale >= 1:
        return png
    target = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = cv2.resize(image, target, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".png", resized)
    return encoded.tobytes() if ok else png


def _executable():
    configured = os.environ.get("WHITEBOARD_LLAMA_SERVER")
    if configured:
        return configured
    cached = CACHE / "llama-runtime" / "llama-server"
    if cached.is_file():
        return str(cached)
    installed = shutil.which("llama-server")
    if installed:
        return installed
    raise FileNotFoundError("Set WHITEBOARD_LLAMA_SERVER to a compatible llama-server executable")


class LocalVision:
    def __init__(self, models, model_name="model.gguf", projector_name="mmproj.gguf", *, context=4096):
        model = models / model_name
        projector = models / projector_name
        for path in (model, projector):
            if not path.is_file():
                raise FileNotFoundError(path)

        with socket.socket() as sock:
            sock.bind((LOOPBACK, 0))
            self.port = sock.getsockname()[1]
        executable = _executable()
        args = [
            executable, "-m", str(model), "--mmproj", str(projector),
            "--host", LOOPBACK, "--port", str(self.port),
            "--threads", "2", "--ctx-size", str(context), "--parallel", "1", "--no-webui",
        ]
        env = os.environ.copy()
        library_dir = Path(executable).resolve().parent
        if (library_dir / "libllama-server-impl.so").is_file():
            paths = [str(library_dir), env.get("LD_LIBRARY_PATH")]
            env["LD_LIBRARY_PATH"] = os.pathsep.join(path for path in paths if path)
        with TemporaryFile() as logs:
            self.process = subprocess.Popen(args, env=env, stdout=logs, stderr=subprocess.STDOUT)
            atexit.register(self.close)
            try:
                self._wait_until_ready()
            except (RuntimeError, TimeoutError) as error:
                self.close()
                logs.seek(max(0, logs.seek(0, os.SEEK_END) - 3000))
                raise RuntimeError(f"{error}\n{logs.read().decode(errors='replace')}") from error

    def _wait_until_ready(self):
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server exited with status {self.process.returncode}")
            try:
                with closing(http.client.HTTPConnection(LOOPBACK, self.port, timeout=1)) as connection:
                    connection.request("GET", "/health")
                    if connection.getresponse().status == 200:
                        return
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(0.25)
        raise TimeoutError("llama-server did not become ready")

    def read(self, png, prompt, max_tokens=128):
        image = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
        payload = json.dumps({
            "model": "local", "temperature": 0, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": image}},
                {"type": "text", "text": prompt},
            ]}],
        }).encode("utf-8")
        with closing(http.client.HTTPConnection(LOOPBACK, self.port, timeout=180)) as connection:
            connection.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
            response = connection.getresponse()
            result = json.load(response)
            if response.status != 200:
                raise RuntimeError(f"Local OCR returned HTTP {response.status}: {result}")
        return result["choices"][0]["message"]["content"].strip()

    def close(self):
        atexit.unregister(self.close)
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
