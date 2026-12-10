"""Загрузка и проверка настроек клиента."""

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

from dotenv import dotenv_values

from . import settings


@dataclass(frozen=True)
class StreamConfig:
    publisher_url: str
    viewer_url: str = field(repr=False)
    secret_key: str = field(repr=False)
    fps: int


def load_config(path=None):
    defaults = {name: value for name, value in vars(settings).items() if name.isupper()}
    bundled = Path(__file__).with_name(".env")
    if path is None:
        base = {name: value for name, value in dotenv_values(bundled).items() if value is not None}
        external = Path(sys.executable).with_name(".env") if getattr(sys, "frozen", False) else None
        overrides = (
            {name: value for name, value in dotenv_values(external).items() if value is not None}
            if external is not None
            else {}
        )
        values = {**defaults, **base, **os.environ, **overrides}
    else:
        overrides = {name: value for name, value in dotenv_values(path).items() if value is not None}
        values = {**defaults, **os.environ, **overrides}
    server = urlsplit(values["SERVER_URL"])
    public = urlsplit(values["PUBLIC_URL"] or values["SERVER_URL"])
    for address in (server, public):
        if (
            address.scheme not in {"http", "https", "ws", "wss"}
            or not address.hostname
            or address.username is not None
            or any(part in {".", ".."} for part in address.path.split("/"))
            or "//" in address.path
            or address.query
            or address.fragment
            or address.port == 0
        ):
            raise ValueError("Укажите URL сервера в формате https://host:port")
    if not values["SECRET_KEY"] or not values["VIEW_KEY"]:
        raise ValueError("Укажите SECRET_KEY и VIEW_KEY в client/.env")
    fps = int(values["STREAM_FPS"])
    if not 1 <= fps <= 60:
        raise ValueError("STREAM_FPS должен быть в диапазоне от 1 до 60")
    ws_scheme = "wss" if server.scheme in {"https", "wss"} else "ws"
    http_scheme = "https" if public.scheme in {"https", "wss"} else "http"
    return StreamConfig(
        urlunsplit((ws_scheme, server.netloc, server.path.rstrip("/") + "/ws/publish", "", "")),
        urlunsplit((http_scheme, public.netloc, public.path.rstrip("/") + "/", "", quote(values["VIEW_KEY"], safe=""))),
        values["SECRET_KEY"],
        fps,
    )
