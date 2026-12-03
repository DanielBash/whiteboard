"""Ретрансляция изменений доски по WebSocket."""

import hmac
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from threading import BoundedSemaphore, Condition

from dotenv import dotenv_values
from flask import Flask, request
from flask_sock import Sock
from simple_websocket import ConnectionClosed

EMPTY = {"viewport": None, "order": [], "groups": {}, "assets": {}}
LEGACY_SLIDE = "live"


@dataclass(frozen=True)
class Deck:
    slides: tuple[str, ...]
    active: str | None
    scenes: dict


EMPTY_DECK = Deck((), None, {})
KEYS = {**os.environ, **dotenv_values(Path(__file__).with_name(".env"))}
SECRET_KEY = KEYS.get("SECRET_KEY")
VIEW_KEY = KEYS.get("VIEW_KEY")
if not SECRET_KEY or not VIEW_KEY or SECRET_KEY == VIEW_KEY:
    raise RuntimeError("Укажите разные SECRET_KEY и VIEW_KEY в server/.env")

app = Flask(__name__)
app.config["SOCK_SERVER_OPTIONS"] = {"ping_interval": 25, "max_message_size": 16 * 1024 * 1024}
sock = Sock(app)
changed = Condition()
viewer_slots = BoundedSemaphore(24)
publisher_slot = BoundedSemaphore(1)
deck = EMPTY_DECK


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.after_request
def headers(response):
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; script-src 'self'; style-src 'self'; "
        "img-src data:; connect-src 'self' ws: wss:; frame-ancestors 'none'; base-uri 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


def _authenticate(websocket, key):
    provided = websocket.receive(timeout=5)
    if not isinstance(provided, str) or not hmac.compare_digest(provided.encode(), key.encode()):
        websocket.close(1008)
        return False
    return True


def _send(current):
    global deck
    with changed:
        deck = current
        changed.notify_all()


def _mapping(current, patch, value_type):
    if not isinstance(patch, dict):
        raise TypeError("Ожидался словарь")
    result = current.copy()
    for key, value in patch.items():
        if value is None:
            result.pop(key, None)
        elif len(key) <= 128 and isinstance(value, value_type):
            result[key] = value
        else:
            raise ValueError("Некорректное значение в словаре")
    return result


def _apply(previous, update):
    if not isinstance(update, dict) or update.keys() - (EMPTY.keys() | {"reset"}):
        raise ValueError("Некорректный кадр")
    if update.get("reset") is True:
        previous = EMPTY
    elif previous is EMPTY:
        raise ValueError("Требуется исходный кадр")

    viewport = update.get("viewport", previous["viewport"])
    if (
        not isinstance(viewport, list) or len(viewport) != 3
        or any(type(size) is not int or not 1 <= size <= 32768 for size in viewport[:2])
    ):
        raise ValueError("Некорректный размер холста")
    transform = viewport[2]
    if transform is not None and (
        not isinstance(transform, list) or len(transform) != 6
        or any(type(n) not in (int, float) or not math.isfinite(n) for n in transform)
    ):
        raise ValueError("Некорректное преобразование")

    groups = _mapping(previous["groups"], update["groups"], list) if "groups" in update else previous["groups"]
    assets = _mapping(previous["assets"], update["assets"], str) if "assets" in update else previous["assets"]
    order = update.get("order", previous["order"])
    if (
        not isinstance(order, list) or len(order) != len(groups)
        or any(not isinstance(key, str) for key in order) or set(order) != groups.keys()
    ):
        raise ValueError("Некорректный порядок рисования")
    return {"viewport": viewport, "order": order, "groups": groups, "assets": assets}


def _difference(previous, current):
    if previous is None:
        return {"reset": True, **current}
    update = {key: current[key] for key in ("viewport", "order") if current[key] != previous[key]}
    for key in ("groups", "assets"):
        before, after = previous[key], current[key]
        diff = {name: value for name, value in after.items() if before.get(name) is not value}
        diff.update(dict.fromkeys(before.keys() - after.keys()))
        if diff:
            update[key] = diff
    return update


def _apply_deck(previous, update):
    if not isinstance(update, dict):
        raise TypeError("Некорректное сообщение")
    if update.keys() == {"slides", "active"}:
        slides, active = update["slides"], update["active"]
        if (
            not isinstance(slides, list)
            or any(not isinstance(slide, str) or not 1 <= len(slide) <= 128 for slide in slides)
            or len(set(slides)) != len(slides)
            or active not in slides
        ):
            raise ValueError("Некорректный список слайдов")
        scenes = {slide: previous.scenes[slide] for slide in slides if slide in previous.scenes}
        return Deck(tuple(slides), active, scenes)

    if "slide" not in update and (previous is EMPTY_DECK or previous.slides == (LEGACY_SLIDE,)):
        scene = _apply(previous.scenes.get(LEGACY_SLIDE, EMPTY), update)
        return Deck((LEGACY_SLIDE,), LEGACY_SLIDE, {LEGACY_SLIDE: scene})

    slide = update.pop("slide", None)
    if not isinstance(slide, str) or slide not in previous.slides:
        raise ValueError("Неизвестный слайд")
    scenes = previous.scenes.copy()
    scenes[slide] = _apply(scenes.get(slide, EMPTY), update)
    return Deck(previous.slides, previous.active, scenes)


def _deck_updates(previous, current):
    if previous is None or (previous.slides, previous.active) != (current.slides, current.active):
        yield {"slides": current.slides, "active": current.active}

    old_scenes = previous.scenes if previous is not None else {}
    for slide, scene in current.scenes.items():
        old_scene = old_scenes.get(slide)
        if scene is not old_scene:
            update = _difference(old_scene, scene)
            if update:
                yield {"slide": slide, **update}


def _live_updates(previous, current):
    old_scene = previous.scenes.get(previous.active, EMPTY) if previous is not None else None
    scene = current.scenes.get(current.active, EMPTY)
    if scene is not old_scene:
        update = _difference(old_scene, scene)
        if update:
            yield update


@sock.route("/ws/publish")
def publish(websocket):
    try:
        if not _authenticate(websocket, SECRET_KEY):
            return
        if not publisher_slot.acquire(blocking=False):
            websocket.close(1013)
            return
        try:
            websocket.send("ready")
            previous = EMPTY_DECK
            while websocket.connected:
                payload = websocket.receive()
                if not isinstance(payload, str):
                    raise TypeError("Ожидалось текстовое сообщение")
                previous = _apply_deck(previous, json.loads(payload))
                _send(previous)
        except (TypeError, ValueError, OverflowError, RecursionError):
            if websocket.connected:
                websocket.close(1007)
        finally:
            _send(EMPTY_DECK)
            publisher_slot.release()
    except ConnectionClosed:
        return


@sock.route("/ws/view")
def view(websocket):
    if not viewer_slots.acquire(blocking=False):
        websocket.close(1013)
        return
    try:
        if not _authenticate(websocket, VIEW_KEY):
            return
        updates = _deck_updates if request.args.get("slides") == "1" else _live_updates
        previous = None
        while websocket.connected:
            with changed:
                changed.wait_for(lambda sent=previous: deck is not sent or not websocket.connected, timeout=1)
                current = deck
            if current is previous or not websocket.connected:
                continue
            for update in updates(previous, current):
                websocket.send(json.dumps(update, separators=(",", ":"), ensure_ascii=False))
            previous = current
    except ConnectionClosed:
        return
    finally:
        viewer_slots.release()
