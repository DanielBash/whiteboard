"""Публикация изменений электронной доски и показ QR-кода."""

import json
import logging
from threading import Condition, Event, Thread

import qrcode
from websockets.exceptions import WebSocketException
from websockets.protocol import State
from websockets.sync.client import connect

from .canvas import Canvas
from .canvas.qt import (
    QColor,
    QEvent,
    QImage,
    Qt,
    QtCore,
    QtGui,
    QTimer,
    QtWidgets,
    Signal,
)
from .config import load_config
from .physics import Sim
from .vector import VectorPainter, matrix

log = logging.getLogger(__name__)


def _delta(previous, current):
    if previous is None:
        return {"reset": True, **current}
    update = {key: current[key] for key in ("viewport", "order") if current[key] != previous[key]}
    for key in ("groups", "assets"):
        before, after = previous[key], current[key]
        changed = {name: value for name, value in after.items() if before.get(name) != value}
        changed.update(dict.fromkeys(before.keys() - after.keys()))
        if changed:
            update[key] = changed
    return update


def _deck_updates(previous, current):
    catalog, scenes = current
    old_catalog, old_scenes = previous if previous is not None else (None, {})
    if catalog != old_catalog:
        yield catalog
    for slide, scene in scenes.items():
        old_scene = old_scenes.get(slide)
        if scene is not old_scene:
            update = _delta(old_scene, scene)
            if update:
                yield {"slide": slide, **update}


class Publisher:
    def __init__(self, config):
        self.config = config
        self._condition = Condition()
        self._stopped = Event()
        self._latest = None
        self._thread = Thread(target=self._run, name="whiteboard-publisher", daemon=True)
        self._thread.start()

    def submit(self, state):
        with self._condition:
            self._latest = state
            self._condition.notify()

    def stop(self):
        self._stopped.set()
        with self._condition:
            self._condition.notify()

    def _run(self):
        retry = 1
        while not self._stopped.is_set():
            try:
                with connect(self.config.publisher_url, open_timeout=5, close_timeout=1, max_size=4096) as websocket:
                    websocket.send(self.config.secret_key)
                    if websocket.recv(timeout=5) != "ready":
                        raise ValueError("Сервер отклонил публикацию")
                    retry = 1
                    self._publish(websocket)
            except (OSError, ValueError, WebSocketException) as error:
                if not self._stopped.is_set():
                    log.warning("Трансляция отключилась (%s), повтор через %d с", type(error).__name__, retry)
            self._stopped.wait(retry)
            retry = min(15, retry * 2)

    def _publish(self, websocket):
        previous = None
        while not self._stopped.is_set() and websocket.state is State.OPEN:
            with self._condition:
                self._condition.wait_for(
                    lambda sent=previous: self._latest is not sent or self._stopped.is_set(), timeout=1
                )
                current = self._latest
            if current is None or current is previous or self._stopped.is_set():
                continue
            for update in _deck_updates(previous, current):
                if self._stopped.is_set():
                    return
                websocket.send(json.dumps(update, separators=(",", ":"), allow_nan=False))
            previous = current


class Scene:
    def __init__(self, canvas):
        self.canvas = canvas
        self.cache = {}
        self.assets = {}
        self.background = None

    def invalidate(self, item):
        self.cache.pop(item, None)

    def capture(self):
        canvas = self.canvas
        zoom = canvas.zoom
        world = canvas.visible_rect()
        groups = {}
        current_cache = {}
        viewport = [max(1, canvas.width()), max(1, canvas.height()), matrix(canvas.view)]
        background_key = viewport, canvas.background.to_dict()
        if self.background is None or self.background[0] != background_key:
            painter = VectorPainter(self.assets, zoom)
            canvas.background.paint(painter, world, zoom)
            self.background = background_key, painter.commands
        groups["background"] = self.background[1]

        items = {}
        for item in canvas.items_in(world):
            if item not in canvas.live:
                items.setdefault(item.layer, []).append(item)

        for layer in canvas.layers:
            if layer.visible:
                for item in items.get(layer.name, ()):
                    self._item(item, zoom, layer.opacity, groups, current_cache)
        visible = {layer.name for layer in canvas.layers if layer.visible}
        for item in canvas.items:
            if item in canvas.live and item.layer in visible:
                self._item(item, zoom, 1, groups, current_cache, cache=False)
        for item in canvas.drafts:
            self._item(item, zoom, 1, groups, current_cache)

        tools = tuple(dict.fromkeys([canvas.tool, *(pointer.tool for pointer in canvas.pointers.values())]))
        for tool in filter(None, tools):
            painter = VectorPainter(self.assets, zoom)
            tool.paint(painter)
            if painter.commands:
                groups[f"tool:{tool.name}"] = painter.commands
        for index, overlay in enumerate(canvas.overlays):
            painter = VectorPainter(self.assets, zoom)
            overlay(painter, canvas)
            if painter.commands:
                groups[f"overlay:{index}"] = painter.commands

        self.cache = current_cache
        assets = {command[1][0] for group in groups.values() for command in group if command[0] == "image"}
        self.assets = {key: self.assets[key] for key in assets}
        return {
            "viewport": viewport,
            "order": list(groups),
            "groups": groups,
            "assets": self.assets.copy(),
        }

    def _item(self, item, zoom, opacity, groups, current_cache, *, cache=True):
        key = (zoom, opacity)
        cached_key, commands = self.cache.get(item, (None, None))
        if not cache or key != cached_key:
            painter = VectorPainter(self.assets, zoom, opacity)
            item.paint(painter, zoom)
            commands = painter.commands
        if cache:
            current_cache[item] = key, commands
        if commands:
            groups[f"item:{item.id}"] = commands


def _qr_pixmap(url):
    qr = qrcode.QRCode(border=4)
    qr.add_data(url)
    modules = qr.get_matrix()
    scale = max(3, round(224 / len(modules)))
    image = QImage(len(modules) * scale, len(modules) * scale, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.white)
    painter = QtGui.QPainter(image)
    black = QColor(Qt.GlobalColor.black)
    for y, row in enumerate(modules):
        for x, dark in enumerate(row):
            if dark:
                painter.fillRect(x * scale, y * scale, scale, scale, black)
    painter.end()
    return QtGui.QPixmap.fromImage(image)


class BoardStream(QtCore.QObject):
    failed = Signal()

    def __init__(self, board):
        canvas = board.canvas
        super().__init__(canvas)
        self.board = board
        self.canvas = canvas
        self.publisher = None
        self.scene = Scene(canvas)
        self.archived = {}
        self.qr = QtWidgets.QLabel(canvas)
        self.qr.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.qr.hide()
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._capture)
        canvas.installEventFilter(self)
        canvas.itemPaintChanged.connect(self.scene.invalidate)
        canvas.itemRemoved.connect(self.scene.invalidate)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.stop)

    def start(self):
        config = load_config()
        self.qr.setPixmap(_qr_pixmap(config.viewer_url))
        self.qr.adjustSize()
        self._position_qr()
        self.timer.setInterval(round(1000 / config.fps))
        self.publisher = Publisher(config)
        self.qr.show()
        self.qr.raise_()
        self.timer.start()

    def stop(self):
        self.qr.hide()
        self.timer.stop()
        if self.publisher is not None:
            self.publisher.stop()
            self.publisher = None
        self.scene.cache.clear()
        self.scene.assets.clear()
        self.scene.background = None
        self.archived.clear()

    def schedule_capture(self):
        if self.publisher is not None and not self.timer.isActive():
            self.timer.start()

    def eventFilter(self, watched, event):
        if watched is self.canvas:
            if event.type() == QEvent.Type.Resize:
                self._position_qr()
            if event.type() == QEvent.Type.Paint:
                self.schedule_capture()
        return False

    def _position_qr(self):
        x = self.canvas.width() - self.qr.width() - 12
        self.qr.move(max(0, x), 12)

    def _capture(self):
        if self.publisher is None:
            return
        try:
            self.publisher.submit(self._capture_deck())
        except Exception:
            log.exception("Не удалось записать команды рисования")
            self.failed.emit()

    def _capture_deck(self):
        board = self.board
        slides = board.page_ids.copy()
        active = slides[board.page]
        scenes = {active: self.scene.capture()}
        archived = {}
        for slide, snapshot in zip(slides, board.pages):
            if slide == active:
                continue
            entry = self.archived.get(slide)
            if entry is None or entry[0] is not snapshot:
                entry = snapshot, self._capture_archive(snapshot)
            archived[slide] = entry
            scenes[slide] = entry[1]
        self.archived = archived
        return {"slides": slides, "active": active}, scenes

    def _capture_archive(self, snapshot):
        canvas = Canvas(self.canvas)
        canvas.hide()
        try:
            canvas.resize(self.canvas.size())
            Sim(canvas)
            if snapshot is not None:
                canvas.restore(snapshot)
            return Scene(canvas).capture()
        finally:
            canvas.deleteLater()
