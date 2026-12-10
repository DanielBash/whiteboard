from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
from time import monotonic

import numpy as np

from ..canvas import geom
from ..canvas.items import Stroke
from ..canvas.qt import (
    QColor,
    QImage,
    QObject,
    QPainter,
    QPainterPath,
    QPointF,
    QRectF,
    Qt,
    QtCore,
    QtGui,
    QTimer,
    QTransform,
    QtWidgets,
)
from .brush_lettering import brush_lettering, supports_lettering
from .handwriting_notation import looks_formula


def _outline(stroke):
    if len(stroke.points) == 1:
        path = QPainterPath()
        path.addEllipse(QPointF(*stroke.points[0]), stroke.width / 2, stroke.width / 2)
        return path
    stroker = QtGui.QPainterPathStroker()
    stroker.setWidth(stroke.width)
    stroker.setCapStyle(Qt.PenCapStyle.RoundCap)
    stroker.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return stroker.createStroke(stroke.path())


def _is_polygon(stroke, bounds):
    short_side = min(bounds.width(), bounds.height())
    if len(stroke.points) < 4 or short_side < 5 * stroke.width:
        return False
    if math.dist(stroke.points[0], stroke.points[-1]) > max(stroke.width, 0.1 * short_side):
        return False
    return len(geom.rdp(stroke.points, 0.065 * short_side)) in (4, 5)


def _stroke_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())


def _is_straight(pts: np.ndarray, width: float) -> bool:
    if len(pts) < 2:
        return False
    chord_vec = pts[-1] - pts[0]
    chord = float(np.hypot(*chord_vec))
    if chord <= 1e-6:
        return False
    dev = np.abs(chord_vec[0] * (pts[:, 1] - pts[0, 1]) - chord_vec[1] * (pts[:, 0] - pts[0, 0])) / chord
    return float(dev.max()) <= max(width * 0.85, 0.08 * chord) and _stroke_length(pts) <= 1.2 * chord


def _end_tangent(pts: np.ndarray, length: float, from_start: bool) -> np.ndarray | None:
    ordered = pts if from_start else pts[::-1]
    target = min(length * 0.25, 30.0)
    dist = 0.0
    end_pt = ordered[0]
    for a, b in zip(ordered[:-1], ordered[1:]):
        dist += float(np.hypot(*(b - a)))
        end_pt = b
        if dist >= target:
            break
    vec = ordered[0] - end_pt
    norm = float(np.hypot(*vec))
    return vec / norm if norm > 1e-6 else None


def _is_chevron_head(head: np.ndarray, tip: np.ndarray, out_dir: np.ndarray, shaft_len: float, tol_w: float) -> bool:
    head_len = _stroke_length(head)
    if head_len <= 1e-6 or len(head) < 3:
        return False
    simp = geom.rdp(head, max(tol_w * 0.6, 0.04 * head_len))
    if len(simp) == 3:
        p0, apex, p2 = simp[0], simp[1], simp[2]
    else:
        idx = int(np.argmin(np.hypot(head[:, 0] - tip[0], head[:, 1] - tip[1])))
        if not 0 < idx < len(head) - 1:
            return False
        p0, apex, p2 = head[0], head[idx], head[-1]
    if float(np.hypot(*(apex - tip))) > max(tol_w * 4.0, 0.35 * shaft_len):
        return False
    return _valid_barbs(p0 - apex, p2 - apex, -out_dir, shaft_len)


def _valid_barbs(v1: np.ndarray, v2: np.ndarray, back: np.ndarray, shaft_len: float) -> bool:
    l1, l2 = float(np.hypot(*v1)), float(np.hypot(*v2))
    hi, lo = max(l1, l2), min(l1, l2)
    if hi < 0.06 * shaft_len or hi > 0.65 * shaft_len or lo < 0.3 * hi:
        return False
    u1, u2 = v1 / l1, v2 / l2
    if float(u1 @ back) <= -0.25 or float(u2 @ back) <= -0.25:
        return False
    if not -0.65 <= float(u1 @ u2) <= 0.91:
        return False
    bis = u1 + u2
    bis_norm = float(np.hypot(*bis))
    return bis_norm > 1e-6 and float((bis / bis_norm) @ back) > 0.45


def _is_single_stroke_arrow(pts: np.ndarray, width: float) -> bool:
    length = _stroke_length(pts)
    if length < max(width * 4.0, 15.0):
        return False
    simp = geom.rdp(pts, max(width * 0.8, 0.03 * length))
    if len(simp) not in (3, 4, 5):
        return False
    segs = np.diff(simp, axis=0)
    lens = np.hypot(segs[:, 0], segs[:, 1])
    idx = int(np.argmax(lens))
    shaft_len = float(lens[idx])
    if shaft_len < 0.45 * length or idx not in (0, len(segs) - 1):
        return False
    if idx == 0:
        tip = simp[1]
        back = -segs[0] / shaft_len
        barb_verts = simp[2:]
    else:
        tip = simp[-2]
        back = segs[-1] / shaft_len
        barb_verts = simp[:-2]
    if any(float(np.hypot(*(v - tip))) > 0.55 * shaft_len for v in barb_verts):
        return False
    if idx == 0:
        barbs = [simp[k + 1] - simp[k] for k in range(1, len(simp) - 1) if k == 1 or np.hypot(*(simp[k] - tip)) <= 0.2 * shaft_len]
    else:
        barbs = [simp[k] - simp[k + 1] for k in range(len(simp) - 2) if k == len(simp) - 3 or np.hypot(*(simp[k + 1] - tip)) <= 0.2 * shaft_len]
    return bool(barbs) and all(
        0.06 * shaft_len <= float(np.hypot(*b)) <= 0.55 * shaft_len
        and float((b / np.hypot(*b)) @ back) > 0.2
        for b in barbs
    )


def _is_non_text_shape(strokes: list[Stroke]) -> bool:
    if not strokes or len(strokes) > 3:
        return False
    arrays = [np.asarray(s.points, dtype=float) for s in strokes]
    widths = [s.width for s in strokes]
    tol_w = max(widths)
    if len(arrays) == 1:
        pts = arrays[0]
        return _is_straight(pts, widths[0]) or _is_single_stroke_arrow(pts, widths[0])
    if len(arrays) == 2 and all(_is_straight(a, w) for a, w in zip(arrays, widths)):
        return True

    shaft_idx = max(range(len(arrays)), key=lambda i: _stroke_length(arrays[i]))
    shaft = arrays[shaft_idx]
    shaft_len = _stroke_length(shaft)
    if shaft_len < max(tol_w * 4.0, 15.0) or len(shaft) < 2:
        return False
    if float(np.hypot(*(shaft[-1] - shaft[0]))) < 0.45 * shaft_len:
        return False
    others = [arrays[i] for i in range(len(arrays)) if i != shaft_idx]
    ends = [
        (shaft[0], _end_tangent(shaft, shaft_len, True)),
        (shaft[-1], _end_tangent(shaft, shaft_len, False)),
    ]
    if len(others) == 1:
        return any(
            tan is not None and _is_chevron_head(others[0], tip, tan, shaft_len, tol_w)
            for tip, tan in ends
        )
    # 2 separate barb strokes meeting at one tip, or double-headed arrow (1 chevron at each end)
    if all(
        any(tan is not None and _is_chevron_head(head, tip, tan, shaft_len, tol_w) for tip, tan in ends)
        for head in others
    ):
        return True
    near_tol = max(tol_w * 4.0, 0.35 * shaft_len)
    if all(_is_straight(b, tol_w * 1.5) for b in others):
        b1, b2 = others
        e1 = (b1[0], b1[-1])
        e2 = (b2[0], b2[-1])
        i1, i2 = min(
            ((a, b) for a in (0, 1) for b in (0, 1)),
            key=lambda pair: float(np.hypot(*(e1[pair[0]] - e2[pair[1]]))),
        )
        ea, eb = e1[i1], e2[i2]
        if float(np.hypot(*(ea - eb))) <= max(tol_w * 3.5, 0.25 * shaft_len):
            apex = 0.5 * (ea + eb)
            v1, v2 = e1[1 - i1] - ea, e2[1 - i2] - eb
            for tip, tan in ends:
                if tan is not None and float(np.hypot(*(apex - tip))) <= near_tol:
                    if _valid_barbs(v1, v2, -tan, shaft_len):
                        return True
    return False


@dataclass(eq=False)
class _InkGroup:
    strokes: list[Stroke]
    bounds: QRectF
    ended: float
    scanned: bool = False

    def accepts(self, stroke, bounds, began, zoom):
        if began - self.ended > 2.5 or len(self.strokes) >= 128:
            return False
        first = self.strokes[0]
        if (stroke.layer, stroke.color, stroke.opacity) != (first.layer, first.color, first.opacity):
            return False
        old = self.bounds
        gap_x = max(0, old.left() - bounds.right(), bounds.left() - old.right())
        gap_y = max(0, old.top() - bounds.bottom(), bounds.top() - old.bottom())
        row_height = max(old.height(), bounds.height())
        allowed_gap = min(150, max(18, 1.1 * row_height * zoom))
        y_offset = bounds.center().y() - old.center().y()
        last_x = self.strokes[-1].bounds().center().x()
        wrapped = (
            old.width() > 1.4 * old.height()
            and bounds.center().x() < old.center().x()
            and last_x - bounds.center().x() > 0.5 * old.width()
            and y_offset > 0.43 * old.height()
            and not self._touches(stroke, bounds, zoom)
        )
        last_bounds = self.strokes[-1].bounds()
        continuing_slope = (
            gap_x > 0
            and gap_y <= gap_x * 1.5 + 4 / zoom
            and abs(bounds.center().y() - last_bounds.center().y())
            <= 1.25 * max(bounds.height(), last_bounds.height(), 12 / zoom)
        )
        separate_row = not continuing_slope and (
            gap_y > max(6 / zoom, 0.3 * row_height)
            or (
                old.width() > old.height()
                and bounds.width() > bounds.height()
                and abs(y_offset) > 0.75 * row_height
            )
        )
        return math.hypot(gap_x, gap_y) * zoom <= allowed_gap and not (separate_row or wrapped)

    def _touches(self, stroke, bounds, zoom):
        radius = max(3 / zoom, stroke.width)
        nearby = bounds.adjusted(-radius, -radius, radius, radius)
        ends = (stroke.points[0], stroke.points[-1])
        return any(
            math.dist(end, point) <= radius
            for other in self.strokes if nearby.intersects(other.bounds())
            for point in other.points
            for end in ends
        )


@dataclass
class _Crop:
    shapes: dict[Stroke, QPainterPath]
    bounds: QRectF
    scale: float

    def png(self):
        bounds, scale = self.bounds, self.scale
        image = QImage(math.ceil(bounds.width() * scale), math.ceil(bounds.height() * scale), QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.white)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(scale, scale)
        painter.translate(-bounds.left(), -bounds.top())
        for shape in self.shapes.values():
            painter.fillPath(shape, QColor("black"))
        painter.end()
        data = QtCore.QByteArray()
        buffer = QtCore.QBuffer(data)
        buffer.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
        image.save(buffer, "PNG")
        buffer.close()
        return bytes(data)

    def lettering(self, text, angle):
        to_local = QTransform().rotate(-angle)
        ink_bounds = QRectF()
        for shape in self.shapes.values():
            ink_bounds = ink_bounds.united(to_local.map(shape).boundingRect())
        center = QTransform().rotate(angle).map(ink_bounds.center())
        return brush_lettering(text, center, angle, ink_bounds.width(), ink_bounds.height(), next(iter(self.shapes)))


class Handwriting(QObject):
    def __init__(self, brush):
        super().__init__(brush.canvas)
        self.brush = brush
        self.canvas = brush.canvas
        self._groups = []
        self._jobs = {}
        self._engines = {}
        self._review = None
        self._results = SimpleQueue()
        cache = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.StandardLocation.GenericCacheLocation)
        self._model_dir = Path(cache) / "whiteboard" / "rapidocr"

        self._pause = QTimer(self)
        self._pause.setSingleShot(True)
        self._pause.timeout.connect(self._scan)
        self._poll = QTimer(self)
        self._poll.setInterval(40)
        self._poll.timeout.connect(self._finish)
        self._busy = QtWidgets.QLabel("Распознавание почерка…", self.canvas)
        self._busy.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._busy.setAutoFillBackground(True)
        self._busy.setMargin(6)
        self._busy.adjustSize()
        self._busy.move(12, 12)
        self._busy.hide()
        self._busy_delay = QTimer(self)
        self._busy_delay.setSingleShot(True)
        self._busy_delay.setInterval(2000)
        self._busy_delay.timeout.connect(self._busy.show)

        self._review_panel = QtWidgets.QFrame(self.canvas)
        self._review_panel.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self._review_panel.setAutoFillBackground(True)
        self._review_panel.hide()
        layout = QtWidgets.QVBoxLayout(self._review_panel)
        self._review_text = QtWidgets.QComboBox(self._review_panel)
        self._review_text.setEditable(True)
        self._review_text.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self._review_text.setMinimumContentsLength(20)
        self._review_text.setAccessibleName("Распознанный текст")
        self._review_text.currentTextChanged.connect(self._review_changed)
        self._review_text.lineEdit().returnPressed.connect(self._apply_review)
        layout.addWidget(self._review_text)
        actions = QtWidgets.QHBoxLayout()
        self._apply = QtWidgets.QPushButton("Заменить")
        self._apply.clicked.connect(self._apply_review)
        copy = QtWidgets.QPushButton("Копировать")
        copy.clicked.connect(self._copy_review)
        keep = QtWidgets.QPushButton("Оставить штрихи")
        keep.clicked.connect(self._keep_review)
        for button in (self._apply, copy, keep):
            actions.addWidget(button)
        layout.addLayout(actions)
        self.canvas.installEventFilter(self)
        self.canvas.reset.connect(self.reset)
        self.canvas.itemRemoved.connect(self._item_changed)
        self.canvas.itemChanged.connect(self._item_changed)
        self.canvas.aboutToChange.connect(self._items_changing)

    def pen_down(self):
        self._pause.stop()

    def reset(self):
        self._groups.clear()
        self._close_review()
        self.pen_down()
        self._busy_delay.stop()
        self._busy.hide()

    def _item_changed(self, item, *_):
        self._items_changing((item,))

    def _items_changing(self, items):
        self._groups = [group for group in self._groups if not any(item in group.strokes for item in items)]
        if self._review and self._review[0] not in self._groups:
            self._close_review()
            if self._groups and not self.brush.active() and not self._pause.isActive():
                self._pause.start(0)

    def append(self, stroke, began):
        bounds = stroke.bounds()
        if not _is_polygon(stroke, bounds):
            ended = monotonic()
            if self._groups and self._groups[-1].accepts(stroke, bounds, began, self.canvas.zoom):
                group = self._groups[-1]
                if self._review and self._review[0] is group:
                    self._close_review()
                group.strokes.append(stroke)
                group.bounds = group.bounds.united(bounds)
                group.ended = ended
                group.scanned = False
            else:
                self._groups.append(_InkGroup([stroke], bounds, ended))
        self.schedule()

    def schedule(self):
        if self._groups:
            self._pause.start(2500 if self.brush.handwriting == "upscaled" else 850)
            self._scan()

    def _ready(self):
        return (self.canvas.tool is self.brush and self.brush.handwriting != "off"
                and not self.brush.active() and not self.canvas.timeline.playing)

    def _editable(self, strokes):
        return all(self.canvas.find(stroke.id) is stroke and self.canvas.editable(stroke) for stroke in strokes)

    def _crop(self, group):
        zoom = self.canvas.zoom
        bounds = group.bounds
        if max(bounds.width(), bounds.height()) * zoom < 10 or all(len(s.points) < 2 for s in group.strokes):
            return None
        margin = 4 / zoom
        bounds = bounds.adjusted(-margin, -margin, margin, margin)
        longest = max(bounds.width(), bounds.height())
        shortest = max(1.0, min(bounds.width(), bounds.height()))
        scale = min(960 / longest, max(2 * zoom, 100 / shortest))
        return _Crop({stroke: _outline(stroke) for stroke in group.strokes}, bounds, scale)

    def _scan(self):
        long = self.brush.handwriting == "upscaled"
        if not self._groups or long in self._jobs or self._review is not None or not self._ready():
            return
        self._groups[:-1] = [group for group in self._groups[:-1] if not group.scanned]
        ready = self._groups[:-1] if self._pause.isActive() else self._groups
        for group in ready:
            if group.scanned:
                continue
            group.scanned = True
            if _is_non_text_shape(group.strokes):
                continue
            if self._editable(group.strokes) and (crop := self._crop(group)):
                self._jobs[long] = group, crop
                strokes = tuple(
                    {"points": [{"x": x, "y": y, "t_ms": t * 1000.0} for (x, y), t in zip(stroke.points, stroke.times)]}
                    if len(stroke.times) == len(stroke.points) and stroke.times[-1] > stroke.times[0]
                    else tuple(stroke.points)
                    for stroke in group.strokes
                )
                Thread(target=self._recognize, daemon=True, args=(
                    crop.png(), strokes, self.brush.handwriting_language, long,
                )).start()
                self._poll.start()
                self._busy_delay.start()
                return

    def _recognize(self, image, strokes, language, long):
        try:
            from .handwriting_modes import HandwritingModes

            if long not in self._engines:
                self._engines[long] = HandwritingModes(self._model_dir)
            engine = self._engines[long]
            if long:
                options, angle = engine.long(image, language, strokes=strokes)
            else:
                text, angle = engine.fast(image, language, strokes=strokes)
                options = (text,) if text else ()
            self._results.put((long, options, angle, ""))
        except ImportError:
            self._results.put((long, (), 0, "Для распознавания установите зависимости из requirements.txt."))
        except Exception:
            logging.getLogger(__name__).exception("Handwriting recognition failed")
            self._results.put((
                long, (), 0,
                "Не удалось распознать почерк. Проверьте подключение к интернету или локальные модели.",
            ))

    def _finish(self):
        if self.brush.active():
            return
        try:
            long, options, angle, error = self._results.get_nowait()
        except Empty:
            return
        group, crop = self._jobs.pop(long)
        if not self._jobs:
            self._poll.stop()
        if long == (self.brush.handwriting == "upscaled"):
            self._busy_delay.stop()
            self._busy.hide()
        if self._current(group, crop):
            if error:
                QtWidgets.QToolTip.showText(self.canvas.mapToGlobal(self.canvas.rect().topLeft()), error, self.canvas)
            elif options and long:
                self._show_review(group, crop, angle, options)
            elif options:
                self._replace(group, crop, options[0], angle)
        self._scan()

    def _current(self, group, crop):
        return (group in self._groups and group.scanned and tuple(group.strokes) == tuple(crop.shapes)
                and self._ready() and self._editable(group.strokes))

    def _replace(self, group, crop, text, angle, *, min_alpha=2):
        if (
            looks_formula(text)
            or sum(ch.isalpha() for ch in text) < min_alpha
            or not (lettering := crop.lettering(text, angle))
        ):
            return
        self._groups.remove(group)
        first, *rest = group.strokes
        with self.canvas.batch():
            self.canvas.replace(first, lettering)
            self.canvas.remove(*rest)

    def _show_review(self, group, crop, angle, options):
        self._review = group, crop, angle
        self._review_text.clear()
        self._review_text.addItems(options)
        self._review_changed(self._review_text.currentText())
        self._review_panel.adjustSize()
        self._place_review()
        self._review_panel.show()

    def _place_review(self):
        self._review_panel.move(12, max(0, self.canvas.height() - self._review_panel.height() - 12))

    def eventFilter(self, watched, event):
        if watched is self.canvas and event.type() == QtCore.QEvent.Type.Resize:
            self._place_review()
        return super().eventFilter(watched, event)

    def _review_changed(self, text):
        self._apply.setEnabled(supports_lettering(text.strip()) and not looks_formula(text))

    def _close_review(self):
        self._review = None
        self._review_panel.hide()

    def _apply_review(self):
        if not self._review or not self._apply.isEnabled():
            return
        group, crop, angle = self._review
        text = self._review_text.currentText().strip()
        if self._current(group, crop):
            self._close_review()
            self._replace(group, crop, text, angle, min_alpha=1)
            self._scan()

    def _copy_review(self):
        QtWidgets.QApplication.clipboard().setText(self._review_text.currentText())

    def _keep_review(self):
        if self._review:
            self._close_review()
            self._scan()
