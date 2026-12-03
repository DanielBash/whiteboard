from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
from time import monotonic

from ..canvas import geom
from ..canvas.items import Stroke
from ..canvas.qt import (
    QColor, QImage, QObject, QPainter, QPainterPath, QPointF, QPolygonF, QRectF,
    QTimer, QTransform, Qt, QtCore, QtGui, QtWidgets,
)
from .brush_lettering import brush_lettering


def _english_engine(model_dir, mode):
    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

    return RapidOCR(params={
        "Global.model_root_dir": str(model_dir),
        "Global.use_cls": False,
        "Global.log_level": "error",
        "EngineConfig.onnxruntime.intra_op_num_threads": 2,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        "Det.ocr_version": OCRVersion.PPOCRV5,
        "Det.model_type": ModelType.MOBILE,
        "Det.limit_type": "max" if mode == "fast" else "min",
        "Det.limit_side_len": 640 if mode == "fast" else 512,
        "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Rec.model_type": ModelType.MOBILE,
        "Rec.lang_type": LangRec.EN,
    })


def _recognize(results, engines, mode, language, images, model_dir):
    try:
        if language == "ru":
            from .cyrillic_ocr import CyrillicOCR

            if "ru" not in engines:
                engines["ru"] = CyrillicOCR(model_dir / "metrika-cyrillic")
            detections = [engines["ru"].recognize(image, mode == "upscaled") for image in images]
        else:
            if mode not in engines:
                engines[mode] = _english_engine(model_dir, mode)
            detections = []
            for image in images:
                output = engines[mode](image, text_score=0.83)
                lines = []
                if output.boxes is not None:
                    for text, box in zip(output.txts, output.boxes):
                        if sum(char.isalpha() for char in text) >= 3:
                            lines.append((text.strip(), box.tolist()))
                detections.append(lines)
        results.put((detections, ""))
    except ImportError:
        results.put(([], "Для распознавания установите зависимости из requirements.txt."))
    except Exception:
        logging.getLogger(__name__).exception("Handwriting recognition failed")
        results.put(([], "Не удалось распознать почерк. При первом запуске нужна загрузка модели."))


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


@dataclass
class _InkGroup:
    strokes: list[Stroke]
    bounds: QRectF
    ended: float

    def accepts(self, stroke, bounds, began, zoom):
        if began - self.ended > 2.5 or len(self.strokes) >= 64:
            return False
        first = self.strokes[0]
        if (stroke.layer, stroke.color, stroke.opacity) != (first.layer, first.color, first.opacity):
            return False
        old = self.bounds
        gap_x = max(0, old.left() - bounds.right(), bounds.left() - old.right())
        gap_y = max(0, old.top() - bounds.bottom(), bounds.top() - old.bottom())
        allowed_gap = min(150, max(48, 1.6 * min(old.width(), old.height()) * zoom))
        separate_row = (
            old.width() > old.height() and bounds.width() > bounds.height()
            and abs(old.center().y() - bounds.center().y()) > 0.66 * max(old.height(), bounds.height())
        )
        return math.hypot(gap_x, gap_y) * zoom <= allowed_gap and not separate_row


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


def _replacements(detections, crop, whole_group=False):
    used = set()
    padding = QtGui.QPainterPathStroker()
    padding.setWidth(8 / crop.scale)
    for text, box in detections:
        a, b, c, d = [crop.bounds.topLeft() + QPointF(x / crop.scale, y / crop.scale) for x, y in box]
        region = QPainterPath()
        region.addPolygon(QPolygonF([a, b, c, d]))
        region.closeSubpath()
        region = region.united(padding.createStroke(region))
        source = [stroke for stroke, shape in crop.shapes.items() if region.contains(shape)]
        if not source or used.intersection(source):
            continue
        if whole_group and len(source) != len(crop.shapes):
            continue
        if any(region.intersects(shape) for stroke, shape in crop.shapes.items() if stroke not in source):
            continue
        horizontal, vertical = (b - a + c - d) / 2, (d - a + c - b) / 2
        width, height = math.hypot(horizontal.x(), horizontal.y()), math.hypot(vertical.x(), vertical.y())
        if min(width, height) <= 0:
            continue
        if height >= 1.5 * width:  # RapidOCR turns a tall crop 90° counterclockwise before reading it.
            horizontal = vertical
        angle = math.degrees(math.atan2(horizontal.y(), horizontal.x()))
        to_local = QTransform().rotate(-angle)
        ink_bounds = QRectF()
        for stroke in source:
            ink_bounds = ink_bounds.united(to_local.map(crop.shapes[stroke]).boundingRect())
        center = QTransform().rotate(angle).map(ink_bounds.center())
        new = brush_lettering(text, center, angle, ink_bounds.width(), ink_bounds.height(), source[0])
        if new:
            used.update(source)
            yield source, new


class Handwriting(QObject):
    def __init__(self, brush):
        super().__init__(brush.canvas)
        self.brush = brush
        self.canvas = brush.canvas
        self._groups = []
        self._revision = 0
        self._job = None
        self._waiting = False
        self._engines = {}
        self._results = SimpleQueue()
        cache = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.StandardLocation.GenericCacheLocation)
        self._model_dir = Path(cache) / "whiteboard" / "rapidocr"

        self._pause = QTimer(self)
        self._pause.setSingleShot(True)
        self._pause.setInterval(850)
        self._pause.timeout.connect(self._scan)
        self._poll = QTimer(self)
        self._poll.setInterval(40)
        self._poll.timeout.connect(self._finish)
        self.canvas.reset.connect(self.reset)
        self.canvas.itemRemoved.connect(self._item_changed)
        self.canvas.itemChanged.connect(self._item_changed)
        self.canvas.aboutToChange.connect(self._items_changing)

    def pen_down(self):
        self._revision += 1
        self._pause.stop()
        self._waiting = False

    def reset(self):
        self._groups.clear()
        self.pen_down()

    def _item_changed(self, item, *_):
        self._items_changing((item,))

    def _items_changing(self, items):
        if any(item in group.strokes for group in self._groups for item in items):
            self.reset()

    def append(self, stroke, began):
        bounds = stroke.bounds()
        if not _is_polygon(stroke, bounds):
            ended = monotonic()
            if self._groups and self._groups[-1].accepts(stroke, bounds, began, self.canvas.zoom):
                group = self._groups[-1]
                group.strokes.append(stroke)
                group.bounds = group.bounds.united(bounds)
                group.ended = ended
            else:
                self._groups.append(_InkGroup([stroke], bounds, ended))
                del self._groups[:-8]
        self.schedule()

    def schedule(self):
        if self._groups:
            self._pause.start()

    def _usable(self, strokes):
        return (self.canvas.tool is self.brush and self.brush.handwriting != "off"
                and not self.brush.active() and not self.canvas.timeline.playing
                and all(self.canvas.find(stroke.id) is stroke and self.canvas.editable(stroke) for stroke in strokes))

    def _crop(self, group):
        zoom = self.canvas.zoom
        bounds = group.bounds
        if min(bounds.width(), bounds.height()) * zoom < 10:
            return None
        margin = max(16 / zoom, min(bounds.width(), bounds.height()) * 0.2)
        bounds = bounds.adjusted(-margin, -margin, margin, margin)
        if self.brush.handwriting == "upscaled" and self.brush.handwriting_language == "en":
            x = max(0, bounds.height() / 2.5 - bounds.width()) / 2
            y = max(0, bounds.width() / 2.5 - bounds.height()) / 2
            bounds = bounds.adjusted(-x, -y, x, y)
        scale = min(640 / max(bounds.width(), bounds.height()), max(2 * zoom, 160 / min(bounds.width(), bounds.height())))
        return _Crop({stroke: _outline(stroke) for stroke in group.strokes}, bounds, scale)

    def _scan(self):
        if not self._groups or not self._usable(stroke for group in self._groups for stroke in group.strokes):
            return
        if self._job is not None:
            self._waiting = True
            return
        crops = [crop for group in self._groups if (crop := self._crop(group)) is not None]
        if not crops:
            return
        self._job = self._revision, crops
        Thread(target=_recognize, daemon=True, args=(
            self._results, self._engines, self.brush.handwriting, self.brush.handwriting_language,
            [crop.png() for crop in crops], self._model_dir,
        )).start()
        self._poll.start()

    def _finish(self):
        try:
            detections, error = self._results.get_nowait()
        except Empty:
            return
        revision, crops = self._job
        self._job = None
        self._poll.stop()
        if revision == self._revision and self._usable(stroke for crop in crops for stroke in crop.shapes):
            if error:
                QtWidgets.QToolTip.showText(self.canvas.mapToGlobal(self.canvas.rect().topLeft()), error, self.canvas)
            else:
                self._apply(crops, detections)
        if self._waiting:
            self._waiting = False
            self._scan()

    def _apply(self, crops, detections):
        whole_group = self.brush.handwriting_language == "ru"
        updates = [update for crop, lines in zip(crops, detections)
                   for update in _replacements(lines, crop, whole_group)]
        replaced = {stroke for source, _ in updates for stroke in source}
        # Only the last unfinished group can receive more strokes after a recognition pass.
        self._groups = self._groups[-1:]
        if any(stroke in replaced for group in self._groups for stroke in group.strokes):
            self._groups.clear()
        with self.canvas.batch():
            for (first, *rest), lettering in updates:
                self.canvas.replace(first, lettering)
                self.canvas.remove(*rest)
