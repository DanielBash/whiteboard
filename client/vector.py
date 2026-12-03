"""Запись команд рисования Qt для воспроизведения в Canvas."""

import base64

import numpy as np

from .canvas.qt import QColor, QFont, QFontMetricsF, QPainterPath, QPen, QPolygonF, QRectF, Qt, QtCore, QtWidgets, QTransform


_CAPS = {
    Qt.PenCapStyle.FlatCap: "butt",
    Qt.PenCapStyle.RoundCap: "round",
    Qt.PenCapStyle.SquareCap: "square",
}
_JOINS = {
    Qt.PenJoinStyle.BevelJoin: "bevel",
    Qt.PenJoinStyle.RoundJoin: "round",
    Qt.PenJoinStyle.MiterJoin: "miter",
    Qt.PenJoinStyle.SvgMiterJoin: "miter",
}


def matrix(transform):
    if transform.isIdentity():
        return None
    return [round(n, 6) for n in (
        transform.m11(), transform.m12(), transform.m21(), transform.m22(), transform.dx(), transform.dy()
    )]


def _color(color):
    rgb = color.name()
    return rgb if color.alpha() == 255 else f"{rgb}{color.alpha():02x}"


def _pen(pen):
    if pen.style() == Qt.PenStyle.NoPen:
        return None
    return [
        _color(pen.color()), pen.widthF() or 1, pen.isCosmetic(),
        _CAPS[pen.capStyle()], _JOINS[pen.joinStyle()], pen.miterLimit(),
        pen.dashPattern(), pen.dashOffset(),
    ]


def _rect(rect):
    return [round(value, 3) for value in (rect.x(), rect.y(), rect.width(), rect.height())]


def _path_data(path):
    parts = []
    index = 0
    while index < path.elementCount():
        element = path.elementAt(index)
        if element.isCurveTo():
            points = [element, path.elementAt(index + 1), path.elementAt(index + 2)]
            parts.append("C" + " ".join(f"{p.x:.3f} {p.y:.3f}" for p in points))
            index += 3
        else:
            command = "M" if element.isMoveTo() else "L"
            parts.append(f"{command}{element.x:.3f} {element.y:.3f}")
            index += 1
    return "".join(parts)


class VectorPainter:
    vector_output = True

    def __init__(self, assets, zoom, opacity=1):
        self.commands = []
        self.assets = assets
        self.zoom = zoom
        self._pen = QPen()
        self._fill = None
        self._font = QtWidgets.QApplication.font()
        self._opacity = opacity
        self._transform = QTransform()
        self._screen = False
        self._clips = ()
        self._stack = []

    def save(self):
        self._stack.append((
            self._pen, self._fill, self._font, self._opacity, QTransform(self._transform), self._screen, self._clips
        ))

    def restore(self):
        self._pen, self._fill, self._font, self._opacity, self._transform, self._screen, self._clips = self._stack.pop()

    def setPen(self, value):
        self._pen = QPen(value)

    def setBrush(self, value):
        self._fill = None if value == Qt.BrushStyle.NoBrush else _color(value)

    def font(self):
        return QFont(self._font)

    def setFont(self, font):
        self._font = QFont(font)

    def opacity(self):
        return self._opacity

    def setOpacity(self, opacity):
        self._opacity = max(0, min(1, opacity))

    def setTransform(self, transform, combine=False):
        self._transform = transform * self._transform if combine else QTransform(transform)

    def resetTransform(self):
        self._transform = QTransform()
        self._screen = True

    def translate(self, point):
        self._transform.translate(point.x(), point.y())

    def scale(self, x, y):
        self._transform.scale(x, y)

    def setClipRect(self, rect, operation=Qt.ClipOperation.ReplaceClip):
        clip = [_rect(rect), matrix(self._transform), self._screen]
        if operation == Qt.ClipOperation.IntersectClip:
            self._clips += (clip,)
        else:
            self._clips = (clip,)

    def _record(self, kind, geometry, fill=None, stroke=None):
        self.commands.append([
            kind, geometry, fill, stroke, matrix(self._transform), self._screen, round(self._opacity, 4), self._clips
        ])

    def _shape(self, path, fill, stroke):
        if not path.isEmpty() and (fill or stroke):
            rule = "evenodd" if path.fillRule() == Qt.FillRule.OddEvenFill else "nonzero"
            self._record("path", [_path_data(path), rule], fill, stroke)

    def drawPath(self, path):
        self._shape(path, self._fill, _pen(self._pen))

    def fillRect(self, rect, color):
        self._record("rect", _rect(rect), _color(color))

    def drawRect(self, rect):
        self._record("rect", _rect(rect), self._fill, _pen(self._pen))

    def drawEllipse(self, center, rx, ry):
        self._record("ellipse", [center.x(), center.y(), rx, ry], self._fill, _pen(self._pen))

    def drawLine(self, *args):
        line = args[0] if len(args) == 1 else QtCore.QLineF(*args)
        self.drawLines((line,))

    def drawLines(self, lines):
        path = QPainterPath()
        for line in lines:
            path.moveTo(line.p1())
            path.lineTo(line.p2())
        self._shape(path, None, _pen(self._pen))

    def drawPoints(self, points):
        if self._pen.style() == Qt.PenStyle.NoPen:
            return
        scale = (1 if self._screen else self.zoom) * abs(self._transform.determinant()) ** 0.5
        radius = (self._pen.widthF() or 1) / (2 * scale if self._pen.isCosmetic() else 2)
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.WindingFill)
        for point in points:
            path.addEllipse(point, radius, radius)
        self._shape(path, _color(self._pen.color()), None)

    def drawPolyline(self, points):
        path = QPainterPath()
        path.addPolygon(_polygon(points))
        self._shape(path, None, _pen(self._pen))

    def drawPolygon(self, points):
        path = QPainterPath()
        path.addPolygon(_polygon(points))
        path.closeSubpath()
        self.drawPath(path)

    def drawText(self, *args):
        metrics = QFontMetricsF(self._font)
        path = QPainterPath()
        if len(args) == 2:
            point, text = args
            path.addText(point, self._font, text)
        else:
            rect, flags, text = args
            flags = Qt.AlignmentFlag(flags)
            for index, line in enumerate(text.split("\n")):
                width = metrics.horizontalAdvance(line)
                x = rect.x()
                if flags & Qt.AlignmentFlag.AlignHCenter:
                    x += (rect.width() - width) / 2
                elif flags & Qt.AlignmentFlag.AlignRight:
                    x += rect.width() - width
                y = rect.y() + metrics.ascent() + index * metrics.lineSpacing()
                path.addText(QtCore.QPointF(x, y), self._font, line)
        self._shape(path, _color(self._pen.color()), None)

    def drawMask(self, rect, mask, color):
        height, width = mask.shape
        dx, dy = rect.width() / width, rect.height() / height
        segments = np.diff(mask, axis=1, prepend=False, append=False)
        path = QPainterPath()
        for row, changes in enumerate(segments):
            runs = np.flatnonzero(changes).reshape(-1, 2)
            for start, end in runs:
                path.addRect(rect.x() + start * dx, rect.y() + row * dy, (end - start) * dx, dy)
        self._shape(path, _color(color), None)

    def drawImage(self, rect, image):
        if image.isNull():
            return
        key = f"image:{image.cacheKey()}"
        if key not in self.assets:
            maximum = 960
            if max(image.width(), image.height()) > maximum:
                image = image.scaled(
                    maximum, maximum, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
            buffer = QtCore.QBuffer()
            buffer.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
            image.save(buffer, "PNG")
            self.assets[key] = base64.b64encode(bytes(buffer.data())).decode("ascii")
        self._record("image", [key, _rect(QRectF(rect))])


def _polygon(points):
    return points if isinstance(points, QPolygonF) else QPolygonF(points)
