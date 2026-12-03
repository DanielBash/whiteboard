from __future__ import annotations

import math
from functools import lru_cache

from .qt import QColor, Qt, QtCore, QtGui, QtWidgets
from .settings import Bool, Bound, Choice, Color, Float, Int, Str

W = QtWidgets
COLORS = (("Чернила", "#1e1e1e"), ("Красный", "#c74440"), ("Синий", "#2d70b3"),
          ("Зелёный", "#277849"), ("Фиолетовый", "#7650a5"), ("Жёлтый", "#dba626"))


class ColorWheel(W.QWidget):
    changed = QtCore.Signal(QColor) if hasattr(QtCore, "Signal") else QtCore.pyqtSignal(QColor)

    def __init__(self, color, parent=None, *, diameter=220):
        super().__init__(parent)
        self.color = QColor(color)
        self.setFixedSize(diameter, diameter)
        self.setAccessibleName("Цветовой круг")
        self.image = self._image()

    @staticmethod
    @lru_cache(maxsize=1)
    def _image():
        image = QtGui.QImage(220, 220, QtGui.QImage.Format.Format_ARGB32)
        image.fill(Qt.GlobalColor.transparent)
        for y in range(220):
            for x in range(220):
                dx, dy = (x - 109.5) / 108, (y - 109.5) / 108
                saturation = math.hypot(dx, dy)
                if saturation <= 1:
                    hue = (math.atan2(-dy, dx) / (2 * math.pi)) % 1
                    image.setPixelColor(x, y, QColor.fromHsvF(hue, saturation, 1))
        return image

    def set_color(self, color):
        self.color = QColor(color)
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
        scale = self.width() / self.image.width()
        painter.scale(scale, scale)
        painter.drawImage(0, 0, self.image)
        hue, saturation, _, _ = self.color.getHsvF()
        angle = max(0, hue) * 2 * math.pi
        x = 109.5 + math.cos(angle) * saturation * 108
        y = 109.5 - math.sin(angle) * saturation * 108
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setPen(QtGui.QPen(Qt.GlobalColor.white, 3))
        painter.drawEllipse(QtCore.QPointF(x, y), 6, 6)
        painter.setPen(QtGui.QPen(Qt.GlobalColor.black, 1))
        painter.drawEllipse(QtCore.QPointF(x, y), 8, 8)

    def _select(self, position):
        position *= self.image.width() / self.width()
        dx, dy = (position.x() - 109.5) / 108, (position.y() - 109.5) / 108
        hue = (math.atan2(-dy, dx) / (2 * math.pi)) % 1
        saturation = min(1.0, math.hypot(dx, dy))
        self.color = QColor.fromHsvF(hue, saturation, self.color.valueF() or 1.0, self.color.alphaF())
        self.update()
        self.changed.emit(QColor(self.color))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self._select(event.position())

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._select(event.position())


class _SettingsSlider(W.QSlider):
    def __init__(self, parent):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setMinimumHeight(44)
        self._grab_offset = 0

    def _handle(self):
        option = W.QStyleOptionSlider()
        self.initStyleOption(option)
        style = self.style()
        handle = style.subControlRect(
            W.QStyle.ComplexControl.CC_Slider, option, W.QStyle.SubControl.SC_SliderHandle, self
        )
        groove = style.subControlRect(
            W.QStyle.ComplexControl.CC_Slider, option, W.QStyle.SubControl.SC_SliderGroove, self
        )
        return handle, groove, option.upsideDown

    def _seek(self, x, handle, groove, upside_down):
        position = x - self._grab_offset - groove.x() - handle.width() // 2
        span = groove.width() - handle.width()
        self.setSliderPosition(W.QStyle.sliderValueFromPosition(
            self.minimum(), self.maximum(), position, span, upside_down
        ))

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        position = event.position().toPoint()
        handle, groove, upside_down = self._handle()
        self._grab_offset = 0
        self.setSliderDown(True)
        if handle.contains(position):
            self._grab_offset = position.x() - handle.x() - handle.width() // 2
        else:
            self._seek(position.x(), handle, groove, upside_down)
        event.accept()

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            self._seek(round(event.position().x()), *self._handle())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.isSliderDown():
            self.setSliderDown(False)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        event.ignore()


class _ChoiceRow(W.QRadioButton):
    def hitButton(self, pos):
        return self.rect().contains(pos)


class _CheckRow(W.QCheckBox):
    def hitButton(self, pos):
        return self.rect().contains(pos)


def _guard():
    busy = [False]

    def run(fn, *a):
        if not busy[0]:
            busy[0] = True
            try:
                fn(*a)
            finally:
                busy[0] = False

    return run


class _ColorPicker(W.QFrame):
    def __init__(self, anchor, bound):
        window = anchor.window()
        super().__init__(window)
        self.anchor = anchor
        self.bound = bound
        self._content = (window.centralWidget() if isinstance(window, W.QMainWindow) else None) or window
        self.setObjectName("colorPicker")
        self.setAccessibleName("Выбор цвета")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet("""
            QFrame#colorPicker {
                background: #f4f6f5; border: 1px solid #879d93; border-radius: 10px;
            }
            QLabel { color: #233531; }
            QPushButton {
                color: #233531; background: #e8eeeb; border: 1px solid #aebfb7; border-radius: 7px;
                font-size: 23px;
            }
            QPushButton:focus, QPushButton:pressed { border-color: #367667; }
        """)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(4)

        header = W.QHBoxLayout()
        self.preview = W.QFrame(self)
        self.preview.setAccessibleName("Текущий цвет")
        header.addWidget(self.preview, 1)
        close = W.QPushButton("×", self)
        close.setFixedSize(44, 44)
        close.setAccessibleName("Закрыть выбор цвета")
        close.setToolTip("Закрыть выбор цвета")
        close.clicked.connect(self.close)
        header.addWidget(close)
        layout.addLayout(header)

        self.wheel = ColorWheel(bound.value, self, diameter=184)
        self.wheel.changed.connect(self._select_color)
        layout.addWidget(self.wheel, alignment=Qt.AlignmentFlag.AlignHCenter)
        self.brightness = self._slider(layout, "Яркость", self._change_brightness)
        self.alpha = self._slider(layout, "Непрозрачность цвета", self._change_alpha)
        self._refresh(bound.value)
        unbind = bound.connect(self._refresh)
        self.destroyed.connect(lambda *_: unbind())
        anchor.destroyed.connect(self.close)
        escape = QtGui.QShortcut(QtGui.QKeySequence(Qt.Key.Key_Escape), self)
        escape.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        escape.activated.connect(self.close)
        W.QApplication.instance().installEventFilter(self)

    def _slider(self, layout, title, change):
        slider = _SettingsSlider(self)
        slider.setAccessibleName(title)
        slider.setRange(0, 255)
        slider.valueChanged.connect(change)
        layout.addWidget(W.QLabel(title, self))
        layout.addWidget(slider)
        return slider

    def _refresh(self, value):
        color = QColor(value)
        self.wheel.set_color(color)
        self.preview.setStyleSheet(
            f"background: rgba({color.red()}, {color.green()}, {color.blue()}, {color.alpha()});"
            "border: 1px solid #aebfb7; border-radius: 7px;"
        )
        for slider, component in ((self.brightness, color.value()), (self.alpha, color.alpha())):
            with QtCore.QSignalBlocker(slider):
                slider.setValue(component)

    def _select_color(self, color):
        self.bound.value = color

    def _change_brightness(self, value):
        color = QColor(self.bound.value)
        hue, saturation, _, alpha = color.getHsv()
        color.setHsv(max(0, hue), saturation, value, alpha)
        self.bound.value = color

    def _change_alpha(self, value):
        color = QColor(self.bound.value)
        color.setAlpha(value)
        self.bound.value = color

    def place(self):
        window = self.parentWidget()
        content = self._content
        area = QtCore.QRect(content.mapTo(window, QtCore.QPoint()), content.size()).adjusted(8, 8, -8, -8)
        controls_height = self.sizeHint().height() - self.wheel.height()
        if area.height() < controls_height + 120:
            area = window.rect().adjusted(8, 8, -8, -8)
        diameter = min(184, max(120, area.height() - controls_height))
        self.wheel.setFixedSize(diameter, diameter)
        self.resize(min(286, area.width()), controls_height + diameter)

        pos = self.anchor.mapTo(window, QtCore.QPoint(0, 0))
        edge = self.anchor
        ancestor = self.anchor.parentWidget()
        while ancestor is not None and ancestor is not window:
            if isinstance(ancestor, W.QScrollArea):
                edge = ancestor
                break
            ancestor = ancestor.parentWidget()
        x = edge.mapTo(window, QtCore.QPoint(edge.width(), 0)).x() + 10
        if x + self.width() > area.right():
            x = pos.x() - self.width() - 8
        self.move(
            max(area.left(), min(x, area.right() + 1 - self.width())),
            max(area.top(), min(pos.y(), area.bottom() + 1 - self.height())),
        )

    def eventFilter(self, watched, event):
        kind = event.type()
        if watched is self.anchor and kind == QtCore.QEvent.Type.Hide:
            self.close()
        elif watched is self._content and kind == QtCore.QEvent.Type.Resize:
            self.place()
        elif (
            kind in (QtCore.QEvent.Type.MouseButtonPress, QtCore.QEvent.Type.TabletPress,
                     QtCore.QEvent.Type.TouchBegin, QtCore.QEvent.Type.Wheel)
            and isinstance(watched, W.QWidget) and watched not in (self, self.anchor)
            and not self.isAncestorOf(watched)
        ):
            self.close()
        return False

    def closeEvent(self, event):
        W.QApplication.instance().removeEventFilter(self)
        super().closeEvent(event)


def _pick_color(widget, b):
    window = widget.window()
    for picker in window.findChildren(_ColorPicker):
        if picker.isVisible():
            picker.close()
            if picker.anchor is widget:
                return
    picker = _ColorPicker(widget, b)
    picker.place()
    picker.show()
    picker.raise_()
    picker.setFocus(Qt.FocusReason.PopupFocusReason)


def bind(widget, b: Bound):
    s, g = b.spec, _guard()
    if isinstance(widget, W.QAbstractSlider):
        lower, upper = s.meta.get("min"), s.meta.get("max")
        lo = lower if lower is not None else min(-100, b.value, (upper or 0) - 100)
        hi = upper if upper is not None else max(100, b.value, lo + 100)
        integer = isinstance(s, Int)
        log_unit = 0
        if isinstance(widget, _SettingsSlider) and not integer and lower is not None and upper is not None:
            typical = lower if lower > 0 else s.default
            if lower >= 0 and 0 < typical <= (upper - lower) / 99:
                log_unit = typical
        log_span = math.log1p((hi - lo) / log_unit) if log_unit else 0

        def to_w(value):
            nonlocal lo, hi
            if lower is None:
                lo = min(lo, value)
            if upper is None:
                hi = max(hi, value)
            steps = int(hi - lo) if integer else 1000
            widget.setRange(0, steps)
            if log_unit:
                ratio = math.log1p(max(0, value - lo) / log_unit) / log_span
            else:
                ratio = (value - lo) / (hi - lo) if hi > lo else 0
            widget.setValue(round(min(1, max(0, ratio)) * steps))

        def from_slider(index):
            if integer:
                value = lo + index
            elif index == widget.maximum():
                value = hi
            elif log_unit:
                value = lo + log_unit * math.expm1(log_span * index / widget.maximum())
            else:
                value = lo + (hi - lo) * index / widget.maximum()
            b.value = value

        def expand_range():
            nonlocal lo, hi
            if lower is None and widget.value() == widget.minimum():
                lo -= hi - lo
            elif upper is None and widget.value() == widget.maximum():
                hi += hi - lo
            g(to_w, b.value)

        widget.valueChanged.connect(lambda index: g(from_slider, index))
        widget.sliderReleased.connect(expand_range)
    elif isinstance(widget, (W.QDoubleSpinBox, W.QSpinBox)):
        lo, hi = s.meta.get("min"), s.meta.get("max")
        lo, hi = -1e9 if lo is None else lo, 1e9 if hi is None else hi
        if isinstance(widget, W.QSpinBox):
            lo, hi = int(max(lo, -(2**31) + 1)), int(min(hi, 2**31 - 1))
        widget.setRange(lo, hi)
        if isinstance(widget, W.QDoubleSpinBox):
            widget.setDecimals(3)
            widget.setSingleStep(s.meta.get("step") or 0.1)
        to_w = widget.setValue
        widget.valueChanged.connect(lambda v: g(setattr, b, "value", v))
    elif isinstance(widget, W.QComboBox):
        if not widget.count():
            labels = s.meta.get("choice_labels", {})
            widget.addItems([labels.get(c, str(c)) for c in s.choices])
        to_w = lambda v: widget.setCurrentIndex(s.choices.index(v))
        widget.currentIndexChanged.connect(lambda i: g(setattr, b, "value", s.choices[i]) if i >= 0 else None)
    elif isinstance(widget, W.QPushButton) and isinstance(s, Color):

        def to_w(v):
            widget.setObjectName("colorButton")
            widget.setStyleSheet(f"QPushButton#colorButton {{ background:{QColor(v).name()}; min-height:44px; }}")
            widget.setToolTip(v)

        widget.clicked.connect(lambda: _pick_color(widget, b))
    elif isinstance(widget, W.QAbstractButton):
        widget.setCheckable(True)
        to_w = widget.setChecked
        widget.toggled.connect(lambda v: g(setattr, b, "value", v))
    elif isinstance(widget, W.QLineEdit):
        to_w = lambda v: widget.setText(str(v)) if widget.text() != str(v) else None
        if s.meta.get("live"):
            widget.textEdited.connect(lambda text: g(setattr, b, "value", text))
        else:
            widget.editingFinished.connect(lambda: g(setattr, b, "value", widget.text()))
    elif isinstance(widget, W.QPlainTextEdit):
        to_w = lambda v: widget.setPlainText(v) if widget.toPlainText() != v else None
        widget.textChanged.connect(lambda: g(setattr, b, "value", widget.toPlainText()))
    elif isinstance(widget, W.QLabel):
        to_w = lambda v: widget.setText(
            QtCore.QLocale().toString(v, "g", 3) if isinstance(v, float) else str(v)
        )
    else:
        raise TypeError(f"don't know how to bind {type(widget).__name__}")
    g(
        to_w, b.value
    )  # Защита от обратной записи: отображение значения не должно менять его из-за округления ползунка
    unbind = b.connect(lambda v: g(to_w, v))
    widget.destroyed.connect(lambda *a: unbind())
    return unbind


def _number_editor(b, parent):
    w = W.QWidget(parent)
    lay = W.QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(0)
    header = W.QHBoxLayout()
    header.setSpacing(6)
    title, lab = W.QLabel(b.label, w), W.QLabel(w)
    title.setWordWrap(True)
    sl = _SettingsSlider(w)
    title.setBuddy(sl)
    sl.setAccessibleName(b.label)
    lab.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    header.addWidget(title, 1)
    header.addWidget(lab)
    lay.addLayout(header)
    lay.addWidget(sl)
    bind(sl, b)
    bind(lab, b)
    return w


def _choice_editor(b, parent):
    widget = W.QWidget(parent)
    layout = W.QVBoxLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(3)
    group = W.QButtonGroup(widget)
    choices = b.spec.choices
    labels = b.spec.meta.get("choice_labels", {})
    for index, value in enumerate(choices):
        button = _ChoiceRow(labels.get(value, str(value)))
        button.setMinimumHeight(44)
        group.addButton(button, index)
        layout.addWidget(button)

    def select(value):
        group.button(choices.index(value)).setChecked(True)

    select(b.value)
    group.idClicked.connect(lambda index: setattr(b, "value", choices[index]))
    unbind = b.connect(select)
    widget.destroyed.connect(lambda *_: unbind())
    return widget


def _bool_editor(b, parent):
    button = _CheckRow(b.label, parent)
    button.setMinimumHeight(44)
    bind(button, b)
    return button


def _color_editor(b, parent):
    widget = W.QWidget(parent)
    layout = W.QGridLayout(widget)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    swatches = []
    for index, (name, rgb) in enumerate(COLORS):
        button = W.QPushButton(widget)
        button.setAccessibleName(name)
        button.setToolTip(name)
        button.setMinimumSize(44, 44)
        button.setSizePolicy(W.QSizePolicy.Policy.Expanding, W.QSizePolicy.Policy.Fixed)
        button.setCheckable(True)
        _style_swatch(button, QColor(rgb))

        def choose(checked=False, value=rgb, swatch=button):
            color = QColor(value)
            color.setAlpha(QColor(b.value).alpha())
            b.value = color
            swatch.setChecked(True)

        button.clicked.connect(choose)
        layout.addWidget(button, index // 4, index % 4)
        swatches.append((button, rgb))
    for column in range(4):
        layout.setColumnStretch(column, 1)

    custom = W.QPushButton(widget)
    custom.setAccessibleName("Настроить цвет")
    custom.setMinimumHeight(44)
    custom.clicked.connect(lambda: _pick_color(custom, b))
    layout.addWidget(custom, 1, 2, 1, 2)

    def refresh(value):
        color = QColor(value)
        for button, rgb in swatches:
            button.setChecked(rgb == color.name())
        alpha = color.alphaF()
        preview = QColor(*(round(channel * alpha + 255 * (1 - alpha))
                           for channel in (color.red(), color.green(), color.blue())))
        _style_swatch(custom, preview, custom=True)
        custom.setToolTip(f"Настроить цвет {color.name(QColor.NameFormat.HexArgb)}")

    refresh(b.value)
    unbind = b.connect(refresh)
    widget.destroyed.connect(lambda *_: unbind())
    return widget


def _style_swatch(button, color, *, custom=False):
    button.setStyleSheet(f"""
        QPushButton {{ background: {color.name()}; border: 1px solid #879d93; border-radius: 7px; }}
        QPushButton:checked, QPushButton:focus {{ border: 3px solid #43695a; }}
    """)
    mark = QtGui.QPixmap(20, 20)
    mark.fill(Qt.GlobalColor.transparent)
    painter = QtGui.QPainter(mark)
    painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    luminance = 0.2126 * color.red() + 0.7152 * color.green() + 0.0722 * color.blue()
    ink = QColor("#152a24" if luminance > 143 else "#ffffff")
    if custom:
        painter.setBrush(ink)
        painter.setPen(Qt.PenStyle.NoPen)
        for x in (4, 10, 16):
            painter.drawEllipse(QtCore.QPointF(x, 10), 1.7, 1.7)
    else:
        pen = QtGui.QPen(ink, 2.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawPolyline(QtGui.QPolygonF([
            QtCore.QPointF(4, 10), QtCore.QPointF(8, 14), QtCore.QPointF(16, 6)
        ]))
    painter.end()
    icon = QtGui.QIcon()
    if not custom:
        plain = QtGui.QPixmap(20, 20)
        plain.fill(Qt.GlobalColor.transparent)
        icon.addPixmap(plain, QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.Off)
    icon.addPixmap(mark, QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.On)
    if custom:
        icon.addPixmap(mark, QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.Off)
    button.setIcon(icon)
    button.setIconSize(QtCore.QSize(20, 20))


def _simple(cls):
    def make(b, parent):
        w = cls(parent)
        w.setAccessibleName(b.label)
        w.setMinimumHeight(44)
        bind(w, b)
        return w

    return make


EDITORS = {
    Float: _number_editor,
    Int: _number_editor,
    Bool: _bool_editor,
    Choice: _choice_editor,
    Color: _color_editor,
    Str: lambda b, parent: _simple(W.QPlainTextEdit if b.spec.multiline else W.QLineEdit)(b, parent),
}


def editor(b: Bound, parent=None):
    for cls in type(b.spec).__mro__:
        if cls in EDITORS:
            return EDITORS[cls](b, parent)
    return None


def auto_panel(obj, names=None, parent=None) -> W.QWidget:
    w = W.QWidget(parent)
    form = W.QFormLayout(w)
    form.setContentsMargins(0, 0, 0, 0)
    form.setVerticalSpacing(6)
    form.setRowWrapPolicy(W.QFormLayout.RowWrapPolicy.WrapAllRows)
    settings = obj.settings
    bounds = (b for b in settings if b.spec.ui) if names is None else (
        settings[name] for name in names if name in settings
    )
    for b in bounds:
        e = editor(b, w)
        if e is None:
            continue
        if isinstance(b.spec, (Bool, Float, Int)):
            form.addRow(e)
        else:
            label = W.QLabel(b.label, w)
            label.setWordWrap(True)
            if isinstance(e, W.QLineEdit):
                label.setBuddy(e)
            form.addRow(label, e)
    return w
