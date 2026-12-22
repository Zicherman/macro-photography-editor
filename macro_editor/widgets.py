"""Pictures, buttons and icons shared by the two screens."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QByteArray, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QLabel, QPushButton, QSizePolicy, QHBoxLayout, QVBoxLayout, QWidget

YELLOW, DARK, LIGHT = "#f0c93a", "#1c1c1c", "#ededed"

SHAPES = {
    "add": "M12 5v14M5 12h14",
    "folder": "M3 7h6l2 2h10v10H3z",
    "save": "M12 4v11M7 11l5 5 5-5M5 20h14",
    "check": "M5 13l4 4L19 7",
    "edit": "M4 20l1-4L16 5l3 3L8 19zM14 7l3 3",
    "back": "M5 12h14M13 6l6 6-6 6",          # points right: the way back in Hebrew
    "undo": "M9 7L4 12l5 5M4 12h10a5 5 0 0 1 0 10h-2",
    "redo": "M15 7l5 5-5 5M20 12H10a5 5 0 0 0 0 10h2",
    "eye": "M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zM12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z",
    "hidden": "M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zM4 20L20 4",
    "brush": "M20 4L10 14M10 14c-3-1-5 1-5 3 0 2-1 3-2 3 4 1 9 0 9-4z",
    "erase": "M8 20h12M5 15l9-9 5 5-9 9H9z",
    "delete": "M5 7h14M9 7V4h6v3M7 7l1 13h8l1-13",
    "crop": "M7 2v15h15M2 7h15v15",
    "flip": "M12 3v18M9 7L3 17h6zM15 7l6 10h-6z",
    "turn": "M20 5v5h-5M20 10a8 8 0 1 0 1 6",
    "reset": "M4 5v5h5M4 10a8 8 0 1 1-1 6",
    "fit": "M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5",
    "sun": "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM12 2v3M12 19v3M2 12h3M19 12h3M5 5l2 2M17 17l2 2M5 19l2-2M17 7l2-2",
    "dropper": "M14 6l4 4M12 8l4 4M13 9l-8 8v3h3l8-8M16 4a2.8 2.8 0 0 1 4 4l-2 2-4-4z",
    "magnet": "M5 4v8a7 7 0 0 0 14 0V4h-4v8a3 3 0 0 1-6 0V4zM5 8h4M15 8h4",
    "level": "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 3v18M12 8h7M12 12h9M12 16h7",
    "copy": "M9 9h11v11H9zM5 15H4V4h11v1",
    "columns": "M3 5h18v14H3zM12 5v14",
    "minus": "M5 12h14",
    "dust": "M12 3l1.6 5.4L19 10l-5.4 1.6L12 17l-1.6-5.4L5 10l5.4-1.6zM19 16v4M17 18h4",
    "refresh": "M4 12a8 8 0 0 1 14-5l2 2M20 4v5h-5M20 12a8 8 0 0 1-14 5l-2-2M4 20v-5h5",
}


def _draw(name, color, size=48):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
           f'stroke-linecap="round" stroke-linejoin="round"><path d="{SHAPES[name]}"/></svg>')
    pic = QPixmap(size, size)
    pic.fill(Qt.GlobalColor.transparent)
    p = QPainter(pic)
    QSvgRenderer(QByteArray(svg.encode())).render(p)
    p.end()
    return pic


def icon(name, color=LIGHT, on=DARK) -> QIcon:
    i = QIcon(_draw(name, color))
    i.addPixmap(_draw(name, "#8a8a8a"), QIcon.Mode.Disabled)
    for mode in (QIcon.Mode.Normal, QIcon.Mode.Active, QIcon.Mode.Selected):
        i.addPixmap(_draw(name, on), mode, QIcon.State.On)
    return i


def button(text, shape=None, main=False, check=False, tip="", act=None) -> QPushButton:
    b = QPushButton(f" {text}" if text and shape else text)  # a little air beside the icon
    if main:
        b.setObjectName("main")
    if shape:
        b.setIcon(icon(shape, DARK if main else LIGHT))
        b.setIconSize(QSize(20, 20))
    b.setCheckable(check)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    if tip or not text:
        b.setToolTip(tip)
        b.setAccessibleName(tip or text)
    if act:
        b.clicked.connect(lambda *_: act())
    return b


def pixmap(rgb) -> QPixmap:
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy())


def list_icon(pic) -> QIcon:
    i = QIcon(pic)
    i.addPixmap(pic, QIcon.Mode.Selected)  # no blue tint over the chosen photo
    return i


class Photo(QWidget):
    """A picture that keeps its proportions, reports clicks as shares of the picture, and can mark points."""
    clicked = Signal(float, float)
    opened = Signal()

    def __init__(self, name="", parent=None):
        super().__init__(parent)
        self.pic, self.marks, self.scaled = None, [], None
        self.setAccessibleName(name)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(120, 80)

    def show_picture(self, pic):
        self.pic, self.scaled = pic, None
        self.update()

    def area(self) -> QRectF:
        if self.pic is None or self.pic.isNull():
            return QRectF()
        size = QSize(self.pic.size()).scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return QRectF((self.width() - size.width()) / 2, (self.height() - size.height()) / 2, size.width(), size.height())

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.SmoothPixmapTransform | QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor("#111111"))
        if self.pic is None:
            return
        area = self.area()
        size = area.size().toSize() * self.devicePixelRatioF()
        if self.scaled is None or self.scaled.size() != size:
            self.scaled = self.pic.scaled(size, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation)
        p.drawPixmap(area, self.scaled, QRectF(self.scaled.rect()))
        for x, y in self.marks:
            ring(p, QPointF(area.x() + x * area.width(), area.y() + y * area.height()), 9)

    def mousePressEvent(self, e):
        a = self.area()
        if e.button() == Qt.MouseButton.LeftButton and a.contains(e.position()):
            self.clicked.emit((e.position().x() - a.x()) / a.width(), (e.position().y() - a.y()) / a.height())

    def mouseDoubleClickEvent(self, e):
        self.opened.emit()


def ring(p, at, r):
    p.setBrush(Qt.BrushStyle.NoBrush)
    for color, width in (("#000000", 5), (YELLOW, 2.5)):
        p.setPen(QPen(QColor(color), width))
        p.drawEllipse(at, r, r)


class Card(QPushButton):
    """One of the four versions."""
    opened = Signal()

    def __init__(self, title, about):
        super().__init__()
        self.title = title
        self.setCheckable(True)
        self.setAccessibleName(title)
        self.setToolTip(f"{about}\nלחיצה כפולה פותחת לעריכה.")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(f"""QPushButton {{ background: #262626; border: 3px solid #262626; padding: 0; text-align: right; }}
            QPushButton:hover {{ border-color: #6a6a6a; }} QPushButton:focus {{ border-color: #ffffff; }}
            QPushButton:checked, QPushButton:pressed {{ background: {YELLOW}; border-color: {YELLOW}; }}""")
        self.photo = Photo(title)
        self.name = QLabel()
        self.tick = QLabel()
        for w in (self.photo, self.name, self.tick):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        box = QVBoxLayout(self)
        box.setContentsMargins(3, 3, 3, 3)
        box.setSpacing(0)
        box.addWidget(self.photo, 1)
        row = QHBoxLayout()
        row.setContentsMargins(12, 6, 12, 6)
        row.setSpacing(8)
        row.addWidget(self.tick)
        row.addWidget(self.name)
        row.addStretch()
        box.addLayout(row)
        self.edited = False
        self.toggled.connect(lambda _on: self.paint_name())
        self.paint_name()

    def paint_name(self):
        on = self.isChecked()
        self.name.setText(self.title + (" · ערוכה" if self.edited else ""))
        self.name.setStyleSheet(f"font-size: 16px; color: {DARK if on else LIGHT};")
        self.tick.setPixmap(_draw("check", DARK, 20) if on else QPixmap())
        self.tick.setVisible(on)

    def mouseDoubleClickEvent(self, e):
        self.opened.emit()
