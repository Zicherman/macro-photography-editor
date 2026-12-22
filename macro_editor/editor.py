"""The manual editing screen: areas, painted masks, crop and angle, fixing the insect's outline."""
from __future__ import annotations

import copy

import cv2
import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QSlider,
                               QStackedWidget, QVBoxLayout, QWidget)

from . import edits, subject
from .looks import LOOKS
from .widgets import YELLOW, button, icon, pixmap, ring

SLIDERS = (("light", "בהירות", -100), ("contrast", "ניגודיות", -100), ("color", "עוצמת צבע", -100),
           ("warmth", "קר או חם", -100), ("sharp", "חדות", 0), ("blur", "טשטוש", 0))
RATIOS = (("original", "מקורי"), ("free", "חופשי"), ("1:1", "1:1"), ("4:5", "4:5"), ("3:2", "3:2"), ("16:9", "16:9"))
LIVE_WIDTH = 1000


class Canvas(QWidget):
    """Shows the photo. Wheel zooms; right or middle drag moves. Can paint, pick points, or edit a crop."""
    stroke_done = Signal(object)
    picked = Signal(float, float)
    sampled = Signal(float, float)
    looked = Signal()            # zoom or position changed
    eye_moved = Signal()
    eye_settled = Signal()
    cropped = Signal(object)

    def __init__(self):
        super().__init__()
        self.pic, self.mode = None, "view"     # pic: rgb pixels
        self.drawn, self.drawn_size = None, None
        self.label = ""
        self.zoom, self.shift = 1., QPointF(0, 0)
        self.brush, self.erase, self.ink = .03, False, QColor(255, 60, 60, 130)
        self.points, self.under, self.sampling = [], None, False
        self.can_sample = False
        self.eyes, self.eye_at, self.spots = [], 0, []
        self.rect, self.angle, self.ratio, self.shape_size = (0, 0, 1, 1), 0., None, (3, 2)
        self.grab_at, self.pan, self.cursor_at = None, None, None
        self.setMouseTracking(True)
        self.setMinimumSize(320, 240)
        self.setAccessibleName("התמונה בעריכה")

    # ---- geometry

    def area(self) -> QRectF:
        if self.pic is None:
            return QRectF()
        pad = 14 if self.mode == "crop" else 0
        k = min((self.width() - 2 * pad) / self.pic.shape[1], (self.height() - 2 * pad) / self.pic.shape[0]) * self.zoom
        w, h = self.pic.shape[1] * k, self.pic.shape[0] * k
        return QRectF((self.width() - w) / 2 + self.shift.x(), (self.height() - h) / 2 + self.shift.y(), w, h)

    def share(self, pos):
        a = self.area()
        return (pos.x() - a.x()) / a.width(), (pos.y() - a.y()) / a.height()

    def at(self, x, y):
        a = self.area()
        return QPointF(a.x() + x * a.width(), a.y() + y * a.height())

    def fit(self):
        self.zoom, self.shift = 1., QPointF(0, 0)
        self.update()
        self.looked.emit()

    def follow(self, other):
        """Look at the same place as the other canvas, which is just as large."""
        if (self.zoom, self.shift) != (other.zoom, other.shift):
            self.zoom, self.shift = other.zoom, QPointF(other.shift)
            self.update()

    def set_mode(self, mode):
        if mode != self.mode:
            self.mode, self.points, self.grab_at = mode, [], None
            self.fit()
            self.setCursor(Qt.CursorShape.CrossCursor if mode in ("paint", "eye", "spot", "sample") else Qt.CursorShape.ArrowCursor)

    def show_picture(self, pic):
        self.pic, self.drawn = pic, None
        self.update()

    def _pixels(self, a):
        """The picture at the size of the screen's own dots, so shrinking keeps it crisp."""
        w, h = (max(round(v * self.devicePixelRatioF()), 1) for v in (a.width(), a.height()))
        size = (w, h) if w < self.pic.shape[1] else None
        if self.drawn is None or size != self.drawn_size:
            self.drawn, self.drawn_size = pixmap(cv2.resize(self.pic, size, interpolation=cv2.INTER_AREA) if size else self.pic), size
        return self.drawn

    # ---- drawing

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.RenderHint.SmoothPixmapTransform | QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect_(), QColor("#111111"))
        if self.pic is None:
            return
        a = self.area()
        pic = self._pixels(a)
        if self.drawn_size:   # whole dots, or the last step would blur it again
            k = self.devicePixelRatioF()
            a = QRectF(round(a.x() * k) / k, round(a.y() * k) / k, pic.width() / k, pic.height() / k)
        p.drawPixmap(a, pic, QRectF(pic.rect()))
        if self.under is not None:
            p.drawPixmap(a, self.under, QRectF(self.under.rect()))
        if self.mode == "paint":
            self._ink(p, a)
        if self.mode == "eye":
            self._eyes(p, a)
        if self.mode == "spot":
            for s in self.spots:
                ring(p, self.at(s.x, s.y), max(s.r * a.width(), 4))
            self._pen(p, a)
        if self.mode == "crop":
            self._frame(p, a)
        if self.label:
            font = p.font()
            font.setPixelSize(15)
            p.setFont(font)
            box = QRectF(self.width() - 70, 10, 60, 28)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 170))
            p.drawRoundedRect(box, 6, 6)
            p.setPen(QColor("#ffffff"))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, self.label)

    def rect_(self):
        return QRectF(0, 0, self.width(), self.height())

    def _ink(self, p, a):
        if self.points:
            color = QColor(30, 30, 30, 150) if self.erase else self.ink
            pen = QPen(color, self.brush * a.width(), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            if len(self.points) == 1:
                p.drawPoint(self.at(*self.points[0]))
            else:
                path = QPainterPath(self.at(*self.points[0]))
                for q in self.points[1:]:
                    path.lineTo(self.at(*q))
                p.drawPath(path)
        self._pen(p, a)

    def _pen(self, p, a):
        if self.cursor_at is not None and not self.sampling:
            p.setBrush(Qt.BrushStyle.NoBrush)
            for c, w in ((QColor(0, 0, 0, 160), 3), (QColor(255, 255, 255, 230), 1.2)):
                p.setPen(QPen(c, w))
                r = self.brush * a.width() / 2
                p.drawEllipse(self.cursor_at, r, r)

    def _eye_points(self, e):
        """Centre, the four ends and the turning knob of an eye, on the screen."""
        k, t = self.area().width(), np.radians(e.angle)
        u, v = QPointF(np.cos(t), np.sin(t)), QPointF(-np.sin(t), np.cos(t))
        c = self.at(e.x, e.y)
        a, b = max(e.rx * k, 13), max(e.ry * k, 13)          # on a tiny eye the handles stay apart
        return c, {("rx", 1): c + u * a, ("rx", -1): c - u * a, ("ry", 1): c + v * b, ("ry", -1): c - v * b, ("turn", 1): c + u * (a + 26)}

    def _eyes(self, p, a):
        for i, e in enumerate(self.eyes):
            c, ends = self._eye_points(e)
            p.save()
            p.translate(c)
            p.rotate(e.angle)
            p.setBrush(Qt.BrushStyle.NoBrush)
            for color, width in (("#000000", 4), (YELLOW, 2)):
                p.setPen(QPen(QColor(color), width))
                p.drawEllipse(QPointF(0, 0), e.rx * a.width(), e.ry * a.width())
            p.restore()
            if i == self.eye_at:
                p.setPen(QPen(QColor(YELLOW), 1.5))
                p.drawLine(ends["rx", 1], ends["turn", 1])
                p.setPen(QPen(QColor("#000000"), 1))
                p.setBrush(QColor(YELLOW))
                for key, q in ends.items():
                    if key[0] == "turn":
                        p.drawEllipse(q, 6, 6)
                    else:
                        p.drawRect(QRectF(q.x() - 4.5, q.y() - 4.5, 9, 9))

    def _inside_eye(self, pos, e):
        d, t = pos - self.at(e.x, e.y), np.radians(e.angle)
        k = self.area().width()
        x, y = d.x() * np.cos(t) + d.y() * np.sin(t), d.y() * np.cos(t) - d.x() * np.sin(t)
        return np.hypot(x / max(e.rx * k, 7), y / max(e.ry * k, 7)) < 1

    def _grab_eye(self, pos):
        if 0 <= self.eye_at < len(self.eyes):
            ends = self._eye_points(self.eyes[self.eye_at])[1]
            key = min(ends, key=lambda n: (ends[n] - pos).manhattanLength())
            if (ends[key] - pos).manhattanLength() < 14:
                return key
        for i, e in enumerate(self.eyes):
            if self._inside_eye(pos, e):
                self.eye_at = i
                return "move", 1
        return None

    def _drag_eye(self, pos):
        e, (kind, _side) = self.eyes[self.eye_at], self.grab_at[0]
        d, k = pos - self.at(e.x, e.y), self.area().width()
        if kind == "move":
            x, y = self.share(pos)
            e.x, e.y = float(np.clip(x - self.grab_at[1][0], 0, 1)), float(np.clip(y - self.grab_at[1][1], 0, 1))
        elif kind == "turn":
            e.angle = float(np.degrees(np.arctan2(d.y(), d.x())) % 360)
        else:
            t = np.radians(e.angle + (90 if kind == "ry" else 0))
            along, start = self.grab_at[2]
            setattr(e, kind, float(np.clip(start + (abs(d.x() * np.cos(t) + d.y() * np.sin(t)) - along) / k, .003, .3)))
        self.eye_moved.emit()

    def _box(self):
        x, y, w, h = self.rect
        return QRectF(self.at(x, y), self.at(x + w, y + h))

    def _frame(self, p, a):
        b = self._box()
        outside = QPainterPath()
        outside.addRect(a)
        hole = QPainterPath()
        hole.addRect(b)
        p.fillPath(outside.subtracted(hole), QColor(0, 0, 0, 150))
        p.setPen(QPen(QColor(255, 255, 255, 90), 1))
        for i in (1, 2):
            p.drawLine(QPointF(b.x() + b.width() * i / 3, b.top()), QPointF(b.x() + b.width() * i / 3, b.bottom()))
            p.drawLine(QPointF(b.left(), b.y() + b.height() * i / 3), QPointF(b.right(), b.y() + b.height() * i / 3))
        p.setPen(QPen(QColor(YELLOW), 2))
        p.drawRect(b)
        p.setBrush(QColor(YELLOW))
        p.setPen(QPen(QColor("#000000"), 1))
        for q in self._handles(b).values():
            p.drawRect(QRectF(q.x() - 6, q.y() - 6, 12, 12))

    def _handles(self, b):
        cx, cy = b.center().x(), b.center().y()
        return {(-1, -1): b.topLeft(), (1, -1): b.topRight(), (-1, 1): b.bottomLeft(), (1, 1): b.bottomRight(),
                (0, -1): QPointF(cx, b.top()), (0, 1): QPointF(cx, b.bottom()), (-1, 0): QPointF(b.left(), cy), (1, 0): QPointF(b.right(), cy)}

    # ---- mouse

    def wheelEvent(self, e):
        if self.pic is None or self.mode == "crop":
            return
        before = self.share(e.position())
        self.zoom = float(np.clip(self.zoom * 1.0015 ** e.angleDelta().y(), 1, 12))
        if self.zoom == 1:
            self.shift = QPointF(0, 0)
        else:
            self.shift += e.position() - self.at(*before)
        self.update()
        self.looked.emit()

    def mousePressEvent(self, e):
        if self.pic is None:
            return
        left = e.button() == Qt.MouseButton.LeftButton
        if not left or self.mode == "view":
            if self.mode != "crop":
                self.pan = e.position()
            return
        x, y = self.share(e.position())
        alt = self.mode == "paint" and self.can_sample and e.modifiers() & Qt.KeyboardModifier.AltModifier
        if self.mode == "sample" or self.mode == "paint" and self.sampling or alt:
            if 0 <= x <= 1 and 0 <= y <= 1:
                self.sampled.emit(x, y)
        elif self.mode == "paint":
            self.points = [(x, y)]
        elif self.mode == "eye":
            key = self._grab_eye(e.position())
            if key:
                eye = self.eyes[self.eye_at]
                t = np.radians(eye.angle + (90 if key[0] == "ry" else 0))
                along = abs((e.position() - self.at(eye.x, eye.y)).x() * np.cos(t) + (e.position() - self.at(eye.x, eye.y)).y() * np.sin(t))
                self.grab_at = key, (x - eye.x, y - eye.y), (along, getattr(eye, key[0], 0))
            elif 0 <= x <= 1 and 0 <= y <= 1:
                self.picked.emit(x, y)
        elif self.mode == "spot" and 0 <= x <= 1 and 0 <= y <= 1:
            self.picked.emit(x, y)
        elif self.mode == "crop":
            b = self._box()
            for key, q in self._handles(b).items():
                if (q - e.position()).manhattanLength() < 26:
                    self.grab_at = key, (x, y), self.rect
                    break
            else:
                if b.contains(e.position()):
                    self.grab_at = (0, 0), (x, y), self.rect
        self.update()

    def mouseMoveEvent(self, e):
        self.cursor_at = e.position()
        if self.pan is not None:
            self.shift += e.position() - self.pan
            self.pan = e.position()
            if self.zoom == 1:
                self.shift = QPointF(0, 0)
            self.looked.emit()
        elif self.mode == "paint" and self.points and e.buttons() & Qt.MouseButton.LeftButton:
            q = self.share(e.position())
            if np.hypot(q[0] - self.points[-1][0], q[1] - self.points[-1][1]) > .002:
                self.points.append(q)
        elif self.mode == "eye" and self.grab_at:
            self._drag_eye(e.position())
        elif self.mode == "crop" and self.grab_at:
            self.drag(*self.share(e.position()))
        elif self.mode == "crop":
            b = self._box()
            near = next((k for k, q in self._handles(b).items() if (q - e.position()).manhattanLength() < 26), None)
            shapes = {1: Qt.CursorShape.SizeFDiagCursor, -1: Qt.CursorShape.SizeBDiagCursor}
            self.setCursor(Qt.CursorShape.SizeAllCursor if near is None and b.contains(e.position()) else
                           Qt.CursorShape.ArrowCursor if near is None else
                           shapes.get(near[0] * near[1], Qt.CursorShape.SizeHorCursor if near[0] else Qt.CursorShape.SizeVerCursor))
        if self.mode in ("paint", "crop", "eye", "spot") or self.pan is not None:
            self.update()

    def mouseReleaseEvent(self, e):
        self.pan = None
        if self.mode == "paint" and self.points and e.button() == Qt.MouseButton.LeftButton:
            points, self.points = self.points, []
            self.stroke_done.emit(edits.Stroke(points, self.brush, self.erase))
        if self.grab_at:
            self.grab_at = None
            self.eye_settled.emit() if self.mode == "eye" else self.cropped.emit(self.rect)
        self.update()

    def leaveEvent(self, _):
        self.cursor_at = None
        self.update()

    def drag(self, x, y):
        """Move or resize the crop; the part of the move that would leave the photo is dropped."""
        (kx, ky), (x0, y0), (l, t, w, h) = self.grab_at
        dx, dy = x - x0, y - y0

        def moved(s):
            if not kx and not ky:
                return l + dx * s, t + dy * s, w, h
            nw, nh = w + kx * dx * s, h + ky * dy * s
            nw, nh = max(nw, .04), max(nh, .04)
            if self.ratio:
                pw, ph = self.shape_size
                r = self.ratio * ph / pw          # wanted w/h in shares
                if kx and (not ky or abs(nw / w - 1) > abs(nh / h - 1)):
                    nh = nw / r
                else:
                    nw = nh * r
            nl = l + (w - nw if kx < 0 else (w - nw) / 2 if not kx else 0)
            nt = t + (h - nh if ky < 0 else (h - nh) / 2 if not ky else 0)
            return nl, nt, nw, nh

        def ok(r):
            return edits.fits(r, self.angle, self.shape_size)

        if ok(moved(1)):
            self.rect = moved(1)
            return
        if not kx and not ky:                     # slide along the edge
            for r in ((l + dx, t), (l, t + dy)):
                if ok((*r, w, h)):
                    self.rect = (*r, w, h)
        lo, hi = 0., 1.
        for _ in range(14):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ok(moved(mid)) else (lo, mid)
        best = moved(lo)
        if kx or ky or abs(dx) + abs(dy) and self.rect == (l, t, w, h):
            self.rect = best


class _Done(QObject):
    ready = Signal(object, object)


class _Compose(QRunnable):
    def __init__(self, layers, edit, spots, extra, sharp, stop):
        super().__init__()
        self.layers, self.args, self.sharp, self.stop, self.done = layers, (*layers, edit, spots, extra), sharp, stop, _Done()
        self.setAutoDelete(False)

    def run(self):
        self.done.ready.emit(self, edits.compose_strips(*self.args, self.stop) if self.sharp else edits.compose(*self.args))


class Slider(QSlider):
    """The wheel scrolls the panel; it never changes a value."""

    def wheelEvent(self, e):
        e.ignore()


class AreaRow(QFrame):
    """One line in the list of areas. Kept and repainted, so nothing jumps while a slider moves."""

    def __init__(self, area, choose, toggle, remove):
        super().__init__()
        self.shown = None
        line = QHBoxLayout(self)
        line.setContentsMargins(6, 1, 2, 1)
        line.setSpacing(0)
        self.name = button(area.name, act=lambda: choose(area.id))
        self.eye = button("", tip="כיבוי האזור", act=lambda: toggle(area.id))
        self.bin = button("", tip="מחיקת האזור", act=lambda: remove(area.id)) if area.manual else None
        line.addWidget(self.name, 1)
        line.addWidget(self.eye)
        if self.bin:
            line.addWidget(self.bin)
        self.setFixedHeight(42)

    def show_area(self, area, selected):
        state = area.name, area.on, selected, bool(area.base) or any(area.values.values())
        if state == self.shown:
            return
        self.shown = state
        ink = "#1c1c1c" if selected else "#ededed" if area.on else "#a8a8a8"
        self.setStyleSheet(f"QFrame {{ background: {YELLOW if selected else '#333333'}; border-radius: 6px; }}"
                           f"QPushButton {{ border: 1px solid transparent; background: transparent; padding: 7px; color: {ink}; }}"
                           "QPushButton:hover { background: rgba(255,255,255,40); } QPushButton:focus { border-color: white; }")
        self.name.setStyleSheet("text-align: right; font-size: 16px;")
        self.name.setText(area.name + (" •" if state[3] else ""))
        self.eye.setIcon(icon("eye" if area.on else "hidden", "#1c1c1c" if selected else "#ededed"))
        self.eye.setToolTip("כיבוי האזור" if area.on else "הפעלת האזור")
        if self.bin:
            self.bin.setIcon(icon("delete", "#1c1c1c" if selected else "#ededed"))


class Labeled(QWidget):
    """A slider with its name and value; double click on the name returns it to zero."""
    moved = Signal(int)
    settled = Signal()

    def __init__(self, name, low, high, unit="", zero=0, steps=False):
        super().__init__()
        self.unit, self.zero = unit, zero
        self.name, self.number = QLabel(name), QLabel("0")
        self.name.setToolTip("לחיצה כפולה מאפסת")
        self.number.setObjectName("quiet")
        self.slider = Slider(Qt.Orientation.Horizontal)
        self.slider.setRange(low, high)
        self.slider.setAccessibleName(name)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setVerticalSpacing(0)
        grid.addWidget(self.name, 0, 0)
        grid.addWidget(self.number, 0, 1, Qt.AlignmentFlag.AlignLeft)
        if steps:
            line = QHBoxLayout()
            line.setSpacing(6)
            self.less = button("", "minus", tip="להקטין (Ctrl ומינוס)", act=lambda: self.step(-1))
            self.more = button("", "add", tip="להגדיל (Ctrl ופלוס)", act=lambda: self.step(1))
            for b in (self.less, self.more):
                b.setFixedSize(30, 28)
                b.setIconSize(QSize(14, 14))
                b.setStyleSheet("padding: 0;")
                b.setAutoRepeat(True)
                b.setAutoRepeatDelay(350)
            line.addWidget(self.less)
            line.addWidget(self.slider, 1)
            line.addWidget(self.more)
            grid.addLayout(line, 1, 0, 1, 2)
        else:
            grid.addWidget(self.slider, 1, 0, 1, 2)
        self.slider.valueChanged.connect(self._changed)
        self.slider.sliderReleased.connect(self.settled)
        self.timer = QTimer(self, singleShot=True, interval=400)  # arrow keys have no "released"
        self.timer.timeout.connect(self.settled)

    def _changed(self, v):
        self._write(v)
        self.moved.emit(v)
        if not self.slider.isSliderDown():
            self.timer.start()

    def _write(self, v):
        self.number.setText(f"\u200e{v}{self.unit}")

    def set(self, v):
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(v)))
        self.slider.blockSignals(False)
        self._write(int(round(v)))

    def step(self, way):
        """Small steps when small, larger ones when large."""
        v = self.slider.value()
        self.slider.setValue(v + way * max(1, round(v * .15)))

    def mouseDoubleClickEvent(self, e):
        if e.position().y() < self.slider.geometry().top():
            self.slider.setValue(self.zero)


class Editor(QWidget):
    leave = Signal()
    save = Signal()
    changed = Signal()           # the edit differs from before
    spots_changed = Signal()
    fix_wanted = Signal(object)  # new list of strokes for the insect's outline

    def __init__(self):
        super().__init__()
        self.shot = self.look = self.edit = None
        self.live = self.small = None
        self.sharp = self.sharp_original = None   # the same layers in fine detail; they arrive a moment later
        self.sharp_failed = False
        self.extra, self.fine_extra, self.extra_failed = {}, None, False    # for areas that copy another place
        self.sampling = False
        self.snapped = {}            # strokes that were already drawn in to their edges
        self.selected, self.tab, self.task, self.painting = "all", 0, None, None
        self.fix_strokes, self.busy = [], False
        self.past, self.future, self.saved = [], [], None
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(1)
        self.running, self.stale, self.full = None, False, None
        self.comparing = False
        self.calm = QTimer(self, singleShot=True, interval=180)   # fine detail once the hand rests
        self.calm.timeout.connect(self.render_sharp)
        self._build()

    # ---- layout

    def _build(self):
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        side = QFrame()
        side.setObjectName("side")
        side.setFixedWidth(336)
        col = QVBoxLayout(side)
        col.setContentsMargins(16, 12, 16, 14)
        col.setSpacing(10)
        col.addWidget(button("חזרה לארבע הגרסאות", "back", act=self.leave.emit))
        tabs = QHBoxLayout()
        tabs.setSpacing(4)
        self.tabs = QButtonGroup(self)
        for i, (text, shape) in enumerate((("צבע", "sun"), ("חיתוך", "crop"), ("סימון", "brush"), ("ניקוי", "dust"))):
            b = button(text, shape, check=True)
            b.setStyleSheet("padding: 8px 2px; font-size: 14px;")
            b.setIconSize(QSize(16, 16))
            self.tabs.addButton(b, i)
            tabs.addWidget(b)
        self.tabs.idClicked.connect(self.open_tab)
        col.addLayout(tabs)
        self.pages = QStackedWidget()
        for page in (self._color(), self._crop(), self._outline(), self._dust(), self._paint()):
            scroll = QScrollArea()
            scroll.setWidget(page)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: #262626; }")
            self.pages.addWidget(scroll)
        col.addWidget(self.pages, 1)
        self.save_button = button("שמירת התמונה", "save", main=True, act=self.save.emit)
        col.addWidget(self.save_button)

        main = QWidget()
        box = QVBoxLayout(main)
        box.setContentsMargins(20, 12, 20, 12)
        box.setSpacing(10)
        bar = QHBoxLayout()
        self.title = QLabel()
        self.title.setObjectName("look")
        self.undo_button = button("", "undo", tip="ביטול (Ctrl+Z)", act=self.undo)
        self.redo_button = button("", "redo", tip="ביצוע מחדש (Ctrl+Y)", act=self.redo)
        self.fit_button = button("", "fit", tip="התאמה לחלון")
        self.hold = button("להחזיק: המקור", "eye")
        self.hold.pressed.connect(lambda: self.compare(True))
        self.hold.released.connect(lambda: self.compare(False))
        bar.addWidget(self.title, 1)
        self.side_button = button("השוואה", "columns", tip="המקור והתמונה הערוכה זה לצד זה", check=True, act=self.refresh_canvas)
        for b in (self.undo_button, self.redo_button, self.fit_button, self.side_button, self.hold):
            bar.addWidget(b)
        self.canvas, self.before, self.before_key = Canvas(), Canvas(), None
        self.before.setAccessibleName("התמונה המקורית")
        self.before.hide()
        self.canvas.looked.connect(lambda: self.before.follow(self.canvas))
        self.before.looked.connect(lambda: self.canvas.follow(self.before))
        self.fit_button.clicked.connect(self.canvas.fit)
        self.canvas.stroke_done.connect(self.add_stroke)
        self.canvas.picked.connect(self.pick)
        self.canvas.sampled.connect(self.take_sample)
        self.canvas.eye_moved.connect(self.eye_dragged)
        self.canvas.eye_settled.connect(self.commit)
        self.canvas.cropped.connect(self.set_rect)
        self.status = QLabel()
        self.status.setObjectName("quiet")
        box.addLayout(bar)
        views = QHBoxLayout()
        views.setSpacing(8)
        views.addWidget(self.before, 1)
        views.addWidget(self.canvas, 1)
        box.addLayout(views, 1)
        box.addWidget(self.status)
        row.addWidget(side)
        row.addWidget(main, 1)
        for keys, act in ((QKeySequence.StandardKey.Undo, self.undo), ("Ctrl+Y", self.redo), ("Ctrl+Shift+Z", self.redo)):
            s = QShortcut(QKeySequence(keys), self, act)
            s.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        for keys, way in ((("Ctrl++", "Ctrl+=", "Ctrl+Shift++", "Ctrl+Shift+="), 1), (("Ctrl+-", "Ctrl+_", "Ctrl+Shift+-", "Ctrl+Shift+_"), -1)):   # with and without Shift, and the number pad
            s = QShortcut(self)
            s.setKeys([QKeySequence(k) for k in keys])
            s.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            for pressed in (s.activated, s.activatedAmbiguously):      # one press can fit two of these
                pressed.connect(lambda w=way: self.resize_brush(w))

    @staticmethod
    def _page():
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(2, 2, 8, 2)
        box.setSpacing(8)
        return page, box

    @staticmethod
    def _pair(*buttons):
        row = QHBoxLayout()
        row.setSpacing(6)
        for b in buttons:
            b.setStyleSheet("padding: 9px 3px; font-size: 14px;")
            b.setIconSize(QSize(17, 17))
            row.addWidget(b, 1)
        return row

    def _color(self):
        page, box = self._page()
        self.rows, self.row_of = QVBoxLayout(), {}
        self.rows.setSpacing(4)
        box.addLayout(self.rows)
        self.new_button = button("אזור חדש", "add", tip="מציירים אזור, ואז עורכים אותו בסרגלים", act=lambda: self.start_paint(None))
        self.copier = button("אזור בהעתקה", "copy", tip="לוחצים על מקום בתמונה, ואז מציירים אזור חדש שייראה כמוהו", act=self.start_copy)
        box.addLayout(self._pair(self.new_button, self.copier))
        self.eye_row = QWidget()
        eye = QVBoxLayout(self.eye_row)
        eye.setContentsMargins(0, 0, 0, 0)
        self.eye_pick = button("סימון העין בתמונה", "eye", check=True)
        self.eye_pick.toggled.connect(self.show_eye_hint)
        self.eye_size = Labeled("גודל העין", 5, 120)
        self.eye_size.moved.connect(self.set_eye_size)
        self.eye_size.settled.connect(self.commit)
        self.eye_drop = button("הסרת העין שנבחרה", "delete", act=self.drop_eye)
        for x in (self.eye_pick, self.eye_size, self.eye_drop):
            eye.addWidget(x)
        box.addWidget(self.eye_row)
        self.area_title = QLabel()
        box.addWidget(self.area_title)
        self.repaint_button = button("תיקון הציור", "brush", tip="להוסיף לאזור הזה או למחוק ממנו", act=lambda: self.start_paint(self.selected))
        self.copy_button = button("העתקת מראה", "dropper", tip="לוחצים על מקום בתמונה, והאזור הזה יקבל את העריכה שלו", check=True, act=lambda: self.set_sampling(self.copy_button.isChecked()))
        self.copy_note = QLabel()
        self.copy_note.setObjectName("quiet")
        self.copy_note.setWordWrap(True)
        box.addLayout(self._pair(self.repaint_button, self.copy_button))
        box.addWidget(self.copy_note)
        self.match_button = button("התאמת בהירות למקום שהועתק", "level", tip="מכוון את סרגל הבהירות עד שהאזור בהיר כמו המקום שדגמתם", act=self.match_light)
        box.addWidget(self.match_button)
        self.sliders = {}
        for key, name, low in SLIDERS:
            s = self.sliders[key] = Labeled(name, low, 100)
            s.moved.connect(lambda v, k=key: self.set_value(k, v))
            s.settled.connect(self.commit)
            box.addWidget(s)
        box.addWidget(button("איפוס האזור", "reset", act=self.reset_area))
        box.addStretch()
        return page

    def _crop(self):
        page, box = self._page()
        grid = QGridLayout()
        grid.setSpacing(6)
        self.ratios = QButtonGroup(self)
        for i, (_key, text) in enumerate(RATIOS):
            b = button(text, check=True)
            b.setStyleSheet("padding: 8px 4px;")
            self.ratios.addButton(b, i)
            grid.addWidget(b, i // 3, i % 3)
        self.ratios.idClicked.connect(self.set_ratio)
        box.addLayout(grid)
        self.angle = Labeled("יישור וסיבוב", -450, 450)
        self.angle._write = lambda v: self.angle.number.setText(f"\u200e{v / 10:.1f}°")
        self.angle.moved.connect(self.set_angle)
        self.angle.settled.connect(self.commit)
        box.addWidget(self.angle)
        box.addWidget(button("סיבוב ימינה ב-90 מעלות", "turn", act=lambda: self.reshape(edits.turn_right)))
        box.addWidget(button("היפוך ימין ושמאל", "flip", act=lambda: self.reshape(edits.flip_geometry)))
        box.addWidget(button("כל התמונה, בלי חיתוך", "fit", act=lambda: self.reset_crop(True)))
        box.addWidget(button("חזרה לחיתוך המוצע", "reset", act=lambda: self.reset_crop(False)))
        note = QLabel("גוררים את המסגרת כדי להזיז, ואת הריבועים כדי לשנות גודל.")
        note.setObjectName("quiet")
        note.setWordWrap(True)
        box.addWidget(note)
        box.addStretch()
        return page

    def _outline(self):
        page, box = self._page()
        note = QLabel("האדום הוא מה שהתוכנה מזהה כחרק. קו על חלק שחסר משלים את כולו.")
        note.setWordWrap(True)
        box.addWidget(note)
        pair = QHBoxLayout()
        self.fix_mode = QButtonGroup(self)
        for i, (text, shape) in enumerate((("להוסיף", "brush"), ("להוריד", "erase"))):
            b = button(text, shape, check=True)
            self.fix_mode.addButton(b, i)
            pair.addWidget(b)
        self.fix_mode.button(0).setChecked(True)
        self.fix_mode.idClicked.connect(lambda _i: self.refresh_canvas())
        box.addLayout(pair)
        self.fix_size = Labeled("גודל המברשת", 1, 150, zero=20, steps=True)
        self.fix_size.set(20)
        self.fix_size.moved.connect(lambda _v: self.refresh_canvas())
        box.addWidget(self.fix_size)
        self.fix_apply = button("עדכון הסימון", "refresh", main=True, act=self.apply_fix)
        self.fix_undo = button("ביטול הקו האחרון", "undo", act=self.undo_fix)
        self.fix_reset = button("חזרה לסימון האוטומטי", "reset", act=self.reset_fix)
        for b in (self.fix_apply, self.fix_undo, self.fix_reset):
            box.addWidget(b)
        more = QLabel("התיקון חל על כל ארבע הגרסאות.")
        more.setObjectName("quiet")
        box.addWidget(more)
        box.addStretch()
        return page

    def _dust(self):
        page, box = self._page()
        note = QLabel("לוחצים על נקודת אבק או כתם קטן, והוא מתכסה במה שלידו. לחיצה על עיגול קיים מבטלת אותו.")
        note.setWordWrap(True)
        box.addWidget(note)
        self.spot_size = Labeled("גודל", 2, 60, zero=10, steps=True)
        self.spot_size.set(10)
        self.spot_size.moved.connect(lambda _v: self.refresh_canvas())
        box.addWidget(self.spot_size)
        self.spot_undo = button("ביטול הנקודה האחרונה", "undo", act=lambda: self.set_spots(self.shot.spots[:-1]))
        self.spot_clear = button("הסרת כל התיקונים", "reset", act=lambda: self.set_spots([]))
        box.addWidget(self.spot_undo)
        box.addWidget(self.spot_clear)
        more = QLabel("העיגול צריך להיות קצת יותר גדול מהכתם. הניקוי חל על כל ארבע הגרסאות.")
        more.setObjectName("quiet")
        more.setWordWrap(True)
        box.addWidget(more)
        box.addStretch()
        return page

    def _paint(self):
        page, box = self._page()
        self.paint_title = QLabel("אזור חדש")
        self.paint_title.setObjectName("look")
        box.addWidget(self.paint_title)
        note = QLabel("האדום הוא מה שייערך.\nגלגלת מגדילה, גרירה ימנית מזיזה.")
        note.setObjectName("quiet")
        note.setWordWrap(True)
        box.addWidget(note)
        pair = QHBoxLayout()
        self.pen_mode = QButtonGroup(self)
        for i, (text, shape) in enumerate((("מברשת", "brush"), ("מחק", "erase"))):
            b = button(text, shape, check=True)
            self.pen_mode.addButton(b, i)
            pair.addWidget(b)
        self.pen_mode.button(0).setChecked(True)
        self.pen_mode.idClicked.connect(lambda _i: self.refresh_canvas())
        box.addLayout(pair)
        self.pen_size = Labeled("גודל המברשת", 1, 250, zero=50, steps=True)
        self.pen_size.set(50)
        self.pen_size.moved.connect(lambda _v: self.refresh_canvas())
        self.pen_soft = Labeled("רכות הקצה", 0, 60)
        self.pen_soft.moved.connect(self.set_soft)
        box.addWidget(self.pen_size)
        box.addWidget(self.pen_soft)
        self.pen_sample = button("העתקת מראה ממקום אחר", "dropper", tip="לוחצים על מקום בתמונה. אפשר גם Alt ולחיצה", check=True, act=lambda: self.set_sampling(self.pen_sample.isChecked()))
        self.pen_note = QLabel()
        self.pen_note.setObjectName("quiet")
        self.pen_note.setWordWrap(True)
        self.pen_snap = button("להיצמד לקצוות", "magnet", tip="כל קו חדש מצטמצם לבד לחלק שציירו עליו. קווים קיימים לא משתנים", check=True, act=lambda: self.set_snap(self.pen_snap.isChecked()))
        for x in (self.pen_sample, self.pen_note, self.pen_snap):
            box.addWidget(x)
        self.pen_undo = button("ביטול הקו האחרון", "undo", act=self.undo_stroke)
        self.pen_done = button("סיום הציור", "check", main=True, act=lambda: self.finish_paint(True))
        for b in (self.pen_undo, self.pen_done, button("יציאה בלי לשמור", "back", act=lambda: self.finish_paint(False))):
            box.addWidget(b)
        box.addStretch()
        return page

    # ---- opening

    def open(self, shot, look, edit):
        """edit is changed in place, so the window always holds the current one."""
        if shot is not self.shot or look != self.look:
            self.selected, self.tab, self.painting = "insect", 0, None
            self.fix_strokes = list(shot.fix)
            self.snapped = {}
            self.tabs.button(0).setChecked(True)
            self.past, self.future = [], []
        self.shot, self.look, self.edit = shot, look, edit
        self.saved = copy.deepcopy(edit)
        self.title.setText(f"{LOOKS[look].name} · \u2068{shot.path.stem}\u2069")
        self.load_layers()

    def load_layers(self):
        s = self.shot
        self.live = (*s.views[self.look], s.alpha)
        self.sharp = self.sharp_original = None
        self.extra, self.fine_extra, self.extra_failed = {}, None, False
        self.sharp_failed = False
        k = min(1, LIVE_WIDTH / s.alpha.shape[1])
        size = round(s.alpha.shape[1] * k), round(s.alpha.shape[0] * k)
        self.small = tuple(cv2.resize(x, size, interpolation=cv2.INTER_AREA) for x in self.live)
        self._keep_extra(s.extra.get(self.look))
        self.full = edits.compose(*self.small, self.edit, self.shot.spots, self.extra.get("small"))
        self.canvas.fit()
        self.refresh()
        self.render()

    def _keep_extra(self, pair):
        if pair:
            self.extra = {"live": pair, "small": tuple(cv2.resize(x, self.small[2].shape[::-1], interpolation=cv2.INTER_AREA) for x in pair)}

    def load_extra(self, pair, fine):
        """The looks that copied areas need; until they come such an area only shows its slider values."""
        self._keep_extra(pair)
        self.fine_extra = fine
        if self.edit.copies:
            self.render()

    def load_sharp(self, layers):
        self.sharp, self.sharp_original = tuple(layers[:3]), layers[3]
        self.calm.start()
        if self.comparing:
            self.refresh_canvas()

    # ---- history

    def commit(self):
        if self.edit is None or self.edit == self.saved:
            return
        self.past.append(self.saved)
        del self.past[:-60]
        self.future.clear()
        self.saved = copy.deepcopy(self.edit)
        self.changed.emit()
        self.refresh_history()

    def _restore(self, take, give):
        if not take or self.painting:
            return
        give.append(self.saved)
        state = take.pop()
        self.edit.__dict__.update(copy.deepcopy(state).__dict__)
        self.saved = copy.deepcopy(state)
        if self.edit.area(self.selected).id != self.selected:
            self.selected = "insect"
        self.changed.emit()
        self.refresh()
        self.render()

    def undo(self):
        if self.painting:
            self.undo_stroke()
        elif self.tab == 2:
            self.undo_fix()
        elif self.tab == 3:
            if self.shot.spots:
                self.set_spots(self.shot.spots[:-1])
        else:
            self.commit()
            self._restore(self.past, self.future)

    def redo(self):
        self._restore(self.future, self.past)

    # ---- changes

    def current(self):
        return self.edit.area(self.selected)

    def set_value(self, key, v):
        area = self.current()
        area.values[key], area.on = v, True
        self.render()
        self.refresh_rows()

    def reset_area(self):
        self.current().base, self.current().source = "", ()
        self.current().values.update(dict.fromkeys(edits.KEYS, 0))
        self.commit()
        self.refresh()
        self.render()

    def choose(self, name):
        self.selected, self.sampling = name, False
        self.eye_pick.setChecked(name == "eye" and not self.edit.eyes_sure)  # a guess is shown for approval
        self.refresh()

    def toggle(self, name):
        a = self.edit.area(name)
        a.on = not a.on
        self.commit()
        self.refresh()
        self.render()

    def remove(self, name):
        self.edit.areas = [a for a in self.edit.areas if a.id != name]
        if self.selected == name:
            self.selected = "insect"
        self.commit()
        self.refresh()
        self.render()

    def pick(self, x, y):
        self.pick_spot(x, y) if self.tab == 3 else self.pick_eye(x, y)

    def pick_eye(self, x, y):
        eyes = self.edit.eyes
        like = eyes[self.canvas.eye_at] if self.edit.eyes_sure and 0 <= self.canvas.eye_at < len(eyes) else None
        r = (like.rx + like.ry) / 2 if like else self.shot.eye_rough   # a second eye is usually like the first
        new = edits.Eye(*subject.fit_eye(self.shot.original / np.float32(255), x, y, r))
        self.edit.eyes = eyes + [new] if self.edit.eyes_sure else [new]   # the first click replaces the guess
        self.edit.eyes_sure = True
        self.canvas.eye_at = len(self.edit.eyes) - 1
        self.commit()
        self.refresh()
        self.show_eye_hint(True)
        self.render()

    def eye_dragged(self):
        self.edit.eyes_sure = True
        e = self.edit.eyes[self.canvas.eye_at]
        self.eye_size.set((e.rx + e.ry) * 500)
        self.render()

    def drop_eye(self):
        i = self.canvas.eye_at
        self.edit.eyes = [e for n, e in enumerate(self.edit.eyes) if n != i]
        self.edit.eyes_sure, self.canvas.eye_at = True, max(len(self.edit.eyes) - 1, 0)
        self.commit()
        self.refresh()
        self.render()

    def pick_spot(self, x, y):
        spots, (h, w) = self.shot.spots, self.small[2].shape
        hit = [s for s in spots if np.hypot(s.x - x, (s.y - y) * h / w) < s.r]
        if hit:
            self.set_spots([s for s in spots if s is not hit[-1]])
        else:
            self.set_spots(spots + [edits.make_spot(self.shot.original, x, y, self.spot_size.slider.value() / 1000, spots)])

    def set_spots(self, spots):
        self.shot.spots = list(spots)
        self.spots_changed.emit()
        self.refresh_buttons()
        self.refresh_canvas()
        self.render()

    def show_eye_hint(self, on):
        if not self.busy:
            self.status.setText("" if not on else "גוררים את האליפסה או את הנקודות שלה כדי להתאים. לחיצה במקום אחר מוסיפה עין."
                                if self.edit.eyes_sure else "זה ניחוש. אם הוא לא על העין, לוחצים עליה.")
        self.refresh_canvas()

    def set_eye_size(self, v):
        if not 0 <= self.canvas.eye_at < len(self.edit.eyes):
            return
        e = self.edit.eyes[self.canvas.eye_at]
        k = v / 500 / max(e.rx + e.ry, 1e-4)
        e.rx, e.ry = e.rx * k, e.ry * k
        self.refresh_canvas()
        self.render()

    def set_rect(self, rect):
        self.edit.geometry.rect = tuple(rect)
        self.commit()

    def turned(self):
        h, w = self.live[2].shape
        return edits.turned_size((w, h), self.edit.geometry)

    def set_ratio(self, i):
        g, (w, h) = self.edit.geometry, self.turned()
        g.ratio = RATIOS[i][0]
        value = self.ratio_value()
        if value:
            g.rect = edits.shrink_to_fit(edits.with_ratio(g.rect, value, (w, h)), g.angle, (w, h))
        self.commit()
        self.refresh_canvas()

    def ratio_value(self):
        key, (w, h) = self.edit.geometry.ratio, self.turned()
        if key == "free":
            return None
        if key == "original":
            return w / h
        a, b = map(int, key.split(":"))
        return a / b

    def set_angle(self, v):
        g = self.edit.geometry
        g.angle = v / 10
        g.rect = edits.shrink_to_fit(g.rect, g.angle, self.turned())
        self.refresh_canvas()

    def reshape(self, change):
        g = self.edit.geometry
        change(g)
        if change is edits.turn_right and g.ratio not in ("free", "original"):
            g.ratio = "free"
        self.commit()
        self.refresh()

    def reset_crop(self, whole):
        g = edits.Geometry() if whole else edits.Geometry(tuple(self.shot.suggest(self.look)), ratio="free")
        self.edit.geometry = g
        self.commit()
        self.refresh()

    # ---- painted areas

    def start_copy(self):
        self.start_paint(None)
        self.set_sampling(True)

    def set_sampling(self, on):
        self.sampling = on
        if not self.busy:
            self.status.setText("לוחצים על המקום שממנו להעתיק." if on else "")
        self.refresh()

    def take_sample(self, x, y):
        area = self.painting or self.current()
        if not area.manual:
            return
        h, w = self.live[2].shape
        inside = self.live[2][min(int(y * h), h - 1), min(int(x * w), w - 1)] / 255
        if not area.base:
            area.snap, area.soft = True, 0.      # another look needs a close outline; it can be turned off
            for s in area.strokes:
                s.snap = not s.erase
        area.base, values = edits.sample(self.edit, x, y, inside, area.id)
        area.values.update(values)
        area.source = float(x), float(y)
        self.outline(area)
        area.on, self.sampling = True, False
        if self.painting:
            self.status.setText("הועתק. מציירים על החלק שצריך לקבל את אותה עריכה, ואז מסיימים." if not area.strokes else "הועתק. לחיצה על סיום הציור מחילה את העריכה.")
        else:
            self.status.setText("הועתק.")
            self.commit()
        self.refresh()
        self.render()

    def set_snap(self, on):
        if self.painting:
            self.painting.snap = on
            self.painting.soft = 0. if on else edits.Area("", "").soft
            self.refresh()

    def outline(self, area):
        """The area's mask, stroke by stroke in their order. Strokes that snap are drawn in to their edges."""
        area.shape = ""
        if not any(s.snap for s in area.strokes):
            return
        size = self.shot.original.shape[1::-1]
        k = min(1, edits.MASK_WIDTH / size[0])
        small = round(size[0] * k), round(size[1] * k)
        mask = np.zeros(small[::-1], np.float32)
        for s in area.strokes:
            if s.snap:
                key = tuple(s.points), s.size
                if key not in self.snapped:
                    m = subject.snap(self.shot.original, edits.paint([s], size))
                    self.snapped[key] = (np.clip(cv2.resize(m, small, interpolation=cv2.INTER_AREA), 0, 1) * 255 + .5).astype(np.uint8)
                mask = np.maximum(mask, self.snapped[key] / np.float32(255))
            else:
                m = edits.paint([edits.Stroke(s.points, s.size)], small)
                mask = mask * (1 - m) if s.erase else np.maximum(mask, m)
        area.shape = edits.pack(mask)

    def match_light(self):
        area = self.current()
        now = edits.compose(*self.small, self.edit, self.shot.spots, self.extra.get("small"))
        value = edits.match_light(self.edit, area, now)
        area.on = True
        self.sliders["light"].slider.setValue(value)
        self.commit()
        self.status.setText("הבהירות הגיעה לקצה הסרגל." if abs(value) == 100 else "הבהירות הותאמה.")

    @staticmethod
    def describe(area):
        if not area.base:
            return ""
        names = {k: n for k, n, _ in SLIDERS}
        parts = [f"{names[k]} \u200e{v:+d}" for k, v in area.values.items() if v]
        return "עריכה כמו של " + {"insect": "החרק", "background": "הרקע"}[area.base] + ("" if not parts else ": " + ", ".join(parts))

    def start_paint(self, name):
        self.sampling = False
        if name is None:
            n = 1 + max([int(a.id[1:]) for a in self.edit.areas if a.manual], default=0)
            self.painting = edits.Area(f"m{n}", f"אזור {n}")
            self.painting.values["light"] = 25
        else:
            self.painting = copy.deepcopy(self.edit.area(name))
        self.paint_title.setText("אזור חדש" if name is None else self.painting.name)
        self.pen_soft.set(self.painting.soft * 1000)
        self.pen_snap.setChecked(self.painting.snap)
        self.pen_mode.button(0).setChecked(True)
        self.refresh()

    def add_stroke(self, stroke):
        if self.painting:
            stroke.snap = self.painting.snap and not stroke.erase
            self.painting.strokes.append(stroke)
            self.outline(self.painting)
        else:
            self.fix_strokes.append(stroke)
        self.refresh_canvas()
        self.refresh_buttons()

    def undo_stroke(self):
        if self.painting and self.painting.strokes:
            self.painting.strokes.pop()
            self.outline(self.painting)
            self.refresh_canvas()
            self.refresh_buttons()

    def resize_brush(self, way):
        size = self.pen_size if self.painting else {2: self.fix_size, 3: self.spot_size}.get(self.tab)
        if size:
            size.step(way)

    def set_soft(self, v):
        if self.painting:
            self.painting.soft = v / 1000
            self.refresh_canvas()

    def finish_paint(self, keep):
        area, self.painting = self.painting, None
        self.sampling = False
        self.status.setText("")
        if keep and area.strokes:
            if any(a.id == area.id for a in self.edit.areas):
                self.edit.areas = [area if a.id == area.id else a for a in self.edit.areas]
            else:
                self.edit.areas.append(area)
            self.selected = area.id
            self.commit()
        self.refresh()
        self.render()

    # ---- the insect's outline

    def apply_fix(self):
        if self.fix_strokes != self.shot.fix:
            self.fix_wanted.emit(list(self.fix_strokes))

    def undo_fix(self):
        if self.fix_strokes and not self.busy:
            self.fix_strokes.pop()
            self.refresh_canvas()
            self.refresh_buttons()

    def reset_fix(self):
        self.fix_strokes = []
        self.apply_fix()
        self.refresh_canvas()
        self.refresh_buttons()

    def set_busy(self, busy, text=""):
        self.busy = busy
        self.status.setText(text)
        self.refresh_buttons()

    # ---- showing

    def open_tab(self, i):
        self.tab, self.painting, self.sampling = i, None, False
        self.eye_pick.setChecked(False)
        self.refresh()

    def compare(self, on):
        self.comparing = on
        self.refresh_canvas()

    def render(self):
        """Compose off the window's thread; while one runs, only the newest request waits."""
        self.calm.start()
        if self.running:
            self.stale = True
            return
        self._start(self.small, False)

    def render_sharp(self):
        if self.running:
            self.calm.start()
        elif self.edit is not None:
            self._start(self.sharp or self.live, True)      # whatever is ready

    def _start(self, layers, sharp):
        self.stale = False
        extra = self.fine_extra if layers is self.sharp else self.extra.get("small" if layers is self.small else "live")
        job = self.running = _Compose(layers, copy.deepcopy(self.edit), list(self.shot.spots), extra, sharp, lambda: self.stale)
        job.done.ready.connect(self._rendered)
        self.pool.start(job)

    def _rendered(self, job, rgb):
        self.running = None
        if rgb is not None and any(job.layers is x for x in (self.small, self.live, self.sharp)):
            self.full = rgb
            self.refresh_canvas()
        if self.stale:
            self._start(self.small, False)

    def refresh(self):
        if self.edit is None:
            return
        self.pages.setCurrentIndex(4 if self.painting else self.tab)
        self.tabs.button(self.tab).setChecked(True)
        for b in self.tabs.buttons():
            b.setEnabled(not self.painting)
        self.refresh_rows()
        area = self.current()
        for key, s in self.sliders.items():
            s.set(area.values[key])
        self.eye_row.setVisible(self.selected == "eye")
        i = self.canvas.eye_at = min(self.canvas.eye_at, max(len(self.edit.eyes) - 1, 0))
        if self.edit.eyes:
            self.eye_size.set((self.edit.eyes[i].rx + self.edit.eyes[i].ry) * 500)
        self.eye_size.setEnabled(bool(self.edit.eyes))
        self.eye_drop.setEnabled(bool(self.edit.eyes))
        self.repaint_button.setVisible(area.manual)
        self.area_title.setVisible(area.manual)
        self.area_title.setText(f"{area.name}, האזור שנבחר:")
        self.copy_button.setVisible(area.manual)
        self.copy_note.setVisible(bool(area.manual and area.base))
        self.copy_note.setText(self.describe(area))
        self.match_button.setVisible(bool(area.manual and area.source))
        for b in (self.copy_button, self.pen_sample):
            b.setChecked(self.sampling)
        if self.painting:
            self.pen_snap.setChecked(self.painting.snap)
            self.pen_soft.set(self.painting.soft * 1000)
            self.pen_note.setText(self.describe(self.painting))
            self.pen_note.setVisible(bool(self.painting.base))
        g = self.edit.geometry
        self.angle.set(g.angle * 10)
        self.ratios.button([k for k, _ in RATIOS].index(g.ratio)).setChecked(True)
        self.refresh_history()
        self.refresh_buttons()
        self.refresh_canvas()

    def refresh_history(self):
        self.undo_button.setEnabled(bool(self.past) or bool(self.painting) or self.tab in (2, 3))
        self.redo_button.setEnabled(bool(self.future) and not self.painting and self.tab < 2)

    def refresh_buttons(self):
        self.save_button.setEnabled(not self.painting and not self.busy)
        self.pen_done.setEnabled(bool(self.painting and self.painting.strokes))
        self.pen_undo.setEnabled(bool(self.painting and self.painting.strokes))
        for b in (self.spot_undo, self.spot_clear):
            b.setEnabled(bool(self.shot and self.shot.spots))
        self.fix_undo.setEnabled(bool(self.fix_strokes) and not self.busy)
        self.fix_apply.setEnabled(bool(self.shot) and self.fix_strokes != self.shot.fix and not self.busy)
        self.fix_reset.setEnabled(bool(self.shot and self.shot.fix or self.fix_strokes) and not self.busy)

    def refresh_rows(self):
        ids = [a.id for a in self.edit.areas]
        if list(self.row_of) != ids:
            for name in [n for n in self.row_of if n not in ids]:
                row = self.row_of.pop(name)
                self.rows.removeWidget(row)
                row.hide()
                row.deleteLater()
            for a in self.edit.areas:
                if a.id not in self.row_of:
                    self.row_of[a.id] = AreaRow(a, self.choose, self.toggle, self.remove)
                    self.rows.addWidget(self.row_of[a.id])
        for a in self.edit.areas:
            self.row_of[a.id].show_area(a, a.id == self.selected)

    def refresh_canvas(self):
        if self.edit is None or self.small is None:
            return
        c, g = self.canvas, self.edit.geometry
        c.under = None
        c.sampling, c.can_sample = self.sampling, bool(self.painting)
        source = self.full
        if self.comparing:
            source = self.shot.original if self.sharp_original is None else self.sharp_original
        if self.painting:
            c.set_mode("paint")
            c.brush, c.erase = self.pen_size.slider.value() / 1000, self.pen_mode.checkedId() == 1
            c.show_picture(source)
            c.under = self._tint(edits.area_mask(self.painting, self.edit, self.live[2].shape[::-1]))
        elif self.tab == 2:
            c.set_mode("paint")
            c.brush, c.erase = self.fix_size.slider.value() / 1000, self.fix_mode.checkedId() == 1
            c.show_picture(source)
            if not self.comparing:
                m = self.small[2].astype(np.float32) / 255
                new = self.fix_strokes[len(self.shot.fix):] if self.fix_strokes[:len(self.shot.fix)] == self.shot.fix else self.fix_strokes
                size = m.shape[::-1]
                add = edits.paint(new, size)
                off = edits.paint([edits.Stroke(s.points, s.size, not s.erase) for s in new], size)
                c.under = self._tint(np.maximum(m * (1 - off), add))
        elif self.tab == 3:
            c.set_mode("spot")
            c.spots, c.brush = self.shot.spots, self.spot_size.slider.value() / 500
            c.show_picture(source)
        elif self.tab == 1:
            c.set_mode("crop")
            c.rect, c.angle, c.shape_size, c.ratio = g.rect, g.angle, self.turned(), self.ratio_value()
            c.show_picture(edits.straighten(source, g))
        elif self.sampling:
            c.set_mode("sample")
            c.show_picture(source)
        elif self.selected == "eye" and self.eye_pick.isChecked():
            c.set_mode("eye")
            c.eyes = self.edit.eyes
            c.show_picture(source)
        else:
            c.set_mode("view")
            c.show_picture(edits.place(source, g))
        self.fit_button.setEnabled(c.mode != "crop")
        self.side_button.setEnabled(c.mode != "crop")
        self._refresh_before()
        c.update()

    def _refresh_before(self):
        """The original beside the edited photo, with the same crop and angle."""
        c, g = self.canvas, self.edit.geometry
        on = self.side_button.isChecked() and c.mode != "crop"
        photo = self.shot.original if self.sharp_original is None else self.sharp_original
        key = on and (id(photo), c.mode == "view", repr(g))
        if key and key != self.before_key:
            self.before.show_picture(edits.place(photo, g) if c.mode == "view" else photo)
        self.before_key = key
        self.before.setVisible(on)
        self.before.label, c.label = ("לפני", "אחרי") if on else ("", "")
        self.before.follow(c)

    @staticmethod
    def _tint(mask):
        h, w = mask.shape
        rgba = np.zeros((h, w, 4), np.uint8)
        rgba[..., 0], rgba[..., 1], rgba[..., 2] = 255, 50, 50
        rgba[..., 3] = (np.clip(mask, 0, 1) * 125).astype(np.uint8)
        return QPixmap.fromImage(QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy())
