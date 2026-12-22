"""The desktop window: drop photos, choose one of four versions, save."""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QRunnable, QSettings, QSize, Qt, QThreadPool, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QButtonGroup, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressBar, QPushButton,
                               QSizePolicy, QStackedWidget, QVBoxLayout, QWidget)

from . import files, subject
from .looks import LOOKS, crop_box
from .session import Session, cut

ASSETS = Path(__file__).parent / "assets"
YELLOW = "#f0c93a"
ABOUT = {
    "natural": "קרוב למקור. החרק קצת יותר בהיר וחד, הרקע כמעט לא משתנה.",
    "drama": "הרקע כהה ורגוע יותר, אבל לא שחור לגמרי. החרק נשאר מואר.",
    "rich": "צבעים חזקים יותר בחרק וברקע, בלי לשנות את הגוון שלהם.",
    "closeup": "חיתוך צמוד סביב העין, עם דגש על פרטים בחלק שבפוקוס.",
}
STYLE = f"""
QMainWindow, QDialog {{ background: #1c1c1c; }}
QWidget {{ color: #ededed; font-size: 15px; }}
#side {{ background: #262626; }}
#title {{ font-size: 24px; font-weight: 600; }}
#look {{ font-size: 18px; font-weight: 600; }}
#quiet {{ color: #c4c4c4; }}
#note {{ background: #4a3f17; border-radius: 6px; padding: 10px 14px; }}
QPushButton {{ background: transparent; border: 1px solid #5c5c5c; border-radius: 6px; padding: 9px 14px; }}
QPushButton:hover {{ background: #383838; }}
QPushButton:focus {{ border: 1px solid #ffffff; }}
QPushButton:disabled {{ color: #8a8a8a; border-color: #444444; }}
QPushButton:checked {{ background: {YELLOW}; color: #1c1c1c; border-color: {YELLOW}; }}
QPushButton#main {{ background: {YELLOW}; color: #1c1c1c; border-color: {YELLOW}; font-size: 16px; font-weight: 600; }}
QPushButton#main:hover {{ background: #ffdc5a; }}
QPushButton#main:disabled {{ background: #4a4a4a; color: #a8a8a8; border-color: #4a4a4a; }}
QListWidget {{ background: transparent; border: 0; outline: 0; }}
QListWidget::item {{ border: 2px solid transparent; border-radius: 4px; padding: 2px; }}
QListWidget::item:selected {{ border: 2px solid {YELLOW}; background: #333333; }}
QProgressBar {{ background: #333333; border: 0; border-radius: 3px; max-height: 6px; }}
QProgressBar::chunk {{ background: {YELLOW}; border-radius: 3px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #6a6a6a; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; height: 0; }}
QMenuBar {{ background: #333333; }} QMenuBar::item:selected, QMenu::item:selected {{ background: #505050; }}
QMenu {{ background: #333333; }}
"""


def pixmap(rgb) -> QPixmap:
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy())


def list_icon(pic) -> QIcon:
    icon = QIcon(pic)
    icon.addPixmap(pic, QIcon.Mode.Selected)  # no blue tint over the chosen photo
    return icon


class Signals(QObject):
    step = Signal(object, str, object)
    done = Signal(object, object)
    failed = Signal(object, str)


class Job(QRunnable):
    """Runs work(report) off the window's thread; every signal carries the job's key."""

    def __init__(self, key, work):
        super().__init__()
        self.key, self.work, self.signals = key, work, Signals()
        self.setAutoDelete(False)

    def run(self):
        try:
            result = self.work(lambda name, value=None: self.signals.step.emit(self.key, name, value))
        except MemoryError:
            self.signals.failed.emit(self.key, "אין מספיק זיכרון פנוי. כדאי לסגור תוכנות אחרות ולנסות שוב.")
        except Exception as e:
            traceback.print_exc()
            self.signals.failed.emit(self.key, str(e) or type(e).__name__)
        else:
            self.signals.done.emit(self.key, result)


class Photo(QWidget):
    """A picture that keeps its proportions, reports clicks as shares of the picture, and can mark the eye."""
    clicked = Signal(float, float)
    opened = Signal()

    def __init__(self, name="", parent=None):
        super().__init__(parent)
        self.pic, self.mark = None, None
        self.setAccessibleName(name)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(120, 80)

    def show_picture(self, pic):
        self.pic = pic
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
        area, ratio = self.area(), self.devicePixelRatioF()
        small = self.pic.scaled(area.size().toSize() * ratio, Qt.AspectRatioMode.IgnoreAspectRatio,
                                Qt.TransformationMode.SmoothTransformation)
        p.drawPixmap(area, small, QRectF(small.rect()))
        if self.mark:
            at = QPointF(area.x() + self.mark[0] * area.width(), area.y() + self.mark[1] * area.height())
            for color, width in (("#000000", 5), (YELLOW, 2.5)):
                p.setPen(QPen(QColor(color), width))
                p.drawEllipse(at, 9, 9)

    def mousePressEvent(self, e):
        area = self.area()
        if e.button() == Qt.MouseButton.LeftButton and area.contains(e.position()):
            self.clicked.emit((e.position().x() - area.x()) / area.width(), (e.position().y() - area.y()) / area.height())

    def mouseDoubleClickEvent(self, e):
        self.opened.emit()


class Card(QPushButton):
    """One of the four versions."""
    opened = Signal()

    def __init__(self, look):
        super().__init__()
        self.setCheckable(True)
        self.setAccessibleName(LOOKS[look].name)
        self.setToolTip("לחיצה כפולה מגדילה")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(f"""QPushButton {{ background: #262626; border: 3px solid #262626; padding: 0; text-align: right; }}
            QPushButton:hover {{ border-color: #6a6a6a; }} QPushButton:focus {{ border-color: #ffffff; }}
            QPushButton:checked {{ background: {YELLOW}; border-color: {YELLOW}; }}""")
        self.photo = Photo(LOOKS[look].name)
        self.photo.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.name = QLabel(LOOKS[look].name)
        self.name.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        box = QVBoxLayout(self)
        box.setContentsMargins(3, 3, 3, 3)
        box.setSpacing(0)
        box.addWidget(self.photo, 1)
        box.addWidget(self.name)
        self.toggled.connect(self.paint_name)
        self.paint_name(False)

    def paint_name(self, on):
        self.name.setStyleSheet(f"padding: 8px 12px; font-size: 16px; color: {'#1c1c1c' if on else '#ededed'};")

    def mouseDoubleClickEvent(self, e):
        self.opened.emit()


class Viewer(QDialog):
    """Large view; hold the button (or Space) to see the original."""

    def __init__(self, title, edited, original, parent):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.edited, self.original = edited, original
        self.photo = Photo(title)
        self.photo.show_picture(edited)
        self.photo.opened.connect(self.accept)
        hold = QPushButton("להחזיק כדי לראות את המקור")
        hold.pressed.connect(lambda: self.photo.show_picture(self.original))
        hold.released.connect(lambda: self.photo.show_picture(self.edited))
        close = QPushButton("סגירה")
        close.clicked.connect(self.accept)
        row = QHBoxLayout()
        row.addWidget(hold)
        row.addStretch()
        row.addWidget(close)
        box = QVBoxLayout(self)
        box.addWidget(self.photo, 1)
        box.addLayout(row)
        hold.setFocus()
        self.resize(parent.size())


class Shot:
    """What the window remembers about each photo in the list."""

    def __init__(self, path):
        self.path = path
        self.original = None    # pixels, small
        self.views = {}         # look -> whole edited picture, small
        self.eye, self.facing = None, 0
        self.found, self.error, self.look = True, None, "natural"
        self.busy, self.stage = False, ""
        self.box = (0, 0, 1, 1)  # where the insect is


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("עורך מאקרו")
        self.setWindowIcon(QIcon(str(ASSETS / "icon.ico")))
        self.setAcceptDrops(True)
        self.resize(1360, 860)
        self.settings = QSettings("MacroEditor", "MacroEditor")
        self.pool = QThreadPool()
        self.pool.setMaxThreadCount(1)  # one photo at a time keeps memory in check
        self.quick = QThreadPool()      # small list pictures, beside the heavy work
        self.quick.setMaxThreadCount(1)
        self.jobs = set()
        self.shots: list[Shot] = []
        self.session = None             # the photo whose full-size data is in memory; used by jobs only
        self.saving = False
        self.pages = QStackedWidget()
        self.pages.addWidget(self._welcome())
        self.pages.addWidget(self._work())
        self.setCentralWidget(self.pages)
        self._menu()

    # ---- layout

    def _menu(self):
        menu = self.menuBar().addMenu("קובץ")
        for text, keys, act in (("הוספת תמונות", QKeySequence.StandardKey.Open, self.pick_files),
                                ("הוספת תיקייה", "Ctrl+Shift+O", self.pick_folder),
                                ("שמירת הגרסה שנבחרה", QKeySequence.StandardKey.Save, self.save),
                                ("יציאה", QKeySequence.StandardKey.Quit, self.close)):
            a = QAction(text, self)
            a.setShortcut(QKeySequence(keys))
            a.triggered.connect(act)
            menu.addAction(a)

    def _welcome(self):
        page = QWidget()
        box = QVBoxLayout(page)
        box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box.setSpacing(14)
        icon = QLabel()
        icon.setPixmap(QPixmap(str(ASSETS / "icon.png")).scaled(128, 128, Qt.AspectRatioMode.KeepAspectRatio,
                                                                Qt.TransformationMode.SmoothTransformation))
        title = QLabel("גוררים לכאן תמונת מאקרו")
        title.setObjectName("title")
        info = QLabel("אפשר לפתוח RAW של Canon, JPEG או TIFF, וגם כמה תמונות יחד.")
        info.setObjectName("quiet")
        pick = QPushButton("בחירת תמונות")
        pick.setObjectName("main")
        pick.clicked.connect(self.pick_files)
        for w in (icon, title, info, pick):
            box.addWidget(w, 0, Qt.AlignmentFlag.AlignHCenter)
        return page

    def _work(self):
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)

        side = QFrame()
        side.setObjectName("side")
        side.setFixedWidth(300)
        box = QVBoxLayout(side)
        box.setContentsMargins(18, 18, 18, 18)
        box.setSpacing(8)
        self.list = QListWidget()
        self.list.setViewMode(QListWidget.ViewMode.IconMode)
        self.list.setIconSize(QSize(104, 70))
        self.list.setGridSize(QSize(122, 84))
        self.list.setMovement(QListWidget.Movement.Static)
        self.list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list.setMinimumHeight(96)
        self.list.setAccessibleName("התמונות שלי")
        self.list.currentRowChanged.connect(self.choose_shot)
        add = QPushButton("הוספת תמונות")
        add.clicked.connect(self.pick_files)
        self.original = Photo("המקור")
        self.original.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.original.setFixedHeight(176)
        self.original.clicked.connect(self.move_eye)
        hint = QLabel("העיגול מסמן את העין. אם הוא לא במקום, לחיצה על העין מזיזה אותו.")
        hint.setObjectName("quiet")
        hint.setWordWrap(True)
        faces = QHBoxLayout()
        faces.setSpacing(6)
        self.faces = QButtonGroup(self)
        for text, value in (("ימינה", 1), ("למצלמה", 0), ("שמאלה", -1)):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setStyleSheet("padding: 8px 4px;")
            self.faces.addButton(b, value + 1)
            faces.addWidget(b)
        self.faces.idClicked.connect(self.turn)
        self.look_name, self.look_text = QLabel(), QLabel()
        self.look_name.setObjectName("look")
        self.look_text.setObjectName("quiet")
        self.look_text.setWordWrap(True)
        self.save_button = QPushButton("שמירת הגרסה")
        self.save_button.setObjectName("main")
        self.save_button.clicked.connect(self.save)
        box.addWidget(self._head("התמונות שלי"))
        box.addWidget(self.list, 1)
        box.addWidget(add)
        box.addSpacing(8)
        box.addWidget(self._head("המקור"))
        box.addWidget(self.original)
        box.addWidget(hint)
        box.addWidget(self._head("לאן החרק מסתכל?"))
        box.addLayout(faces)
        box.addSpacing(8)
        box.addWidget(self.look_name)
        box.addWidget(self.look_text)
        box.addWidget(self.save_button)

        main = QWidget()
        col = QVBoxLayout(main)
        col.setContentsMargins(24, 18, 24, 18)
        col.setSpacing(12)
        title = QLabel("איזו גרסה הכי טובה?")
        title.setObjectName("title")
        self.note = QLabel()
        self.note.setObjectName("note")
        self.note.setWordWrap(True)
        self.note.hide()
        grid = QGridLayout()
        grid.setSpacing(16)
        self.cards, group = {}, QButtonGroup(self)
        for i, look in enumerate(LOOKS):
            c = self.cards[look] = Card(look)
            group.addButton(c)
            c.clicked.connect(lambda _=False, k=look: self.choose_look(k))
            c.opened.connect(lambda k=look: self.enlarge(k))
            grid.addWidget(c, i // 2, i % 2)
        for i in (0, 1):
            grid.setRowStretch(i, 1)
            grid.setColumnStretch(i, 1)
        self.status = QLabel()
        self.status.setObjectName("quiet")
        self.status.setOpenExternalLinks(False)
        self.status.linkActivated.connect(lambda url: QDesktopServices.openUrl(QUrl(url)))
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.hide()
        col.addWidget(title)
        col.addWidget(self.note)
        col.addLayout(grid, 1)
        col.addWidget(self.status)
        col.addWidget(self.bar)
        row.addWidget(side)
        row.addWidget(main, 1)
        return page

    @staticmethod
    def _head(text):
        label = QLabel(text)
        label.setStyleSheet("font-weight: 500;")
        return label

    # ---- adding photos

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.add([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

    def pick_files(self):
        kinds = " ".join(f"*{x} *{x.upper()}" for x in sorted(files.RAW_TYPES | files.IMAGE_TYPES))
        names, _ = QFileDialog.getOpenFileNames(self, "בחירת תמונות", self.settings.value("open", ""), f"תמונות ({kinds})")
        if names:
            self.settings.setValue("open", str(Path(names[0]).parent))
            self.add(names)

    def pick_folder(self):
        name = QFileDialog.getExistingDirectory(self, "בחירת תיקייה", self.settings.value("open", ""))
        if name:
            self.settings.setValue("open", name)
            self.add([name])

    def add(self, paths):
        have = {s.path for s in self.shots}
        new = [p for p in files.collect(paths) if p not in have]
        if not new:
            if not any(p in have for p in files.collect(paths)):
                QMessageBox.information(self, "עורך מאקרו", "לא נמצאו כאן תמונות שאפשר לפתוח.")
            return
        first = len(self.shots)
        for p in new:
            self.shots.append(Shot(p))
            item = QListWidgetItem()
            item.setToolTip(p.name)
            item.setData(Qt.ItemDataRole.AccessibleTextRole, p.name)
            blank = QPixmap(104, 70)
            blank.fill(QColor("#3a3a3a"))
            item.setIcon(list_icon(blank))
            self.list.addItem(item)
            self.start(self.shots[-1], lambda _r, p=p: files.thumbnail(p), lambda *_: None, self.on_thumb, lambda *_: None, self.quick)
        self.pages.setCurrentIndex(1)
        self.list.setCurrentRow(first)

    # ---- background work

    def start(self, key, work, step, done, failed, pool=None):
        job = Job(key, work)
        self.jobs.add(job)
        job.signals.step.connect(step)
        job.signals.done.connect(done)
        job.signals.failed.connect(failed)
        job.signals.done.connect(lambda *_: self.jobs.discard(job))
        job.signals.failed.connect(lambda *_: self.jobs.discard(job))
        (pool or self.pool).start(job)

    def _open(self, shot, report=lambda *a: None):
        """In a job: bring the photo's full data into memory."""
        if self.session is None or self.session.path != shot.path:
            self.session = None  # free the previous photo first
            self.session = Session(shot.path, lambda name, s: report(name, s.small if name == "opened" else None))
        return self.session

    def analyse(self, shot):
        if shot.busy or len(shot.views) == len(LOOKS):
            return
        shot.busy, shot.error, shot.stage = True, None, ""

        def work(report):
            if shot is not self.shot():  # the user has moved on; it will run when chosen again
                return None
            s = self._open(shot, report)
            report("eye", (s.eye, s.found_insect, s.stats.box))
            for look in LOOKS:
                report("view", (look, s.preview(look, cropped=False)))
            return True

        self.start(shot, work, self.on_step, self.on_ready, self.on_failed)

    def on_thumb(self, shot, rgb):
        if rgb is not None:
            pic = pixmap(rgb).scaled(104, 70, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
            self.list.item(self.shots.index(shot)).setIcon(list_icon(pic.copy((pic.width() - 104) // 2, (pic.height() - 70) // 2, 104, 70)))

    def on_step(self, shot, name, value):
        if name == "opened":
            shot.original = (np.clip(value, 0, 1) * 255 + .5).astype(np.uint8)
        elif name == "eye":
            shot.eye, shot.found, shot.box = value
        elif name == "view":
            shot.views[value[0]] = value[1]
        shot.stage = name
        if shot is self.shot():
            self.refresh()

    def on_ready(self, shot, result):
        shot.busy = False
        if shot is self.shot():
            if result is None:
                self.analyse(shot)
            self.refresh()

    def on_failed(self, shot, text):
        shot.busy, shot.error = False, text
        if shot is self.shot():
            self.refresh()

    # ---- choosing

    def shot(self):
        i = self.list.currentRow()
        return self.shots[i] if 0 <= i < len(self.shots) else None

    def choose_shot(self, _row):
        shot = self.shot()
        if shot:
            self.analyse(shot)
            self.refresh()

    def choose_look(self, look):
        if self.shot():
            self.shot().look = look
            self.refresh()

    def move_eye(self, x, y):
        shot = self.shot()
        if shot and shot.eye:
            shot.eye = (x, y)
            self.refresh()

    def turn(self, button):
        if self.shot():
            self.shot().facing = button - 1
            self.refresh()

    def view(self, shot, look):
        """The chosen version, cropped for the current eye and direction."""
        full = shot.views[look]
        return cut(full, crop_box(full.shape[1::-1], shot.box, LOOKS[look], shot.eye, shot.facing))

    def enlarge(self, look):
        shot = self.shot()
        if shot and look in shot.views:
            self.choose_look(look)
            box = crop_box(shot.original.shape[1::-1], shot.box, LOOKS[look], shot.eye, shot.facing)
            Viewer(f"{shot.path.name} - {LOOKS[look].name}", pixmap(self.view(shot, look)), pixmap(cut(shot.original, box)), self).exec()

    def refresh(self):
        shot = self.shot()
        if not shot:
            return
        self.original.show_picture(pixmap(shot.original) if shot.original is not None else None)
        self.original.mark = shot.eye
        self.faces.button(shot.facing + 1).setChecked(True)
        for b in self.faces.buttons():
            b.setEnabled(bool(shot.eye))
        for look, card in self.cards.items():
            card.photo.show_picture(pixmap(self.view(shot, look)) if look in shot.views else None)
            card.setChecked(look == shot.look)
        self.look_name.setText(LOOKS[shot.look].name)
        self.look_text.setText(ABOUT[shot.look])
        self.save_button.setEnabled(shot.look in shot.views and not shot.busy and not self.saving)
        text = shot.error and f"לא הצלחתי לפתוח את {shot.path.name}. {shot.error}"
        if not text and not shot.found:
            text = "לא מצאתי חרק בתמונה, ולכן כל התמונה נערכה כרקע."
        self.note.setText(text or "")
        self.note.setVisible(bool(text))
        if self.saving:
            return
        self.bar.setVisible(shot.busy)
        if shot.busy:
            stage = shot.stage
            words = {"": "פותח את התמונה", "opened": "מחפש את החרק", "found": "מנקה את הקצוות", "eye": "מכין ארבע גרסאות", "view": "מכין ארבע גרסאות"}
            if stage.startswith("download"):
                self.status.setText(f"מוריד את מודל הזיהוי, רק בפעם הראשונה: {stage.split()[1]}%")
                self.bar.setRange(0, 100)
                self.bar.setValue(int(stage.split()[1]))
            else:
                self.status.setText(words.get(stage, ""))
                self.bar.setRange(0, 0)
        else:
            self.status.setText("לחיצה כפולה על גרסה מגדילה אותה." if shot.views else "")

    # ---- saving

    def save(self):
        shot = self.shot()
        if not shot or shot.look not in shot.views or shot.busy or self.saving:
            return
        folder = Path(self.settings.value("save", "") or shot.path.parent)
        start = files.free_name(folder / f"{shot.path.stem} - {LOOKS[shot.look].name}.jpg")
        name, kind = QFileDialog.getSaveFileName(self, "שמירת הגרסה", str(start), "JPEG (*.jpg);;TIFF 16 bit (*.tif)",
                                                 options=QFileDialog.Option.DontConfirmOverwrite)
        if name:
            target = Path(name)
            if target.suffix.lower() not in {".jpg", ".jpeg", ".tif", ".tiff"}:
                target = target.with_name(target.name + (".tif" if "tif" in kind else ".jpg"))
            self.settings.setValue("save", str(target.parent))
            self.save_as(shot, target)

    def save_as(self, shot, target):
        look, eye, facing = shot.look, shot.eye, shot.facing
        self.saving = True
        self.save_button.setEnabled(False)
        self.status.setText(f"שומר את {target.name} בגודל מלא")
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.show()

        def work(report):
            s = self._open(shot)
            s.eye, s.facing = eye, facing
            return s.export_to(look, target, progress=lambda share: report("save", int(share * 100)))

        self.start(shot, work, lambda _s, _n, v: self.bar.setValue(v), self.on_saved, self.on_save_failed)

    def on_saved(self, _shot, path):
        self.saving = False
        self.refresh()
        if not (self.shot() and self.shot().busy):
            url = QUrl.fromLocalFile(str(path.parent)).toString()
            self.status.setText(f'נשמר: {path.name} · <a style="color:{YELLOW}" href="{url}">פתיחת התיקייה</a>')

    def on_save_failed(self, _shot, text):
        self.saving = False
        self.refresh()
        QMessageBox.warning(self, "השמירה נכשלה", text)

    def closeEvent(self, e):
        if self.saving and QMessageBox.question(self, "עורך מאקרו", "עדיין שומר תמונה. לסיים את השמירה ואז לצאת?") != QMessageBox.StandardButton.Yes:
            e.ignore()
            return
        self.hide()
        self.quick.clear()
        self.pool.clear()
        self.pool.waitForDone()
        e.accept()


def main():
    if sys.stderr is None:  # started without a console: keep errors in a file instead
        log = subject.model_path().parent / "log.txt"
        log.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(log, "w", encoding="utf-8", buffering=1)
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MacroEditor.App")  # our icon in the taskbar
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
    app.setStyleSheet(STYLE)
    w = Window()
    w.show()
    if sys.argv[1:]:
        w.add(sys.argv[1:])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
