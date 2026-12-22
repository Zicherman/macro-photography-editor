"""The desktop window: drop photos, choose one of four versions, save."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSettings, QSize, Qt, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QIcon, QKeySequence, QPixmap
from PySide6.QtWidgets import (QApplication, QButtonGroup, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressBar, QScrollArea,
                               QSizePolicy, QStackedWidget, QVBoxLayout, QWidget)

from . import __version__, edits, files, store, subject
from .editor import Editor
from .engine import Engine, open_log
from .looks import LOOKS, crop_box
from .widgets import DARK, YELLOW, Card, Photo, button, icon, list_icon, pixmap

ASSETS = Path(__file__).parent / "assets"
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
QPushButton:pressed {{ background: #6a5a1c; border-color: {YELLOW}; }}
QPushButton:disabled {{ color: #8a8a8a; border-color: #444444; }}
QPushButton:checked {{ background: {YELLOW}; color: #1c1c1c; border-color: {YELLOW}; }}
QPushButton#main {{ background: {YELLOW}; color: #1c1c1c; border-color: {YELLOW}; font-size: 16px; font-weight: 600; }}
QPushButton#main:hover {{ background: #ffdc5a; }}
QPushButton#main:pressed {{ background: #c9a41f; }}
QPushButton#main:disabled {{ background: #4a4a4a; color: #a8a8a8; border-color: #4a4a4a; }}
QListWidget {{ background: transparent; border: 0; outline: 0; }}
QListWidget::item {{ border: 2px solid transparent; border-radius: 4px; padding: 2px; }}
QListWidget::item:selected {{ border: 2px solid {YELLOW}; background: #333333; }}
QProgressBar {{ background: #333333; border: 0; border-radius: 3px; max-height: 6px; }}
QProgressBar::chunk {{ background: {YELLOW}; border-radius: 3px; }}
QSlider {{ min-height: 24px; }}
QSlider::groove:horizontal {{ height: 4px; background: #555555; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 16px; margin: -6px 0; border-radius: 8px; background: {YELLOW}; }}
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus {{ background: #ffffff; }}
QToolTip {{ background: #333333; color: #ededed; border: 1px solid #5c5c5c; padding: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar::handle:vertical {{ background: #6a6a6a; border-radius: 5px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ background: none; height: 0; }}
QMenuBar {{ background: #333333; }} QMenuBar::item:selected, QMenu::item:selected {{ background: #505050; }}
QMenu {{ background: #333333; }}
"""


class Signals(QObject):
    done = Signal(object, object)


class Thumb(QRunnable):
    """Reads one small list picture off the window's thread."""

    def __init__(self, shot):
        super().__init__()
        self.shot, self.signals = shot, Signals()
        self.setAutoDelete(False)

    def run(self):
        self.signals.done.emit(self.shot, files.thumbnail(self.shot.path))


class Shot:
    """What the window remembers about each photo in the list."""

    def __init__(self, path):
        self.path = path
        self.original = None    # pixels, small
        self.alpha = None       # where the insect is
        self.views = {}         # look -> (insect, background), small
        self.extra = {}         # look -> the whole photo as (insect, background); only for versions with a copied area
        self.edits = {}         # look -> Edit, once it was opened for editing
        self.fix = []           # strokes that correct the insect's outline
        self.eye, self.facing = None, 0
        self.eye_shape, self.eye_sure = None, False
        self.eye_rough = .03    # expected radius, for fitting an ellipse to a click
        self.spots = []         # small flaws to cover, in all versions
        self.frame = (0, 0, 1, 1)
        self.found, self.error, self.look = True, None, "natural"
        self.busy, self.stage = False, ""
        self.pictures = {}      # look -> finished pixmap for the cards
        self.__dict__.update(store.load(path) or {})

    def remember(self):
        used = self.edits or self.eye_sure or self.facing or self.fix or self.spots or self.look != "natural"
        store.save(self.path, {k: getattr(self, k) for k in ("look", "eye", "eye_shape", "eye_sure", "facing", "fix", "spots", "edits")} if used else None)

    def forget(self):
        self.edits, self.fix, self.spots, self.pictures = {}, [], [], {}
        self.eye, self.eye_shape, self.eye_sure, self.facing, self.look = None, None, False, 0, "natural"
        self.views, self.extra, self.error = {}, {}, None
        self.remember()

    def suggest(self, look):
        return crop_box(self.alpha.shape[::-1], self.frame, LOOKS[look], self.eye, self.facing)

    def picture(self, look):
        if look not in self.views or self.alpha is None:
            return None
        if look not in self.pictures:
            e = self.edits.get(look)
            whole = edits.compose(*self.views[look], self.alpha, e, self.spots, self.extra.get(look))
            self.pictures[look] = pixmap(edits.place(whole, e.geometry if e else edits.Geometry(self.suggest(look))))
        return self.pictures[look]


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"עורך מאקרו \u200e{__version__}")
        self.setWindowIcon(QIcon(str(ASSETS / "icon.ico")))
        self.setAcceptDrops(True)
        room = self.screen().availableGeometry()
        self.resize(min(1360, room.width() - 40), min(860, room.height() - 60))
        self.settings = QSettings("MacroEditor", "MacroEditor")
        self.engine = Engine(self)
        self.engine.message.connect(self.on_message)
        self.working = None             # (task number, "analyse" or "save", shot)
        self.waiting_save = None
        self.unsaved = set()            # photos whose edits are not on the disk yet
        self.keeper = QTimer(self, singleShot=True, interval=700)
        self.keeper.timeout.connect(self.write_edits)
        self.quick = QThreadPool()      # small list pictures
        self.quick.setMaxThreadCount(1)
        self.thumbs = set()
        self.shots: list[Shot] = []
        self.saving = False
        self.pages = QStackedWidget()
        self.pages.addWidget(self._welcome())
        self.pages.addWidget(self._work())
        self.editor = Editor()
        self.editor.leave.connect(self.close_editor)
        self.editor.save.connect(self.save)
        self.editor.changed.connect(self.edit_changed)
        self.editor.spots_changed.connect(self.spots_changed)
        self.editor.fix_wanted.connect(self.fix_outline)
        self.pages.addWidget(self.editor)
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
        more = self.menuBar().addMenu("עריכה")
        self.forget_action = QAction("מחיקת כל העריכות של התמונה", self)
        self.forget_action.triggered.connect(self.forget_edits)
        more.addAction(self.forget_action)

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
        pick = button("בחירת תמונות", "folder", main=True, act=self.pick_files)
        last = button("המשך מהפעם הקודמת", "refresh", act=lambda: self.add(self.last_photos()))
        last.setVisible(bool(self.last_photos()))
        for w in (icon, title, info, pick, last):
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
        outer = QVBoxLayout(side)
        outer.setContentsMargins(0, 0, 0, 14)
        outer.setSpacing(6)
        inside = QWidget()
        scroll = QScrollArea()
        scroll.setWidget(inside)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: #262626; }")
        box = QVBoxLayout(inside)
        box.setContentsMargins(18, 14, 18, 4)
        box.setSpacing(8)
        self.list = QListWidget()
        self.list.setViewMode(QListWidget.ViewMode.IconMode)
        self.list.setIconSize(QSize(104, 70))
        self.list.setGridSize(QSize(122, 84))
        self.list.setMovement(QListWidget.Movement.Static)
        self.list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.list.setFixedHeight(92)
        self.list.setAccessibleName("התמונות שלי")
        self.list.currentRowChanged.connect(self.choose_shot)
        add = button("הוספת תמונות", "add", act=self.pick_files)
        self.original = Photo("המקור")
        self.original.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.original.setMinimumHeight(120)
        self.original.setMaximumHeight(176)
        self.original.clicked.connect(self.move_eye)
        hint = QLabel("העיגול לא על העין? לוחצים עליה.")
        hint.setObjectName("quiet")
        hint.setWordWrap(True)
        faces = QHBoxLayout()
        faces.setSpacing(6)
        self.faces = QButtonGroup(self)
        for text, value in (("ימינה", 1), ("למצלמה", 0), ("שמאלה", -1)):
            b = button(text, check=True)
            b.setStyleSheet("padding: 8px 4px;")
            self.faces.addButton(b, value + 1)
            faces.addWidget(b)
        self.faces.idClicked.connect(self.turn)
        self.edit_button = button("עריכה ידנית", "edit", act=self.open_editor)
        self.save_button = button("שמירת הגרסה", "save", main=True, act=self.save)
        box.addWidget(self._head("התמונות שלי"))
        box.addWidget(self.list)
        box.addWidget(add)
        box.addSpacing(8)
        box.addWidget(self._head("המקור"))
        box.addWidget(self.original)
        box.addWidget(hint)
        box.addWidget(self._head("לאן החרק מסתכל?"))
        box.addLayout(faces)
        box.addStretch()
        bottom = QVBoxLayout()
        bottom.setContentsMargins(18, 0, 18, 0)
        for x in (self.edit_button, self.save_button):
            bottom.addWidget(x)
        outer.addWidget(scroll, 1)
        outer.addLayout(bottom)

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
            c = self.cards[look] = Card(LOOKS[look].name, ABOUT[look])
            group.addButton(c)
            c.clicked.connect(lambda _=False, k=look: self.choose_look(k))
            c.opened.connect(lambda k=look: (self.choose_look(k), self.open_editor()))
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

    # ---- remembering

    def last_photos(self):
        names = self.settings.value("last", []) or []
        return [n for n in ([names] if isinstance(names, str) else names) if Path(n).is_file()]

    def keep(self, shot=None):
        """Write the photo's edits to the disk soon."""
        shot = shot or self.shot()
        if shot:
            self.unsaved.add(shot)
            self.keeper.start()

    def write_edits(self):
        while self.unsaved:
            self.unsaved.pop().remember()

    def forget_edits(self):
        shot = self.shot()
        if not shot or shot.busy or self.saving:
            return
        if QMessageBox.question(self, "עורך מאקרו", f"למחוק את כל העריכות של {shot.path.name}? הקובץ עצמו לא ישתנה.") != QMessageBox.StandardButton.Yes:
            return
        shot.forget()
        self.unsaved.discard(shot)
        self.pages.setCurrentIndex(1)
        self.next_task()
        self.refresh()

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

    def swap_edited(self, photos, from_folder):
        """Editing a file that was already edited loses quality: offer the original in its place."""
        names, known = [look.name for look in LOOKS.values()], self.settings.value("last", []) or []
        known = [known] if isinstance(known, str) else known
        fine = self.settings.value("edited", []) or []
        fine = [fine] if isinstance(fine, str) else list(fine)
        which = {p: files.original_of(p, names, known) for p in photos if str(p) not in fine}
        edited = {p: source for p, (yes, source) in which.items() if yes}
        if from_folder:      # a folder holds both: only the originals are wanted
            return [p for p in photos if not (p in edited and edited[p] in photos)]
        if not edited:
            return photos
        answer = self.ask_edited(len(edited), all(edited.values()))
        if answer == "anyway":
            self.settings.setValue("edited", (fine + [str(p) for p in edited])[-100:])
            return photos
        if answer == "original":
            return list(dict.fromkeys(edited.get(p) or p for p in photos))
        return [p for p in photos if p not in edited]

    def ask_edited(self, count, have_originals):
        box = QMessageBox(self)
        box.setWindowTitle("עורך מאקרו")
        box.setText("התמונה הזאת כבר נערכה כאן ונשמרה." if count == 1 else f"{count} מהתמונות כבר נערכו כאן ונשמרו.")
        box.setInformativeText("עריכה שנייה על אותו קובץ פוגעת באיכות: חלקים שטושטשו כבר לא חוזרים. עדיף להמשיך מהמקור, והעריכות שלו שמורות."
                               + ("" if have_originals else "\nלא מצאתי את המקור ליד הקובץ. אפשר לבטל ולבחור אותו ביד."))
        first = box.addButton("לפתוח את המקור", QMessageBox.ButtonRole.AcceptRole) if have_originals else None
        anyway = box.addButton("לפתוח בכל זאת", QMessageBox.ButtonRole.DestructiveRole)
        stop = box.addButton("ביטול", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(first or stop)
        box.exec()
        chosen = box.clickedButton()
        return "original" if first and chosen is first else "anyway" if chosen is anyway else ""

    def add(self, paths):
        have = {s.path for s in self.shots}
        found = files.collect(paths)
        wanted = self.swap_edited(found, any(Path(p).is_dir() for p in paths))
        new = [p for p in wanted if p not in have]
        if not new:
            if not found:
                QMessageBox.information(self, "עורך מאקרו", "לא נמצאו כאן תמונות שאפשר לפתוח.")
            elif wanted:       # it is here already: show it
                self.pages.setCurrentIndex(1)
                self.list.setCurrentRow(next(i for i, s in enumerate(self.shots) if s.path == wanted[0]))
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
            job = Thumb(self.shots[-1])
            self.thumbs.add(job)
            job.signals.done.connect(self.on_thumb)
            job.signals.done.connect(lambda *_, job=job: self.thumbs.discard(job))
            self.quick.start(job)
        self.settings.setValue("last", [str(s.path) for s in self.shots][-40:])
        self.list.setFixedHeight(92 if len(self.shots) <= 2 else 176)
        self.pages.setCurrentIndex(1)
        self.list.setCurrentRow(first)

    # ---- background work

    def next_task(self):
        """Give the engine its next task: a save first, otherwise the chosen photo."""
        if self.working:
            return
        shot = self.shot()
        if self.waiting_save:
            saved, args = self.waiting_save
            self.waiting_save = None
            self.working = (self.engine.send("save", path=saved.path, fix=saved.fix, **args), "save", saved)
        elif shot and not shot.error and len(shot.views) < len(LOOKS):
            shot.busy, shot.stage = True, ""
            self.working = (self.engine.send("analyse", path=shot.path, fix=shot.fix), "analyse", shot)
        elif self.pages.currentIndex() == 2 and shot is self.editor.shot and self.editor.sharp is None and not self.editor.sharp_failed:
            self.working = (self.engine.send("sharpen", path=shot.path, fix=shot.fix, look=self.editor.look), "sharpen", (shot, self.editor.look))

        elif shot and not shot.error and self._needs_extra(shot):
            look = self._needs_extra(shot)
            self.working = (self.engine.send("extra", path=shot.path, fix=shot.fix, look=look), "extra", (shot, look))

    def _needs_extra(self, shot):
        """The version whose copied areas still wait for their looks. An open editor gets them in advance."""
        ed = self.editor
        if self.pages.currentIndex() == 2 and shot is ed.shot and ed.fine_extra is None and not ed.extra_failed:
            return ed.look
        return next((k for k, e in shot.edits.items() if e.copies and k not in shot.extra), None)

    def on_message(self, kind, task, a, b):
        if not self.working or self.working[0] != task:
            return
        _, job, shot = self.working
        if job in ("sharpen", "extra"):
            if kind == "step":
                return
            self.working = None
            here = self.pages.currentIndex() == 2 and shot[0] is self.editor.shot and shot[1] == self.editor.look and len(shot[0].views) == len(LOOKS)
            if job == "extra":
                if len(shot[0].views) == len(LOOKS):        # otherwise the outline changed meanwhile
                    pair, fine = a if kind == "done" else (None, None)
                    shot[0].extra[shot[1]] = pair
                    shot[0].pictures.pop(shot[1], None)
                    if here and pair:
                        self.editor.load_extra(pair, fine)
                    elif here:
                        self.editor.extra_failed = True
                    elif shot[0] is self.shot():
                        self.refresh()
            elif here and kind == "done":
                self.editor.load_sharp(a)
            elif here:
                self.editor.sharp_failed = True     # the smaller picture stays; do not ask again and again
            self.next_task()
            return
        if kind == "step":
            if job == "save":
                if a == "save":
                    self.bar.setValue(b)
                    self.editor.status.setText(f"שומר בגודל מלא: {b}%")
            else:
                self.on_step(shot, a, b)
            return
        self.working = None
        if job == "save":
            self.on_saved(a) if kind == "done" else self.on_save_failed(a)
        else:
            shot.busy = False
            if kind == "failed":
                shot.error = a
                if shot is self.shot() and self.pages.currentIndex() == 2:
                    self.pages.setCurrentIndex(1)
        self.next_task()
        if job != "save" or (self.shot() and self.shot().busy):
            self.refresh()

    def on_thumb(self, shot, rgb):
        if rgb is not None:
            pic = pixmap(rgb).scaled(104, 70, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
            self.list.item(self.shots.index(shot)).setIcon(list_icon(pic.copy((pic.width() - 104) // 2, (pic.height() - 70) // 2, 104, 70)))

    def on_step(self, shot, name, value):
        if name == "opened":
            shot.original = (np.clip(value, 0, 1) * 255 + .5).astype(np.uint8)
        elif name == "eye":
            eye, shape, shot.eye_rough, shot.found, shot.frame, shot.alpha = value
            if not shot.eye:
                shot.eye, shot.eye_shape = eye, shape
        elif name == "view":
            shot.views[value[0]] = value[1]
            shot.pictures.pop(value[0], None)
            if len(shot.views) == len(LOOKS) and shot is self.shot() and self.pages.currentIndex() == 2:
                self.editor.set_busy(False)
                self.editor.load_layers()
        shot.stage = name
        if shot is self.shot():
            if name in ("opened", "eye", "view"):
                self.refresh()
            else:
                self.show_progress()

    # ---- choosing

    def shot(self):
        i = self.list.currentRow()
        return self.shots[i] if 0 <= i < len(self.shots) else None

    def choose_shot(self, _row):
        shot = self.shot()
        if shot:
            if shot.error:  # choosing it again is another try
                shot.error = None
            self.next_task()
            self.refresh()

    def choose_look(self, look):
        if self.shot():
            self.shot().look = look
            self.keep()
            self.refresh()

    def move_eye(self, x, y):
        shot = self.shot()
        if shot and shot.eye:
            shot.eye_shape = edits.Eye(*subject.fit_eye(shot.original / np.float32(255), x, y, shot.eye_rough))
            shot.eye, shot.eye_sure = (shot.eye_shape.x, shot.eye_shape.y), True
            for e in shot.edits.values():
                e.eyes, e.eyes_sure = [copy.copy(shot.eye_shape)], True
            self.keep()
            shot.pictures.clear()
            self.refresh()

    def turn(self, button):
        if self.shot():
            self.shot().facing = button - 1
            self.keep()
            self.shot().pictures.clear()
            self.refresh()

    # ---- editing

    def open_editor(self):
        shot = self.shot()
        if not shot or shot.look not in shot.views or shot.busy:
            return
        look = shot.look
        if look not in shot.edits:
            e = shot.edits[look] = edits.new_edit(shot.suggest(look), shot.eye_shape, shot.eye_sure)
            whole = e.geometry.rect == (0, 0, 1, 1)
            e.geometry.ratio = "original" if whole or not LOOKS[look].portrait else "4:5"
        self.editor.open(shot, look, shot.edits[look])
        self.pages.setCurrentIndex(2)
        self.next_task()

    def edit_changed(self):
        shot = self.shot()
        shot.pictures.pop(self.editor.look, None)
        e = self.editor.edit
        if e.eyes and e.eyes_sure and e.eyes[0] != shot.eye_shape:  # the other versions and the suggested crops follow
            shot.eye_shape = copy.copy(e.eyes[0])
            shot.eye, shot.eye_sure = (shot.eye_shape.x, shot.eye_shape.y), True
            shot.pictures.clear()
            for other in shot.edits.values():
                if other is not e:
                    other.eyes, other.eyes_sure = copy.deepcopy(e.eyes), True

        self.keep(shot)

    def spots_changed(self):
        self.shot().pictures.clear()
        self.keep()

    def close_editor(self):
        self.editor.commit()
        shot, look = self.shot(), self.editor.look
        e = shot.edits.get(look)
        if e and not e.changed and not e.areas[4:] and e.geometry.rect == shot.suggest(look) and not (e.geometry.angle or e.geometry.flip or e.geometry.quarter):
            del shot.edits[look]  # nothing was changed: keep following the eye and direction
        shot.pictures.pop(look, None)
        self.keep(shot)
        self.pages.setCurrentIndex(1)
        self.refresh()

    def fix_outline(self, strokes):
        shot = self.shot()
        shot.fix, shot.views, shot.extra, shot.pictures = strokes, {}, {}, {}
        self.keep(shot)
        self.editor.set_busy(True, "מעדכן את הסימון של החרק")
        self.next_task()

    def refresh(self):
        shot = self.shot()
        if not shot:
            return
        self.original.show_picture(pixmap(shot.original) if shot.original is not None else None)
        self.original.marks = [shot.eye] if shot.eye else []
        self.original.update()
        self.faces.button(shot.facing + 1).setChecked(True)
        for b in self.faces.buttons():
            b.setEnabled(bool(shot.eye))
        for look, card in self.cards.items():
            card.photo.show_picture(shot.picture(look))
            card.edited = look in shot.edits
            card.setChecked(look == shot.look)
            card.paint_name()
        ready = shot.look in shot.views and not shot.busy
        self.edit_button.setEnabled(ready)
        self.save_button.setEnabled(ready and not self.saving)
        text = shot.error and f"לא הצלחתי לפתוח את {shot.path.name}. {shot.error}"
        if not text and not shot.found:
            text = "לא מצאתי חרק בתמונה, ולכן כל התמונה נערכה כרקע."
        self.note.setText(text or "")
        self.note.setVisible(bool(text))
        self.show_progress()

    def show_progress(self):
        shot = self.shot()
        if self.saving or not shot:
            return
        waiting = not shot.error and len(shot.views) < len(LOOKS)
        self.bar.setVisible(waiting)
        if waiting:
            stage = shot.stage
            words = {"": "פותח את התמונה", "opened": "מחפש את החרק", "found": "מנקה את הקצוות", "fixing": "מעדכן את הסימון", "eye": "מכין ארבע גרסאות", "view": "מכין ארבע גרסאות"}
            if stage.startswith("download"):
                self.status.setText(f"מוריד את מודל הזיהוי, רק בפעם הראשונה: {stage.split()[1]}%")
                self.bar.setRange(0, 100)
                self.bar.setValue(int(stage.split()[1]))
            else:
                self.status.setText(words.get(stage, ""))
                self.bar.setRange(0, 0)
        else:
            self.status.setText("לחיצה כפולה על גרסה פותחת אותה לעריכה." if shot.views else "")

    # ---- saving

    def save(self):
        shot = self.shot()
        if not shot or shot.look not in shot.views or shot.busy or self.saving:
            return
        folder = Path(self.settings.value("save", "") or shot.path.parent)
        start = files.free_name(folder / f"{shot.path.stem} - {LOOKS[shot.look].name}.jpg")
        name, kind = QFileDialog.getSaveFileName(self, "שמירת הגרסה", str(start), "JPEG - לשיתוף ולהדפסה (*.jpg);;PNG - בלי דחיסה שפוגעת באיכות (*.png);;TIFF 16 bit - להמשך עריכה (*.tif)",
                                                 options=QFileDialog.Option.DontConfirmOverwrite)
        if name:
            target = Path(name)
            if target.suffix.lower() not in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
                target = target.with_name(target.name + (".tif" if "tif" in kind else ".png" if "png" in kind else ".jpg"))
            self.settings.setValue("save", str(target.parent))
            self.save_as(shot, target)

    def save_as(self, shot, target):
        self.saving = True
        self.save_button.setEnabled(False)
        self.status.setText(f"שומר את {target.name} בגודל מלא")
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.show()

        self.editor.commit()
        self.waiting_save = shot, {"look": shot.look, "eye": shot.eye, "facing": shot.facing, "target": target,
                                   "edit": copy.deepcopy(shot.edits.get(shot.look)), "spots": list(shot.spots)}
        self.editor.set_busy(True, "שומר בגודל מלא")
        self.next_task()

    def on_saved(self, path):
        self.saving = False
        self.editor.set_busy(False, f"נשמר: {path.name}")
        self.refresh()
        for b, text in ((self.save_button, "שמירת הגרסה"), (self.editor.save_button, "שמירת התמונה")):
            b.setText(" נשמר")
            b.setIcon(icon("check", DARK))
            QTimer.singleShot(2500, b, lambda b=b, t=text: (b.setText(f" {t}"), b.setIcon(icon("save", DARK))))
        if not (self.shot() and self.shot().busy):
            url = QUrl.fromLocalFile(str(path.parent)).toString()
            self.status.setText(f'נשמר: {path.name} · <a style="color:{YELLOW}" href="{url}">פתיחת התיקייה</a>')

    def on_save_failed(self, text):
        self.saving = False
        self.editor.set_busy(False)
        self.refresh()
        QMessageBox.warning(self, "השמירה נכשלה", text)

    def closeEvent(self, e):
        if self.saving and QMessageBox.question(self, "עורך מאקרו", "עדיין שומר תמונה. לצאת בכל זאת?") != QMessageBox.StandardButton.Yes:
            e.ignore()
            return
        self.hide()
        self.editor.commit()
        self.write_edits()
        self.quick.clear()
        self.quick.waitForDone()
        self.editor.pool.waitForDone()
        self.engine.stop()
        e.accept()


def main():
    open_log("log.txt")
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MacroEditor.App")  # our icon in the taskbar
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
    app.setStyleSheet(STYLE)
    w = Window()
    w.showMaximized()
    if sys.argv[1:]:
        w.add(sys.argv[1:])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
