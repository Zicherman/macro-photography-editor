import copy
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2
import numpy as np
import pytest
from PIL import Image

pytest.importorskip("PySide6")
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from macro_editor import app as gui
from macro_editor import edits, engine, files, subject


def oval(rgb, progress=None):
    m = np.zeros(rgb.shape[:2], np.float32)
    h, w = m.shape
    cv2.ellipse(m, (w // 2, h // 2), (w // 6, h // 4), 0, 0, 360, 1, -1)
    return cv2.GaussianBlur(m, (0, 0), 3)


def test_worker(pipe):
    subject.detect = oval
    if os.environ.get("TEST_FLOOD"):
        def flood(rgb, progress):
            for i in range(3000):
                progress(i / 3000)
            return oval(rgb)
        subject.detect = flood
    if os.environ.get("TEST_CRASH"):
        subject.detect = lambda *a: os._exit(1)
    engine.worker(pipe)


test_worker.__test__ = False


@pytest.fixture
def window(monkeypatch, tmp_path):
    monkeypatch.setattr(engine.Engine, "target", staticmethod(test_worker))
    monkeypatch.setenv("MACRO_EDITOR_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(subject, "fit_eye", lambda im, x, y, r, a=None: (x, y, r, r * .7, 0.))
    QSettings.setPath(QSettings.Format.NativeFormat, QSettings.Scope.UserScope, str(tmp_path / "settings"))
    q = QApplication.instance() or QApplication([])
    w = gui.Window()
    w.show()

    def wait(ready, seconds=60):
        end = time.time() + seconds
        while not ready():
            assert time.time() < end, "timed out"
            q.processEvents()
            time.sleep(.005)
    w.wait = wait
    yield w
    w.close()


def shot(path, w=900, h=600):
    Image.fromarray(np.random.default_rng(3).integers(0, 255, (h, w, 3), np.uint8)).save(path)
    return path


def test_open_choose_and_save(window, tmp_path):
    window.add([shot(tmp_path / "א.jpg"), shot(tmp_path / "ב.jpg")])
    one = window.shot()
    window.wait(lambda: len(one.views) == 4 and not one.busy)
    before = one.suggest("closeup")
    window.move_eye(.2, .2)
    assert before != one.suggest("closeup")
    window.choose_look("closeup")
    window.list.setCurrentRow(1)      # switch away before the second photo is ready, and back
    window.list.setCurrentRow(0)
    assert one.look == "closeup" and one.eye == (.2, .2)
    window.save_as(one, tmp_path / "out" / "x.jpg")
    window.wait(lambda: not window.saving)
    with Image.open(tmp_path / "out" / "x.jpg") as im:
        assert abs(im.width / im.height - .8) < .02


def test_quick_switching_still_finishes_the_chosen_photo(window, tmp_path):
    window.add([shot(tmp_path / f"{i}.jpg") for i in range(4)])
    for i in (3, 1, 2, 0, 3):
        window.list.setCurrentRow(i)
    last = window.shots[3]
    window.wait(lambda: len(last.views) == 4 and not last.busy)
    assert not last.error


def test_broken_file_shows_a_message_and_the_rest_still_work(window, tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"nope")
    window.add([bad])
    window.wait(lambda: window.shot().error)
    assert "פגום" in window.note.text() and not window.save_button.isEnabled()
    window.add([shot(tmp_path / "ok.jpg")])
    window.wait(lambda: len(window.shot().views) == 4)


def test_raw_and_jpeg_pair_count_once(tmp_path):
    for n in ("IMG_1.CR3", "IMG_1.JPG", "IMG_2.JPG", "notes.txt"):
        (tmp_path / n).write_bytes(b"x")
    assert [p.name for p in files.collect([tmp_path])] == ["IMG_1.CR3", "IMG_2.JPG"]


def longest_pause(window, ready):
    last, worst = [time.time()], [0]

    def check():
        now = time.time()
        worst[0] = max(worst[0], now - last[0])
        last[0] = now
        return ready()
    window.wait(check)
    return worst[0]


def test_window_stays_responsive_during_a_flood_of_progress(window, tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_FLOOD", "1")
    window.add([shot(tmp_path / "a.jpg", 3000, 2000)])
    s = window.shot()
    assert longest_pause(window, lambda: len(s.views) == 4 and not s.busy) < .4


def test_engine_crash_is_reported_and_the_next_try_works(window, tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_CRASH", "1")
    window.add([shot(tmp_path / "a.jpg"), shot(tmp_path / "b.jpg")])
    window.wait(lambda: window.shots[0].error)
    monkeypatch.delenv("TEST_CRASH")
    window.list.setCurrentRow(1)
    window.wait(lambda: len(window.shots[1].views) == 4)
    window.list.setCurrentRow(0)
    window.wait(lambda: len(window.shots[0].views) == 4)


def test_manual_editing_reaches_the_saved_file(window, tmp_path):
    window.add([shot(tmp_path / "a.jpg")])
    one, ed = window.shot(), window.editor
    window.wait(lambda: len(one.views) == 4 and not one.busy)
    window.open_editor()
    assert window.pages.currentIndex() == 2
    ed.choose("background")
    ed.sliders["light"].slider.setValue(-90)
    ed.commit()
    ed.start_paint(None)
    ed.add_stroke(edits.Stroke([(.1, .1), (.2, .1)], .1))
    ed.finish_paint(True)
    ed.open_tab(1)
    ed.set_ratio(2)
    ed.reshape(edits.turn_right)
    window.wait(lambda: not ed.running)
    assert [a.name for a in one.edits["natural"].areas][-1] == "אזור 1"
    window.save_as(one, tmp_path / "out.jpg")
    window.wait(lambda: not window.saving)
    window.close_editor()
    assert window.cards["natural"].edited and not window.cards["drama"].edited
    with Image.open(tmp_path / "out.jpg") as im:
        assert im.width == im.height
        assert np.asarray(im).mean() < 110


def test_undo_and_redo(window, tmp_path):
    window.add([shot(tmp_path / "a.jpg")])
    one, ed = window.shot(), window.editor
    window.wait(lambda: len(one.views) == 4 and not one.busy)
    window.open_editor()
    start = copy.deepcopy(ed.edit)
    ed.sliders["color"].slider.setValue(40)
    ed.commit()
    ed.set_ratio(2)
    done = copy.deepcopy(ed.edit)
    ed.undo()
    ed.undo()
    assert ed.edit == start and one.edits["natural"] is ed.edit
    ed.redo()
    ed.redo()
    assert ed.edit == done
    ed.undo()
    ed.undo()
    window.close_editor()
    assert "natural" not in one.edits


def test_fixing_the_outline_updates_all_versions(window, tmp_path):
    window.add([shot(tmp_path / "a.jpg")])
    one, ed = window.shot(), window.editor
    window.wait(lambda: len(one.views) == 4 and not one.busy)
    window.open_editor()
    before = one.alpha.copy()
    ed.open_tab(2)
    ed.add_stroke(edits.Stroke([(.1, .1), (.15, .1)], .06))
    ed.apply_fix()
    assert ed.busy
    window.wait(lambda: len(one.views) == 4 and not one.busy)
    h, w = before.shape
    assert before[int(.1 * h), int(.12 * w)] < 10 and one.alpha[int(.1 * h), int(.12 * w)] > 200
    assert not ed.busy and np.array_equal(ed.live[2], one.alpha)


def test_wheel_never_changes_a_slider_and_rows_stay_put(window, tmp_path):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    window.add([shot(tmp_path / "a.jpg")])
    one, ed = window.shot(), window.editor
    window.wait(lambda: len(one.views) == 4 and not one.busy)
    window.open_editor()
    s = ed.sliders["light"].slider
    s.setFocus()
    e = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, 240), Qt.MouseButton.NoButton,
                    Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
    QApplication.sendEvent(s, e)
    assert s.value() == 0
    QApplication.processEvents()
    rows = [(id(r), r.geometry().getRect()) for r in ed.row_of.values()]
    for v in range(-60, 60, 7):
        s.setValue(v)
        QApplication.processEvents()
        assert [(id(r), r.geometry().getRect()) for r in ed.row_of.values()] == rows


def test_first_click_replaces_the_guessed_eye(window, tmp_path):
    window.add([shot(tmp_path / "a.jpg")])
    one, ed = window.shot(), window.editor
    window.wait(lambda: len(one.views) == 4 and not one.busy)
    window.open_editor()
    ed.choose("eye")
    assert ed.eye_pick.isChecked() and len(ed.edit.eyes) == 1
    ed.pick_eye(.25, .25)
    assert [(e.x, e.y) for e in ed.edit.eyes] == [(.25, .25)] and one.eye == (.25, .25)
    ed.pick_eye(.6, .6)
    assert len(ed.edit.eyes) == 2


@pytest.mark.parametrize("name, mode", [("x.png", "PNG"), ("x.jpeg", "JPEG"), ("x.jpg", "JPEG"), ("x.tif", "TIFF")])
def test_saves_every_format(name, mode, tmp_path):
    out = files.save(tmp_path / name, np.zeros((20, 30, 3), np.uint8))
    with Image.open(out) as im:
        assert im.format == mode and im.size == (30, 20)


def test_edits_come_back_after_closing(window, tmp_path):
    photo = shot(tmp_path / "חגב 4.9.2026.jpg")
    window.add([photo])
    one, ed = window.shot(), window.editor
    window.wait(lambda: len(one.views) == 4 and not one.busy)
    window.choose_look("drama")
    window.move_eye(.4, .3)
    window.turn(2)
    window.open_editor()
    ed.sliders["light"].slider.setValue(33)
    ed.start_paint(None)
    ed.add_stroke(edits.Stroke([(.1, .1), (.2, .1)], .1))
    ed.finish_paint(True)
    ed.reshape(edits.turn_right)
    ed.pick_spot(.7, .7)
    ed.add_stroke(edits.Stroke([(.1, .5)], .05))
    ed.apply_fix()
    window.wait(lambda: len(one.views) == 4 and not one.busy)
    window.close_editor()
    window.write_edits()
    before = photo.read_bytes()
    again = gui.Shot(photo)
    for k in ("look", "eye", "eye_shape", "eye_sure", "facing", "fix", "spots", "edits"):
        assert getattr(again, k) == getattr(one, k), k
    assert again.edits["drama"].area("insect").values["light"] == 33
    moved = tmp_path / "other"
    moved.mkdir()
    assert gui.Shot(photo.rename(moved / photo.name)).edits == one.edits
    assert (moved / photo.name).read_bytes() == before
    again.path = moved / photo.name
    again.forget()
    assert not gui.Shot(again.path).edits


def test_damaged_saved_edits_do_not_stop_the_photo(window, tmp_path):
    from macro_editor import store
    p = shot(tmp_path / "a.jpg")
    file = store._file(p)
    file.parent.mkdir(parents=True)
    file.write_text("{broken")
    assert gui.Shot(p).edits == {}


def test_the_ellipse_can_be_dragged(window, tmp_path):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest
    window.add([shot(tmp_path / "a.jpg")])
    one, ed = window.shot(), window.editor
    window.wait(lambda: len(one.views) == 4 and not one.busy)
    window.open_editor()
    ed.choose("eye")
    ed.pick_eye(.5, .5)
    c, e = ed.canvas, ed.edit.eyes[0]
    e.rx, e.ry, e.angle = .1, .08, 0.

    def drag(a, b):
        QTest.mousePress(c, Qt.MouseButton.LeftButton, pos=a.toPoint())
        QTest.mouseMove(c, b.toPoint())
        QTest.mouseRelease(c, Qt.MouseButton.LeftButton, pos=b.toPoint())
    centre, ends = c._eye_points(e)
    drag(centre, centre + QPointF(30, 0))
    assert e.x > .51
    centre, ends = c._eye_points(e)
    drag(ends["ry", 1], ends["ry", 1] + QPointF(0, 20))
    assert e.ry > .09 and e.rx == .1
    centre, ends = c._eye_points(e)
    drag(ends["turn", 1], centre + QPointF(0, 90))
    assert abs(e.angle - 90) < 4 and len(ed.edit.eyes) == 1
    assert one.eye[0] == e.x


def test_editor_shows_fine_detail(window, tmp_path):
    rgb = np.random.default_rng(1).integers(60, 190, (1500, 2400, 3), np.uint8)
    path = tmp_path / "fine.png"
    Image.fromarray(rgb).save(path)
    window.add([path])
    shot = window.shot()
    window.wait(lambda: len(shot.views) == 4 and not shot.busy)
    window.choose_look("natural")
    window.open_editor()
    ed = window.editor
    window.wait(lambda: ed.sharp is not None and ed.full.shape[1] == 2400)
    ed.set_value("light", 30)                         # a quick picture while the hand moves, then the fine one again
    window.wait(lambda: ed.full.shape[1] == 1000)
    window.wait(lambda: ed.full.shape[1] == 2400)
    ed.compare(True)
    assert np.array_equal(ed.canvas.pic, rgb)
    ed.compare(False)
    window.close_editor()
    window.choose_look("rich")
    window.open_editor()
    assert ed.sharp is None                           # never the previous version's picture
    window.wait(lambda: ed.sharp is not None)


def test_copy_brush(window, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    rgb = np.full((800, 1200, 3), 60, np.uint8)
    rgb[200:600, 400:800] = 150
    rgb[380:400, 850:1100] = 150                      # a leg that the detection missed
    path = tmp_path / "leg.png"
    Image.fromarray(rgb).save(path)
    window.add([path])
    shot, ed = window.shot(), window.editor
    window.wait(lambda: len(shot.views) == 4 and not shot.busy)
    window.choose_look("drama")
    window.open_editor()
    ed.set_value("light", 20)
    ed.commit()
    ed.start_copy()
    assert ed.canvas.sampling
    QTest.mouseClick(ed.canvas, Qt.MouseButton.LeftButton, pos=ed.canvas.at(.5, .5).toPoint())
    assert not ed.canvas.sampling and ed.painting.base == "insect" and ed.painting.values["light"] == 20 and not ed.painting.strokes
    ed.add_stroke(edits.Stroke([(.72, .4875), (.9, .4875)], .05))
    ed.finish_paint(True)
    window.wait(lambda: ed.fine_extra is not None and ed.full.shape[1] == 1200 and not ed.running and not ed.calm.isActive())
    leg, below, body = ed.full[390, 960].astype(int), ed.full[412, 960].astype(int), ed.full[400, 600].astype(int)
    assert abs(leg - body).max() < 30 and leg.mean() > below.mean() + 60     # the leg only, not what was painted round it
    ed.undo()
    assert not ed.edit.copies
    ed.redo()
    assert ed.edit.copies
    ed.start_paint(None)                              # the other order: paint first, copy later
    ed.add_stroke(edits.Stroke([(.72, .4875), (.9, .4875)], .05))
    ed.finish_paint(True)
    assert not ed.current().base and not ed.current().shape
    ed.set_sampling(True)
    QTest.mouseClick(ed.canvas, Qt.MouseButton.LeftButton, pos=ed.canvas.at(.5, .5).toPoint())
    assert ed.current().id == "m2" and ed.current().base == "insect" and ed.current().shape and ed.current().values["light"] == 20
    ed.undo()
    ed.undo()
    window.wait(lambda: not ed.running and not ed.calm.isActive() and ed.full.shape[1] == 1200)
    window.close_editor()
    window.write_edits()
    kept = gui.Shot(path)
    assert kept.edits["drama"].area("m1") == shot.edits["drama"].area("m1")
    shot.look = "drama"
    window.save_as(shot, tmp_path / "out.png")
    window.wait(lambda: not window.saving)
    out = np.asarray(Image.open(tmp_path / "out.png")).astype(int)
    x, y, _w, _h = shot.edits["drama"].geometry.rect
    assert np.abs(out[390 - round(y * 800), 960 - round(x * 1200)] - ed.full[390, 960]).max() <= 6       # the file is what the editor showed


def test_brush_size_keys_and_buttons(window, tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    path = tmp_path / "a.png"
    Image.fromarray(np.full((400, 600, 3), 90, np.uint8)).save(path)
    window.add([path])
    shot, ed = window.shot(), window.editor
    window.wait(lambda: len(shot.views) == 4 and not shot.busy)
    window.open_editor()
    window.activateWindow()
    ed.setFocus()
    ctrl, shift, pad = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier, Qt.KeyboardModifier.KeypadModifier
    size = ed.pen_size.slider
    QTest.keyClick(ed, Qt.Key.Key_Equal, ctrl)
    assert size.value() == 50                         # nothing is being painted
    ed.start_paint(None)
    for key, held in ((Qt.Key.Key_Equal, ctrl), (Qt.Key.Key_Plus, ctrl | shift), (Qt.Key.Key_Plus, ctrl | pad)):
        before = size.value()
        QTest.keyClick(ed.canvas, key, held)
        assert size.value() > before and ed.canvas.brush == size.value() / 1000, key
    for key, held in ((Qt.Key.Key_Minus, ctrl), (Qt.Key.Key_Minus, ctrl | pad)):
        before = size.value()
        QTest.keyClick(ed.canvas, key, held)
        assert size.value() < before
    for _ in range(40):
        ed.pen_size.less.click()
    assert size.value() == 1
    ed.pen_size.more.click()
    assert size.value() == 2
    ed.finish_paint(False)
    ed.open_tab(2)
    before = ed.fix_size.slider.value()
    QTest.keyClick(ed, Qt.Key.Key_Minus, ctrl)
    assert ed.fix_size.slider.value() < before and size.value() == 2


def test_an_edited_file_leads_back_to_its_original(window, tmp_path, monkeypatch):
    other = tmp_path / "saved"
    other.mkdir()
    rgb = Image.fromarray(np.full((300, 450, 3), 90, np.uint8))
    for p in (tmp_path / "bug 2.jpg", tmp_path / "bug 2 - צבע עשיר.jpg", tmp_path / "bug 2 - טבעי 3.jpg", tmp_path / "a - b.jpg", other / "lost - דרמטי.jpg"):
        rgb.save(p)
    names = [x.name for x in gui.LOOKS.values()]
    assert files.original_of(tmp_path / "bug 2 - טבעי 3.jpg", names) == (True, tmp_path / "bug 2.jpg")
    assert files.original_of(tmp_path / "a - b.jpg", names) == (False, None)
    assert files.original_of(other / "lost - דרמטי.jpg", names) == (True, None)
    asked = []
    monkeypatch.setattr(window, "ask_edited", lambda n, have: asked.append((n, have)) or answer)
    answer = "original"
    window.add([tmp_path / "bug 2 - צבע עשיר.jpg"])
    assert [s.path.name for s in window.shots] == ["bug 2.jpg"] and asked == [(1, True)]
    window.add([tmp_path / "bug 2 - צבע עשיר.jpg"])
    assert len(window.shots) == 1
    answer = ""
    window.add([other / "lost - דרמטי.jpg"])
    assert len(window.shots) == 1 and asked[-1] == (1, False)
    answer = "anyway"
    window.add([other / "lost - דרמטי.jpg"])
    assert len(window.shots) == 2
    before = len(asked)
    assert window.swap_edited([other / "lost - דרמטי.jpg"], False) and len(asked) == before      # not asked twice
    window.add([tmp_path])                             # a folder: the originals only
    assert [s.path.name for s in window.shots] == ["bug 2.jpg", "lost - דרמטי.jpg", "a - b.jpg"] and len(asked) == before


def test_original_and_edited_side_by_side(window, tmp_path):
    from PySide6.QtCore import QPointF
    path = tmp_path / "a.png"
    Image.fromarray(np.random.default_rng(0).integers(40, 200, (600, 900, 3), np.uint8)).save(path)
    window.add([path])
    shot, ed = window.shot(), window.editor
    window.wait(lambda: len(shot.views) == 4 and not shot.busy)
    window.choose_look("rich")
    window.open_editor()
    window.wait(lambda: ed.fine_extra is not None and not ed.running and not ed.calm.isActive())
    assert not ed.before.isVisible()
    ed.side_button.click()
    window.wait(lambda: ed.before.size() == ed.canvas.size() and ed.canvas.width() > 100)
    assert ed.before.isVisible() and ed.before.pic.shape == ed.canvas.pic.shape and not np.array_equal(ed.before.pic, ed.canvas.pic)
    assert np.array_equal(ed.before.pic, edits.place(ed.sharp_original, ed.edit.geometry))
    ed.canvas.zoom, ed.canvas.shift = 3., QPointF(20, -10)
    ed.canvas.looked.emit()
    assert ed.before.zoom == 3 and ed.before.shift == QPointF(20, -10)
    ed.before.fit()                                       # and the other way round
    assert ed.canvas.zoom == 1
    ed.set_value("light", 30)
    ed.open_tab(1)
    assert not ed.before.isVisible() and not ed.side_button.isEnabled()
    ed.reshape(edits.turn_right)
    ed.open_tab(0)
    assert ed.before.isVisible() and ed.before.pic.shape[0] > ed.before.pic.shape[1]
    ed.start_paint(None)
    assert ed.before.isVisible() and ed.before.pic.shape == ed.sharp_original.shape
    ed.finish_paint(False)
    ed.side_button.click()
    assert not ed.before.isVisible() and not ed.canvas.label
