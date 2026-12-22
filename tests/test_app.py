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
from macro_editor import engine, files, subject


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
    before = window.view(one, "closeup").copy()
    window.move_eye(.3, .3)
    assert not np.array_equal(before, window.view(one, "closeup"))
    window.choose_look("closeup")
    window.list.setCurrentRow(1)      # switch away before the second photo is ready, and back
    window.list.setCurrentRow(0)
    assert one.look == "closeup" and one.eye == (.3, .3)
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
