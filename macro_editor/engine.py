"""Runs the heavy work in a process of its own, so the window never waits for it."""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import threading
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, Signal


def open_log(name):
    """Programs started without a console have nowhere to print: use a file."""
    if sys.stderr is None:
        from .subject import model_path

        path = model_path().parent / name
        path.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(path, "w", encoding="utf-8", buffering=1)


def worker(pipe):
    open_log("log-engine.txt")
    from .looks import LOOKS
    from .session import Session

    session = None
    while True:
        try:
            task, kind, args = pipe.recv()
        except (EOFError, OSError):
            return

        def report(name, value=None):
            pipe.send(("step", task, name, value))

        try:
            path = args["path"]
            if session is None or session.path != path:
                session = None  # free the previous photo first
                session = Session(path, lambda name, s: report(name, s.small if name == "opened" else None))
            if args["fix"] != session.fix:
                report("fixing")
                session.refine(args["fix"])
            if kind == "analyse":
                report("eye", (session.eye, session.eye_shape, session.eye_rough, session.found_insect, session.frame, session.view_alpha()))
                for look in LOOKS:
                    report("view", (look, session.view_layers(look)))
                result = None
            elif kind == "sharpen":
                result = session.sharp_layers(args["look"])
            elif kind == "extra":
                result = session.extra_layers(args["look"])
            else:
                result = session.export_to(args["look"], args["target"], edit=args["edit"], spots=args["spots"],
                                           progress=lambda x: report("save", int(x * 100)))
            pipe.send(("done", task, result, None))
        except (BrokenPipeError, ConnectionError):
            return
        except MemoryError:
            session = None
            pipe.send(("failed", task, "אין מספיק זיכרון פנוי. כדאי לסגור תוכנות אחרות ולנסות שוב.", None))
        except Exception as e:
            traceback.print_exc()
            pipe.send(("failed", task, str(e) or type(e).__name__, None))


class Engine(QObject):
    """One task at a time. Signals carry the task number that send() returned."""
    message = Signal(str, int, object, object)
    target = staticmethod(worker)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.process = self.pipe = None
        self.task, self.count = None, 0
        self.message.connect(self._settle)

    def send(self, kind, **args) -> int:
        if self.process is None or not self.process.is_alive():
            self._start()
        self.count += 1
        self.task = self.count
        self.pipe.send((self.task, kind, args))
        return self.task

    def _start(self):
        ctx = mp.get_context("spawn")
        self.pipe, far = ctx.Pipe()
        self.process = ctx.Process(target=self.target, args=(far,), daemon=True)
        self.process.start()
        far.close()  # so that we notice when the process ends
        threading.Thread(target=self._listen, args=(self.pipe,), daemon=True).start()

    def _listen(self, pipe):
        while True:
            try:
                self.message.emit(*pipe.recv())
            except (EOFError, OSError):
                break
            except RuntimeError:  # the window is gone
                return
        try:
            if pipe is self.pipe and self.task is not None:
                self.message.emit("failed", self.task, "העיבוד נעצר באמצע, כנראה בגלל מחסור בזיכרון. כדאי לסגור תוכנות אחרות ולנסות שוב.", None)
        except RuntimeError:
            pass

    def _settle(self, kind, task, *_):
        if kind != "step" and task == self.task:
            self.task = None

    def stop(self):
        self.task, pipe, self.pipe = None, self.pipe, None
        if self.process is not None:
            self.process.terminate()
            self.process.join(2)
        if pipe is not None:
            pipe.close()
