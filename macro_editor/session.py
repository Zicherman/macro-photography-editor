"""One open photo: analyse once, then preview and export any look."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import files, looks, subject
from .tools import fit

WORK_WIDTH = 1800


class Session:
    def __init__(self, path):
        self.path = Path(path)
        self.full, self.exif = files.load(self.path)
        h, w = self.full.shape[:2]
        scale = min(1, WORK_WIDTH / w)
        self.small = np.clip(fit(self.full, (round(w * scale), round(h * scale))), 0, 1)
        self.mask = subject.detect(self.small)
        self.facing = 0
        self.eye = None
        self.refine()

    def refine(self, add=None, remove=None):
        """Recompute the insect's edge, with optional painted corrections."""
        self.alpha, self.f, self.b = subject.refine(self.small, self.mask, add, remove)
        self.focus = subject.focus_map(self.small, self.alpha)
        self.stats = looks.measure(self.f, self.alpha)
        if self.eye is None:
            self.eye = subject.guess_eye(self.focus, self.alpha)
        self._layers = None

    @property
    def found_insect(self) -> bool:
        return bool((self.alpha > .9).mean() > .002)

    def crop(self, look):
        return looks.crop_box(self.full.shape[1::-1], self.stats.box, looks.LOOKS[look], self.eye, self.facing)

    def preview(self, look, cropped=True):
        out = looks.render(self.alpha, self.f, self.b, self.focus, looks.LOOKS[look], self.stats)
        return _cut(out, self.crop(look)) if cropped else out

    def render_full(self, look, dtype=np.uint8, cropped=True, progress=None):
        if self._layers is None:
            a, f, b = subject.upscale_layers(self.full, self.alpha, self.f, self.b)
            self._layers = a, f, b, np.clip(fit(self.focus, self.full.shape[1::-1]), 0, 1)
        a, f, b, focus = self._layers
        box = self.crop(look) if cropped else (0, 0, 1, 1)
        h = len(a)
        rows = round(box[1] * h), round((box[1] + box[3]) * h)
        out = looks.render(a, f, b, focus, looks.LOOKS[look], self.stats, dtype, rows, progress)
        return _cut(out, (box[0], 0, box[2], 1))

    def export(self, look, folder, kind="jpg", cropped=True, progress=None):
        dtype = np.uint16 if kind.startswith("tif") else np.uint8
        name = f"{self.path.stem} - {looks.LOOKS[look].name}.{kind}"
        return files.save(Path(folder) / name, self.render_full(look, dtype, cropped, progress), self.exif)


def _cut(x, box):
    h, w = x.shape[:2]
    l, t = round(box[0] * w), round(box[1] * h)
    return x[t:t + round(box[3] * h), l:l + round(box[2] * w)]


def edit_file(path, folder, kind="jpg", eye=None, facing=0, cropped=True):
    s = Session(path)
    if eye:
        s.eye = eye
    s.facing = facing
    return [s.export(look, folder, kind, cropped) for look in looks.LOOKS]
