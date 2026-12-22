"""One open photo: analyse once, then preview and export any look."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import edits, files, looks, subject
from .tools import fit

WORK_WIDTH = 1800
VIEW_WIDTH = 1500
SHARP_WIDTH = 3200


class Session:
    def __init__(self, path, step=None):
        step = step or (lambda name, session: None)
        self.path = Path(path)
        self.full, self.exif = files.load(self.path)
        h, w = self.full.shape[:2]
        scale = min(1, WORK_WIDTH / w)
        self.small = np.clip(fit(self.full, (round(w * scale), round(h * scale))), 0, 1)
        step("opened", self)
        self.mask = subject.detect(self.small, lambda share: step("download %d" % (share * 100), self))
        step("found", self)
        self.facing = 0
        self.eye, self.eye_shape = None, None
        self.fix = None
        self.refine([])

    @property
    def size(self):
        return self.full.shape[1::-1]

    def refine(self, fix):
        """Recompute the insect's edge. fix: strokes that add to the insect (erase=False) or take away (True)."""
        if fix == self.fix:
            return
        size = self.small.shape[1::-1]
        add = remove = None
        if fix:
            # later strokes win over earlier ones
            add = (edits.paint(fix, size) > .5).astype(np.uint8)
            remove = (edits.paint([edits.Stroke(s.points, s.size, not s.erase) for s in fix], size) > .5).astype(np.uint8)
            if add.any():
                add = subject.grow(self.small, self.mask, add, remove)
        self.alpha, self.f, self.b = subject.refine(self.small, self.mask, add, remove)
        self.focus = subject.focus_map(self.small, self.alpha)
        self.wide = np.maximum(self.focus, subject.focus_map(self.small, np.ones_like(self.alpha), self.alpha))
        self.stats = looks.measure(self.f, self.alpha)
        base = self.mask if not fix else self.alpha
        self.frame = looks.bounds(subject.reach(self.small, self.alpha, np.minimum(base, 1)).astype(np.float32))
        if self.eye is None:
            x, y, r = subject.guess_eye(self.small, self.alpha, self.mask, self.focus, self.frame)
            self.eye_rough = r
            self.eye_shape = edits.Eye(*subject.fit_eye(self.small, x, y, r, self.alpha))
            self.eye = self.eye_shape.x, self.eye_shape.y
        self.fix = list(fix)
        self._layers = None

    @property
    def found_insect(self) -> bool:
        return bool((self.alpha > .9).mean() > .002)

    def crop(self, look):
        return looks.crop_box(self.size, self.frame, looks.LOOKS[look], self.eye, self.facing)

    def view_layers(self, look):
        """(insect, background) small enough for the window, uint8."""
        s = looks.render_layers(self.alpha, self.f, self.b, self.focus, looks.LOOKS[look], self.stats)
        return tuple(fit(x, self.view_size) for x in s)

    @property
    def view_size(self):
        h, w = self.alpha.shape
        k = min(1, VIEW_WIDTH / w)
        return round(w * k), round(h * k)

    def view_alpha(self):
        return (np.clip(fit(self.alpha, self.view_size), 0, 1) * 255 + .5).astype(np.uint8)

    def _sharp_photo(self):
        w, h = self.size
        k = min(1, SHARP_WIDTH / w)
        return np.clip(fit(self.full, (round(w * k), round(h * k))), 0, 1)

    def extra_layers(self, look):
        """The whole photo with the insect's look and with the background's, for copied areas: (window size, fine)."""
        def both(photo):
            wide = np.clip(fit(self.wide, photo.shape[1::-1]), 0, 1)
            return looks.render_layers(wide, photo, photo, wide, looks.LOOKS[look], self.stats)
        return tuple(fit(x, self.view_size) for x in both(self.small)), both(self._sharp_photo())

    def sharp_layers(self, look):
        """(insect, background, alpha, original) with the fine detail, for the version open in the editor. uint8."""
        photo = self._sharp_photo()
        a, f, b = subject.upscale_layers(photo, self.alpha, self.f, self.b)
        focus = np.clip(fit(self.focus, a.shape[::-1]), 0, 1)
        layers = looks.render_layers(a, f, b, focus, looks.LOOKS[look], self.stats)
        return (*layers, *((x * 255 + .5).astype(np.uint8) for x in (a, photo)))

    def preview(self, look, cropped=True, edit=None, spots=()):
        g = edit.geometry if edit else edits.Geometry(self.crop(look) if cropped else (0, 0, 1, 1))
        return edits.place(edits.compose(*self.view_layers(look), self.view_alpha(), edit, spots), g)

    def render_full(self, look, dtype=np.uint8, cropped=True, progress=None, edit=None, spots=()):
        if self._layers is None:
            a, f, b = subject.upscale_layers(self.full, self.alpha, self.f, self.b)
            self._layers = a, f, b, *(np.clip(fit(x, self.size), 0, 1) for x in (self.focus, self.wide))
        a, f, b, focus, wide = self._layers
        h, w = a.shape
        g = edit.geometry if edit else edits.Geometry(self.crop(look) if cropped else (0, 0, 1, 1))
        rows = 0, h
        plain = not (g.flip or g.quarter or g.angle or spots)  # a flaw may borrow from outside the crop
        if plain:  # skip rows that will be cropped away
            top = round(g.rect[1] * h)
            rows = top, min(top + round(g.rect[3] * h), h)
        tune = edits.Tuner(edit, w, h) if edit and edit.changed else None
        out = looks.render(a, f, b, focus, looks.LOOKS[look], self.stats, dtype, rows, progress, tune, wide)
        out = edits.heal(out, spots)
        return edits.place(out, edits.Geometry((g.rect[0], 0, g.rect[2], 1)) if plain else g)

    def export(self, look, folder, kind="jpg", cropped=True, progress=None):
        name = f"{self.path.stem} - {looks.LOOKS[look].name}.{kind}"
        return self.export_to(look, Path(folder) / name, cropped, progress)

    def export_to(self, look, target, cropped=True, progress=None, edit=None, spots=()):
        target = Path(target)
        dtype = np.uint16 if target.suffix.lower() in {".tif", ".tiff"} else np.uint8
        return files.save(target, self.render_full(look, dtype, cropped, progress, edit, spots), self.exif)


def edit_file(path, folder, kind="jpg", eye=None, facing=0, cropped=True):
    s = Session(path)
    if eye:
        s.eye = eye
    s.facing = facing
    return [s.export(look, folder, kind, cropped) for look in looks.LOOKS]
