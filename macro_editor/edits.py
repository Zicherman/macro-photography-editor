"""Manual editing: areas with their own settings, painted masks, crop, angle. Same result small and full size."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .tools import blur, smooth

KEYS = ("light", "contrast", "color", "warmth", "sharp", "blur")
REF = 1800
MASK_WIDTH = 1500


@dataclass
class Stroke:
    points: list          # shares of the photo
    size: float           # diameter as a share of the photo's width
    erase: bool = False


@dataclass
class Eye:
    x: float
    y: float
    rx: float             # radii as shares of the photo's width
    ry: float
    angle: float = 0.     # degrees


@dataclass
class Spot:
    """A small round flaw, covered with a piece of the photo from (dx, dy) away."""
    x: float
    y: float
    r: float              # share of the width
    dx: float
    dy: float


@dataclass
class Area:
    id: str
    name: str
    on: bool = True
    values: dict = field(default_factory=lambda: dict.fromkeys(KEYS, 0))
    strokes: list = field(default_factory=list)   # painted areas only
    soft: float = .012

    @property
    def manual(self):
        return self.id not in ("all", "insect", "eye", "background")


@dataclass
class Geometry:
    """Applied in this order: flip, quarter turns, angle, crop. rect is in shares of the turned photo."""
    rect: tuple = (0., 0., 1., 1.)
    angle: float = 0.
    flip: bool = False
    quarter: int = 0
    ratio: str = "original"


@dataclass
class Edit:
    areas: list
    geometry: Geometry
    eyes: list
    eyes_sure: bool = False   # False while the eye is only the program's guess

    def area(self, name):
        return next((a for a in self.areas if a.id == name), self.areas[0])

    @property
    def changed(self):
        return any(a.on and any(a.values.values()) for a in self.areas)


def new_edit(rect, eye: Eye | None, sure=False) -> Edit:
    areas = [Area("all", "כל התמונה"), Area("insect", "החרק"), Area("eye", "העין"), Area("background", "הרקע")]
    return Edit(areas, Geometry(tuple(rect)), [replace(eye)] if eye else [], sure)


# ---- masks

def paint(strokes, size, soft=0.):
    """Strokes as a 0..1 mask of the given (width, height)."""
    w, h = size
    m = np.zeros((h, w), np.float32)
    for s in strokes:
        pts = np.array([(x * w, y * h) for x, y in s.points], np.float32)
        thick = max(int(round(s.size * w)), 1)
        value = 0. if s.erase else 1.
        if len(pts) == 1:
            cv2.circle(m, tuple(int(v) for v in pts[0]), max(thick // 2, 1), value, -1, cv2.LINE_AA)
        else:
            cv2.polylines(m, [np.round(pts * 8).astype(np.int32)], False, value, thick, cv2.LINE_AA, 3)
    return blur(m, soft * w) if soft * w > .4 else m


def area_mask(area: Area, edit: Edit, size):
    w, h = size
    if area.id == "eye":
        m = np.zeros((h, w), np.float32)
        gx, gy = np.arange(w, dtype=np.float32)[None], np.arange(h, dtype=np.float32)[:, None]
        for e in edit.eyes:
            c, s = np.cos(np.radians(e.angle)), np.sin(np.radians(e.angle))
            dx, dy = gx - e.x * w, gy - e.y * h
            d = np.hypot((dx * c + dy * s) / max(e.rx * w, .5), (dy * c - dx * s) / max(e.ry * w, .5))
            m = np.maximum(m, 1 - smooth(.88, 1.12, d))
        return m.astype(np.float32)
    return paint(area.strokes, size, area.soft)


class Tuner:
    """Applies an Edit's area settings to the insect layer and to the background layer."""

    def __init__(self, edit: Edit, width, height):
        self.width, self.height, self.k = width, height, width / REF
        self.live = [a for a in edit.areas if a.on and any(a.values.values())]
        mw = min(width, MASK_WIDTH)
        size = mw, max(round(height * mw / width), 1)
        self.masks = {a.id: area_mask(a, edit, size) for a in self.live if a.id == "eye" or a.manual}

    def _mask(self, area, top, rows):
        m = self.masks.get(area.id)
        if m is None:
            return None
        if m.shape == (self.height, self.width):
            return m[top:top + rows]
        s = m.shape[1] / self.width
        t = np.float32([[s, 0, s / 2 - .5], [0, s, (top + .5) * s - .5]])
        return cv2.warpAffine(m, t, (self.width, rows), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)

    def __call__(self, rgb, layer, top=0):
        """layer: 'insect' or 'background'. rgb is a strip that starts at row `top`."""
        skip = {"insect": {"background"}, "background": {"insect", "eye"}}[layer]
        areas = [a for a in self.live if a.id not in skip]
        if not areas:
            return rgb
        rows = rgb.shape[0]
        masks = {a.id: self._mask(a, top, rows) for a in areas}

        def total(key):
            t = 0.
            for a in areas:
                if a.values[key]:
                    m = masks[a.id]
                    t = t + (a.values[key] / 100 if m is None else m * (a.values[key] / 100))
            return t

        for a in areas:
            if a.values["blur"]:
                soft = blur(rgb, a.values["blur"] / 100 * 14 * self.k)
                m = masks[a.id]
                rgb = soft if m is None else rgb + (soft - rgb) * m[..., None]
        light, contrast, color, warmth, sharp = (total(k) for k in KEYS[:5])
        if all(np.isscalar(v) and v == 0 for v in (light, contrast, color, warmth, sharp)):
            return rgb
        lab = cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
        v, a_, b_ = lab[..., 0] / 100, lab[..., 1], lab[..., 2]
        if not (np.isscalar(light) and light == 0):
            v = np.power(np.clip(v, 1e-4, 1), np.exp2(-1.15 * np.asarray(light, np.float32)))
        if not (np.isscalar(contrast) and contrast == 0):
            c = np.clip(contrast, -1, 1.5)
            v = v + np.where(np.asarray(c) > 0, (v * v * (3 - 2 * v) - v) * 1.6, (v - .5) * .7) * c
        if not (np.isscalar(sharp) and sharp == 0):
            e = v - blur(v.astype(np.float32), 1.3 * self.k)
            v = v + np.clip(e * 2.2, -.12, .10) * sharp
        if not (np.isscalar(color) and color == 0):
            g = np.maximum(1 + np.asarray(color) * 1.1, 0)
            a_, b_ = a_ * g, b_ * g
        if not (np.isscalar(warmth) and warmth == 0):
            t = np.asarray(warmth) * smooth(0, .35, v)
            a_, b_ = a_ + 5 * t, b_ + 22 * t
        out = np.dstack([np.clip(v, 0, 1) * 100, a_, b_]).astype(np.float32)
        return np.clip(cv2.cvtColor(out, cv2.COLOR_LAB2RGB), 0, 1)


def compose(insect, background, alpha, edit=None, spots=()):
    """The whole edited photo (uint8) from its two finished layers."""
    return heal(_compose(insect, background, alpha, edit), spots)


def compose_strips(insect, background, alpha, edit, spots, stop):
    """compose() for a large picture, piece by piece. None when stop() turns true on the way."""
    h, w = alpha.shape
    tune = Tuner(edit, w, h) if edit and edit.changed else None
    pad = int(45 * w / REF) + 8
    out = np.empty((h, w, 3), np.uint8)
    for y in range(0, h, 256):
        if stop():
            return None
        end, a, z = min(y + 256, h), max(y - pad, 0), min(y + 256 + pad, h)
        m = alpha[a:z].astype(np.float32)[..., None] / 255
        if tune:
            front, back = (tune(x[a:z].astype(np.float32) / 255, name, a) * 255 for x, name in ((insect, "insect"), (background, "background")))
        else:
            front, back = insect[a:z], background[a:z]
        out[y:end] = np.clip(front * m + back * (1 - m) + .5, 0, 255)[y - a:end - a]
    return heal(out, spots)


def _compose(insect, background, alpha, edit):
    a = alpha.astype(np.float32)[..., None] / (255 if alpha.dtype == np.uint8 else 1)
    if edit is None or not edit.changed:
        return (insect * a + background * (1 - a) + .5).astype(np.uint8)
    h, w = alpha.shape
    t = Tuner(edit, w, h)
    s = t(insect.astype(np.float32) / 255, "insect")
    b = t(background.astype(np.float32) / 255, "background")
    return (np.clip(s * a + b * (1 - a), 0, 1) * 255 + .5).astype(np.uint8)


# ---- small flaws

def _ring(img, cx, cy, r):
    """Pixel values on a thin ring, or None when it leaves the photo."""
    h, w = img.shape[:2]
    if cx - r < 1 or cy - r < 1 or cx + r > w - 2 or cy + r > h - 2:
        return None
    t = np.arange(24) * np.pi / 12
    return img[np.round(cy + r * np.sin(t)).astype(int), np.round(cx + r * np.cos(t)).astype(int)].astype(np.float32)


def make_spot(img, x, y, r, others=()) -> Spot:
    """Choose the nearby piece that best continues what is round the flaw. img: the small original."""
    h, w = img.shape[:2]
    soft = cv2.GaussianBlur(img, (0, 0), max(r * w * .12, .6))
    cx, cy, rad = x * w, y * h, max(r * w, 2)
    here = [_ring(soft, cx, cy, rad * k) for k in (1.15, 1.45)]
    best = None
    for far in (2.4, 3.2, 4.2, 5.5, 7.5):
        for t in np.arange(20) * np.pi / 10:
            dx, dy = far * rad * np.cos(t), far * rad * np.sin(t)
            if any(np.hypot(cx + dx - o.x * w, cy + dy - o.y * h) < rad + o.r * w for o in others):
                continue
            there = [_ring(soft, cx + dx, cy + dy, rad * k) for k in (1.15, 1.45)]
            core = [_ring(soft, cx + dx, cy + dy, rad * k) for k in (.35, .75)]
            if any(v is None for v in there + core):
                continue
            cost = sum(np.abs(a - b).mean() for a, b in zip(here, there) if a is not None)
            flat = np.mean([np.abs(c - there[0].mean(0)).mean() for c in core])   # nothing of its own inside
            near = np.mean([a.std(0).mean() for a in here if a is not None] or [0])
            cost += max(flat - near, 0) * .8 + far * .25
            if best is None or cost < best[0]:
                best = cost, dx, dy
    _, dx, dy = best or (0, 0., 0.)
    return Spot(float(x), float(y), float(r), float(dx / w), float(dy / h))


def heal(img, spots):
    """Cover the flaws. Works on uint8 and uint16, at any size."""
    if not spots:
        return img
    img = img.copy()
    h, w = img.shape[:2]
    top = np.iinfo(img.dtype).max
    for s in spots:
        r = max(s.r * w, 1.5)
        pad = int(np.ceil(r * 1.35)) + 2
        cx, cy = int(round(s.x * w)), int(round(s.y * h))
        sx, sy = cx + int(round(s.dx * w)), cy + int(round(s.dy * h))
        # the part of the patch for which both places are inside the photo
        l = min(pad, cx, sx)
        t = min(pad, cy, sy)
        q = min(pad, w - 1 - cx, w - 1 - sx)
        b = min(pad, h - 1 - cy, h - 1 - sy)
        if min(l, t, q, b) < 0 or (not s.dx and not s.dy):
            continue
        old = img[cy - t:cy + b + 1, cx - l:cx + q + 1].astype(np.float32)
        new = img[sy - t:sy + b + 1, sx - l:sx + q + 1].astype(np.float32)
        gx, gy = np.meshgrid(np.arange(-l, q + 1, dtype=np.float32) / r, np.arange(-t, b + 1, dtype=np.float32) / r)
        d = np.hypot(gx, gy)
        rim = (d > 1.02) & (d < 1.35)
        if rim.sum() > 8:  # match brightness and its slope to the surroundings
            basis = np.stack([gx[rim], gy[rim], np.ones(rim.sum(), np.float32)], 1)
            c = np.linalg.lstsq(basis, (old - new)[rim], rcond=None)[0]
            new = new + gx[..., None] * c[0] + gy[..., None] * c[1] + c[2]
        m = (1 - smooth(.85, 1.15, d))[..., None]
        img[cy - t:cy + b + 1, cx - l:cx + q + 1] = np.clip(old + (new - old) * m + .5, 0, top).astype(img.dtype)
    return img


# ---- crop, angle, flip

def turned_size(size, g: Geometry):
    return size[::-1] if g.quarter % 2 else tuple(size)


def turn(img, g: Geometry):
    if g.flip:
        img = img[:, ::-1]
    return np.ascontiguousarray(np.rot90(img, -g.quarter % 4)) if g.quarter % 4 or g.flip else img


def place(img, g: Geometry):
    """Turn, straighten and crop."""
    img = turn(img, g)
    h, w = img.shape[:2]
    x, y, cw, ch = g.rect
    ow, oh = max(round(cw * w), 1), max(round(ch * h), 1)
    if abs(g.angle) < .01:
        l, t = min(max(round(x * w), 0), w - ow), min(max(round(y * h), 0), h - oh)
        return img[t:t + oh, l:l + ow]
    m = _to_source(g.angle, w, h)
    m[:, 2] += m[:, 0] * x * w + m[:, 1] * y * h
    return cv2.warpAffine(img, m, (ow, oh), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def straighten(img, g: Geometry):
    """The whole turned photo at its angle, for the crop screen. Outside the photo is black."""
    img = turn(img, g)
    h, w = img.shape[:2]
    if abs(g.angle) < .01:
        return img
    return cv2.warpAffine(img, _to_source(g.angle, w, h), (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def _to_source(angle, w, h):
    """Matrix from a point of the straightened picture to the photo (clockwise angle, about the centre)."""
    return cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)


def fits(rect, angle, size):
    """Is the crop fully inside the photo?"""
    w, h = size
    x, y, cw, ch = rect
    if cw <= 0 or ch <= 0:
        return False
    m = _to_source(angle, w, h)
    for px, py in ((x, y), (x + cw, y), (x, y + ch), (x + cw, y + ch)):
        sx, sy = m @ (px * w, py * h, 1)
        if not (-.6 <= sx <= w + .6 and -.6 <= sy <= h + .6):
            return False
    return True


def shrink_to_fit(rect, angle, size):
    """The same crop, moved towards the middle and made smaller only as much as needed."""
    if fits(rect, angle, size):
        return tuple(rect)
    x, y, w, h = rect
    cx, cy = x + w / 2, y + h / 2
    best = None
    for pull in np.linspace(0, 1, 11):
        mx, my = cx + (.5 - cx) * pull, cy + (.5 - cy) * pull
        lo, hi = 0., 1.
        for _ in range(18):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if fits((mx - w * mid / 2, my - h * mid / 2, w * mid, h * mid), angle, size) else (lo, mid)
        if best is None or lo > best[0] + .01:
            best = lo, (mx - w * lo / 2, my - h * lo / 2, w * lo, h * lo)
    return best[1]


def flip_geometry(g: Geometry):
    """Mirror left and right, as the picture looks now."""
    x, y, w, h = g.rect
    g.rect = 1 - x - w, y, w, h
    g.flip, g.angle, g.quarter = not g.flip, -g.angle, -g.quarter % 4  # a mirror before a turn equals a mirror after the opposite turn


def turn_right(g: Geometry):
    x, y, w, h = g.rect
    g.rect = 1 - y - h, x, h, w
    g.quarter = (g.quarter + 1) % 4


def with_ratio(rect, ratio, size):
    """The crop at a new width/height ratio, about the same middle and as large as before allows."""
    w, h = size
    x, y, cw, ch = rect
    pw, ph = cw * w, ch * h
    side = (pw * ph) ** .5
    nw, nh = side * ratio ** .5, side / ratio ** .5
    k = min(1, w / nw, h / nh)
    nw, nh = nw * k / w, nh * k / h
    return (float(np.clip(x + cw / 2 - nw / 2, 0, 1 - nw)), float(np.clip(y + ch / 2 - nh / 2, 0, 1 - nh)), nw, nh)
