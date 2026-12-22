"""The four looks. Every size below is for a photo REF pixels wide and scales with the photo."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .tools import blur, edge_smooth, smooth

REF = 1800


@dataclass(frozen=True)
class Look:
    name: str
    lift: float         # brighter insect
    background: float   # background brightness
    color: float        # insect vibrance
    back_color: float   # background colour
    contrast: float
    texture: float      # local contrast, where in focus
    sharpen: float
    vignette: float
    soften: float       # calmer background
    aspect: float
    margin: float       # room round the insect
    tight: float = 0    # portrait round the eye; share of the insect's height


LOOKS = {
    "natural": Look("טבעי", .10, .93, .10, .95, .10, .45, .8, .10, .25, 1.5, .22),
    "drama": Look("דרמטי", .14, .40, .10, .62, .24, .75, 1.0, .30, .5, 1.5, .12),
    "rich": Look("צבע עשיר", .15, .92, .45, 1.38, .28, .65, .9, .15, .35, 1.25, .12),
    "closeup": Look("תקריב", .13, .74, .15, .85, .16, .95, 1.2, 0, .5, .8, 0, .55),
}


@dataclass(frozen=True)
class Stats:
    """Measured once on the small copy, so the preview and the full-size file get the same edit."""
    black: float
    gain: float
    protect: float
    box: tuple  # insect x, y, w, h as shares of the photo


def bounds(alpha):
    ys, xs = np.nonzero(alpha > .5)
    if len(xs) == 0:
        return 0., 0., 1., 1.
    h, w = alpha.shape
    x0, x1 = np.percentile(xs, [.05, 99.95]) / w
    y0, y1 = np.percentile(ys, [.05, 99.95]) / h
    return float(x0), float(y0), float(x1 - x0), float(y1 - y0)


def measure(f, alpha) -> Stats:
    light = cv2.cvtColor(np.clip(f, 0, 1), cv2.COLOR_RGB2LAB)[..., 0] / 100
    s = light[alpha > .95]
    if len(s) < 50:
        s = light.ravel()
    lo, mid, hi = np.percentile(s, [.5, 50, 99.5])
    return Stats(float(min(lo * .6, .05)), float(np.clip(.90 / max(hi, .3), .9, 1.08)),
                 float(np.clip((.62 - mid) / .25, 0, 1)), bounds(alpha))


def _lab(rgb):
    x = cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    return x[..., 0] / 100, x[..., 1].copy(), x[..., 2].copy()


def _rgb(light, a, b):
    x = np.dstack([np.clip(light, 0, 1) * 100, a, b]).astype(np.float32)
    return np.clip(cv2.cvtColor(x, cv2.COLOR_LAB2RGB), 0, 1)


def insect(f, focus, p: Look, s: Stats, k):
    light, a, b = _lab(f)
    a, b = blur(a, 1.5 * k), blur(b, 1.5 * k)  # colour noise only
    light = np.clip((light - s.black) / (1 - s.black), 0, 1) * s.gain
    light = np.clip(light, 0, 1) ** (1 / (1 + p.lift * (.5 + 1.6 * s.protect)))
    d = light - blur(light, 22 * k)
    light = light + p.texture * (.35 + .65 * focus) * d * np.where(d > 0, .36, .55)
    x = np.clip(light, 0, 1)
    light = x + p.contrast * (x * x * (3 - 2 * x) - x) * .9
    light = np.where(light > .8, .8 + .17 * np.tanh((light - .8) / .17), light).astype(np.float32)
    e = light - blur(light, 1.1 * k)
    light = light + np.clip(e * p.sharpen * 1.4, -.05, .035) * focus * smooth(.003, .015, blur(np.abs(e), 2 * k))
    vivid = 1 + p.color * (1 - smooth(25, 65, np.hypot(a, b)))  # weak colours first; hue never moves
    return _rgb(light, a * vivid, b * vivid)


def backdrop(bg, p: Look, s: Stats, k, top, height, width):
    light, a, b = _lab(bg)
    light = edge_smooth(light, max(4 * k, 1), .0036)
    light = light + (blur(light, 9 * k) - light) * p.soften
    light = light * p.background
    limit = .62 * min(1, p.background + .12)
    light = np.where(light > limit, limit + (light - limit) * .45, light)  # calm bright patches
    c = p.back_color * (1 - .35 * smooth(28, 60, np.hypot(a, b)) * (p.back_color < 1.1))
    x, y, w, h = s.box
    gx = (np.arange(light.shape[1], dtype=np.float32) / width - x - w / 2) / max(w / 2, .22)
    gy = ((np.arange(light.shape[0], dtype=np.float32) + top) / height - y - h / 2) / max(h / 2, .22)
    light = light * (1 - p.vignette * smooth(.9, 2.6, np.hypot(gx[None], gy[:, None])))
    light = np.maximum(light, .022 + light * .75)  # never pure black
    return _rgb(light, a * c, b * c)


def render(alpha, f, b, focus, p: Look, s: Stats, dtype=np.uint8, rows=None, progress=None):
    """Edit the layers. Works in strips, so memory stays low on 32-megapixel files."""
    height, width = alpha.shape
    k = width / REF
    y0, y1 = rows or (0, height)
    pad, step = int(80 * k) + 8, max(256, int(4_000_000 / width))
    top_value = np.iinfo(dtype).max
    out = np.empty((y1 - y0, width, 3), dtype)
    for y in range(y0, y1, step):
        end = min(y + step, y1)
        a, z = max(y - pad, 0), min(end + pad, height)
        m = alpha[a:z, :, None]
        res = backdrop(b[a:z], p, s, k, a, height, width) * (1 - m)
        if m.any():
            res = res + insect(f[a:z], focus[a:z], p, s, k) * m
        out[y - y0:end - y0] = (np.clip(res[y - a:end - a], 0, 1) * top_value + .5).astype(dtype)
        if progress:
            progress((end - y0) / (y1 - y0))
    return out


def crop_box(size, box, p: Look, eye, facing=0):
    """Crop as shares of the photo (x, y, w, h). facing: -1 left, 1 right, 0 towards the camera."""
    w, h = size
    x, y, bw, bh = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    if p.tight:
        ch = min(h, max(bh * p.tight, h * .42))
        cw = ch * p.aspect
        if cw > w:
            cw, ch = w, w / p.aspect
        cx, cy = eye[0] * w + facing * cw * .12, eye[1] * h + ch * .10
    else:
        room = p.margin
        left = x if x > .003 * w else 0
        right = x + bw < .997 * w
        x0 = x - (left > 0) * bw * room * (1 + (facing < 0) * 1.2)
        x1 = x + bw + right * bw * room * (1 + (facing > 0) * 1.2)
        y0 = y - (y > .003 * h) * bh * room
        y1 = y + bh + (y + bh < .997 * h) * bh * room
        cw = min(max(x1 - x0, (y1 - y0) * p.aspect), w, h * p.aspect)
        ch = cw / p.aspect
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    l, t = np.clip(cx - cw / 2, 0, w - cw), np.clip(cy - ch / 2, 0, h - ch)
    return float(l / w), float(t / h), float(cw / w), float(ch / h)
