"""The four looks. Every size below is for a photo REF pixels wide and scales with the photo."""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from .tools import around, blur, edge_smooth, free_memory, smooth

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
    room: float         # space kept round the insect, as a share of its size; 0 = the photo is not cropped
    least: float = 1.   # never crop narrower than this share of the photo
    portrait: bool = False  # an upright crop round the head


LOOKS = {
    "natural": Look("טבעי", .10, .93, .10, .95, .10, .45, .8, .10, .25, 0),
    "drama": Look("דרמטי", .14, .40, .10, .62, .24, .75, 1.0, .30, .5, .55, .68),
    "rich": Look("צבע עשיר", .15, .92, .38, 1.2, .28, .65, .9, .15, .35, .8, .8),
    "closeup": Look("תקריב", .13, .74, .15, .85, .16, .95, 1.2, 0, .5, 0, .5, True),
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
    return Stats(float(min(lo * .6, .05)), float(np.clip(.96 / max(hi, .3), .98, 1.08)),
                 float(np.clip((.62 - mid) / .25, 0, 1)), bounds(alpha))


def _lab(rgb):
    x = cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2LAB)
    return x[..., 0] / 100, x[..., 1].copy(), x[..., 2].copy()


def _rgb(light, a, b):
    x = np.dstack([np.clip(light, 0, 1) * 100, a, b]).astype(np.float32)
    return np.clip(cv2.cvtColor(x, cv2.COLOR_LAB2RGB), 0, 1)


def _shoulder(x):
    return np.where(x > .8, .8 + .16 * np.tanh((x - .8) / .16), x)


def insect(f, focus, p: Look, s: Stats, k):
    light, a, b = _lab(f)
    light = np.clip((light - s.black) / (1 - s.black), 0, 1) * s.gain
    light = np.clip(light, 0, 1) ** (1 / (1 + p.lift * (.5 + 1.6 * s.protect)))
    d = light - blur(light, 22 * k)
    light = light + p.texture * (.35 + .65 * focus) * d * np.where(d > 0, .36, .55)
    x = np.clip(light, 0, 1)
    light = x + p.contrast * (x * x * (3 - 2 * x) - x) * .9
    # bright parts come down together, so what is drawn in them stays
    base = blur(light.astype(np.float32), 3 * k)
    light = (light + _shoulder(base) - base).astype(np.float32)
    light = np.where(light > .94, .94 + .05 * np.tanh((light - .94) / .05), light).astype(np.float32)
    e = light - blur(light, 1.1 * k)
    light = light + np.clip(e * p.sharpen * 1.4, -.05, .035) * focus * smooth(.003, .015, blur(np.abs(e), 2 * k))
    c = np.hypot(a, b)
    vivid = 1 + p.color * smooth(4, 14, blur(c, 2 * k)) * (1 - smooth(25, 65, c))  # weak colours first, but white and grey stay so
    return _rgb(light, a * vivid, b * vivid)


def backdrop(bg, p: Look, s: Stats, k, top, height, width, left=0):
    light, a, b = _lab(bg)
    calm = edge_smooth(light, max(4 * k, 1), .0036)
    calm = calm + (blur(calm, 9 * k) - calm) * p.soften
    fine = blur(np.abs(blur(light, .8 * k) - blur(light, 2.5 * k)), 10 * k)
    dim = np.clip(blur(light, 10 * k) * 2.4, .22, 1)          # in shadow the same detail is a smaller difference
    light = calm + (light - calm) * smooth(.004, .011, fine / dim)  # what is sharp there, like a leaf, stays sharp
    light = light * p.background
    limit = .62 * min(1, p.background + .12)
    light = np.where(light > limit, limit + (light - limit) * .45, light)  # calm bright patches
    c = p.back_color * (1 - .35 * smooth(28, 60, np.hypot(a, b)) * (p.back_color < 1.1))
    x, y, w, h = s.box
    gx = ((np.arange(light.shape[1], dtype=np.float32) + left) / width - x - w / 2) / max(w / 2, .22)
    gy = ((np.arange(light.shape[0], dtype=np.float32) + top) / height - y - h / 2) / max(h / 2, .22)
    light = light * (1 - p.vignette * smooth(.9, 2.6, np.hypot(gx[None], gy[:, None])))
    light = np.maximum(light, .022 + light * .75)  # never pure black
    return _rgb(light, a * c, b * c)


def render_layers(alpha, f, b, focus, p: Look, s: Stats):
    """The finished insect and background, still apart, as uint8."""
    h, w = alpha.shape
    k = w / REF
    pad, step = int(80 * k) + 8, max(256, int(4_000_000 / w))
    out = np.empty((h, w, 3), np.uint8), np.empty((h, w, 3), np.uint8)
    for y in range(0, h, step):
        end, a, z = min(y + step, h), max(y - pad, 0), min(y + step + pad, h)
        parts = insect(f[a:z], focus[a:z], p, s, k), backdrop(b[a:z], p, s, k, a, h, w)
        for o, v in zip(out, parts):
            o[y:end] = v[y - a:end - a] * 255 + .5
    return out


def render(alpha, f, b, focus, p: Look, s: Stats, dtype=np.uint8, rows=None, progress=None, tune=None, wide=None):
    """Edit the layers. wide: the focus of the whole photo, for copied areas. Works in strips, so memory stays low on 32-megapixel files."""
    height, width = alpha.shape
    k = width / REF
    y0, y1 = rows or (0, height)
    pad, step = int(56 * k) + 8, max(256, int(4_000_000 / width))
    top_value = np.iinfo(dtype).max
    out = np.empty((y1 - y0, width, 3), dtype)
    lock, done = threading.Lock(), [0]

    def strip(y):
        end = min(y + step, y1)
        a, z = max(y - pad, 0), min(end + pad, height)
        m = alpha[a:z, :, None]
        back = backdrop(b[a:z], p, s, k, a, height, width)
        front, cut = None, around(m[..., 0], pad)
        if cut:
            front = np.zeros_like(back)
            front[cut] = insect(f[a:z][cut], focus[a:z][cut], p, s, k)
        if tune:
            def photo(base, c):
                x = f[a:z][c] * m[c] + b[a:z][c] * (1 - m[c])
                return insect(x, wide[a:z][c], p, s, k) if base == "insect" else backdrop(x, p, s, k, a + c[0].start, height, width, c[1].start)
            res = tune.blend(front, back, m, a, photo)
        else:
            res = back if front is None else back * (1 - m) + front * m
        out[y - y0:end - y0] = (np.clip(res[y - a:end - a], 0, 1) * top_value + .5).astype(dtype)
        if progress:
            with lock:
                done[0] += end - y
                progress(done[0] / (y1 - y0))

    room = free_memory() / ((step + 2 * pad) * width * 4 * 30)      # a strip needs about thirty layers at once
    with ThreadPoolExecutor(int(np.clip(min(os.cpu_count() or 1, room), 1, 6))) as pool:
        list(pool.map(strip, range(y0, y1, step)))
    return out


def crop_box(size, frame, p: Look, eye, facing=0):
    """Suggested crop as shares of the photo (x, y, w, h).

    frame: everything that belongs to the insect, antennae included. facing: -1 left, 1 right, 0 to the camera."""
    w, h = size
    x, y, bw, bh = frame[0] * w, frame[1] * h, frame[2] * w, frame[3] * h
    if not p.room and not p.portrait:
        return 0., 0., 1., 1.
    if p.portrait:
        aspect = .8
        ch = float(np.clip(bh * .75, h * p.least, h))
        cw = ch * aspect
        if cw > w:
            cw, ch = w, w / aspect
        l = eye[0] * w - cw / 2 + facing * cw * .12
        t = eye[1] * h - ch * .42
        # cut hard or not at all: when only a little sticks out, take it in
        edges = [l, t, l + cw, t + ch]
        body, pad = (x, y, x + bw, y + bh), .04 * ch
        for i, (edge, end) in enumerate(zip(edges, body)):
            out = (edge - end) if i < 2 else (end - edge)
            if 0 < out + pad < .35 * ch:
                edges[i] = end - pad if i < 2 else end + pad
        l, t, rgt, b = edges
        cw, ch, cx, cy = rgt - l, b - t, (l + rgt) / 2, (t + b) / 2
        cw, ch = max(cw, ch * aspect), max(ch, cw / aspect)
    else:
        aspect = w / h
        room = p.room * max(bw, bh)
        x0, x1 = x - room * (1 + .5 * (facing < 0)), x + bw + room * (1 + .5 * (facing > 0))
        y0, y1 = y - room, y + bh + room
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        cw = max(x1 - x0, (y1 - y0) * aspect, w * p.least)
        ch = cw / aspect
    k = min(1, w / cw, h / ch)
    cw, ch = cw * k, ch * k
    l, t = max(min(cx - cw / 2, w - cw), 0), max(min(cy - ch / 2, h - ch), 0)
    return float(l / w), float(t / h), float(cw / w), float(ch / h)
