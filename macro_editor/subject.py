"""Finding the insect, and separating it cleanly from the background."""
from __future__ import annotations

import os
import socket
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .tools import blur, fit

MODEL_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx"
MODEL_BYTES = 178648008
_session = None


def model_path() -> Path:
    custom = os.environ.get("MACRO_EDITOR_MODEL")
    if custom:
        return Path(custom)
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache")
    return base / "MacroEditor" / "isnet-general-use.onnx"


def _load_model(progress=None):
    global _session
    if _session is None:
        import onnxruntime as ort

        path = model_path()
        if not path.exists() or path.stat().st_size != MODEL_BYTES:
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")
            shown = -1

            def hook(blocks, size, _total):
                nonlocal shown
                percent = min(blocks * size * 100 // MODEL_BYTES, 100)
                if progress and percent != shown:  # there are thousands of blocks: speak once per percent
                    shown = percent
                    progress(percent / 100)

            socket.setdefaulttimeout(30)
            try:
                urllib.request.urlretrieve(MODEL_URL, part, hook)
            except OSError as e:
                raise OSError("הורדת מודל הזיהוי נכשלה. צריך חיבור לאינטרנט בפעם הראשונה.") from e
            if part.stat().st_size != MODEL_BYTES:
                raise OSError("הורדת מודל הזיהוי לא הושלמה. כדאי לנסות שוב.")
            part.replace(path)
        opts = ort.SessionOptions()
        opts.enable_cpu_mem_arena = False
        _session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    return _session


def detect(rgb, progress=None):
    """Rough 0..1 mask of the insect, same size as rgb."""
    net = _load_model(progress)
    x = (cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_AREA) - .5).transpose(2, 0, 1)[None].astype(np.float32)
    p = net.run(None, {net.get_inputs()[0].name: x})[0][0, 0]
    p = (p - p.min()) / max(float(p.max() - p.min()), 1e-6)
    return np.clip(cv2.resize(p, rgb.shape[1::-1], interpolation=cv2.INTER_CUBIC), 0, 1)


def _disc(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))


def trimap(mask, r=7, add=None, remove=None):
    """1 = surely insect, 0 = surely background, 0.5 = let the colours decide."""
    fg = cv2.erode((mask > .93).astype(np.uint8), _disc(r - 2))
    bg = cv2.erode((mask < .22).astype(np.uint8), _disc(r))
    # a closed hole that is not quite empty is a detector miss, not a gap we see the background through
    n, label, stat, _ = cv2.connectedComponentsWithStats((mask < .22).astype(np.uint8))
    h, w = mask.shape
    for i in range(1, n):
        x, y, bw, bh, _a = stat[i]
        if x > 0 and y > 0 and x + bw < w and y + bh < h and mask[label == i].mean() > .08:
            bg[label == i] = 0
    # antennae and legs vanish under erosion: keep their centre line
    solid = (mask > .9).astype(np.uint8)
    thin = solid & (1 - cv2.dilate(cv2.morphologyEx(solid, cv2.MORPH_OPEN, _disc(r)), _disc(2)))
    fg |= cv2.erode(thin, _disc(2))
    # what the user painted wins over the detector
    if add is not None:
        bg[cv2.dilate(add.astype(np.uint8), _disc(12)) > 0] = 0
        fg[add > 0] = 1
    if remove is not None:
        fg[cv2.dilate(remove.astype(np.uint8), _disc(4)) > 0] = 0
        bg[remove > 0] = 1
    tri = np.full(mask.shape, .5)
    tri[fg > 0], tri[bg > 0] = 1, 0
    return tri


def refine(rgb, mask, add=None, remove=None):
    """Clean edge. Returns (alpha, insect colours, background colours) at the size of rgb."""
    from pymatting import estimate_alpha_cf, estimate_foreground_ml

    tri = trimap(mask, add=add, remove=remove)
    if not (tri == 1).any() or not (tri == 0).any():
        a = np.clip(mask, 0, 1).astype(np.float32)
        return a, rgb.copy(), rgb.copy()
    ys, xs = np.nonzero(tri > 0)
    h, w = mask.shape
    box = np.s_[max(ys.min() - 24, 0):min(ys.max() + 24, h), max(xs.min() - 24, 0):min(xs.max() + 24, w)]
    alpha = np.zeros(mask.shape)
    alpha[box] = estimate_alpha_cf(rgb[box].astype(np.float64), tri[box], laplacian_kwargs={"epsilon": 1e-6},
                                   cg_kwargs={"maxiter": 600, "rtol": 1e-5})
    alpha = np.clip((alpha - .04) / .92, 0, 1)
    f, b = estimate_foreground_ml(rgb.astype(np.float64), alpha, return_background=True)
    return alpha.astype(np.float32), np.clip(f, 0, 1).astype(np.float32), np.clip(b, 0, 1).astype(np.float32)


def upscale_layers(rgb, alpha, f, b, size=None):
    """Bring the layers to the size of rgb. The parts always add up to exactly the original photo."""
    size = rgb.shape[1::-1]
    a = np.clip(fit(alpha, size), 0, 1)[..., None]
    f, b = fit(f, size), fit(b, size)
    rest = rgb - (f * a + b * (1 - a))  # detail the small layers do not hold
    return a[..., 0], f + rest, b + rest


def focus_map(rgb, alpha, like=None):
    """0..1: how sharp each part of the insect is. like: the area whose sharpest parts count as 1."""
    light = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
    solid = (alpha > .9).astype(np.float32)
    if solid.sum() < 50:
        return np.zeros(alpha.shape, np.float32)
    e = np.abs(light - cv2.GaussianBlur(light, (0, 0), 1.6)) * cv2.erode(solid, np.ones((9, 9)))
    e = blur(e, 14) / np.maximum(blur(solid, 14), .15)
    return np.clip(e / max(float(np.percentile(e[(solid if like is None or (like > .9).sum() < 50 else like > .9) > 0], 92)), 1e-6), 0, 1).astype(np.float32)


def _antennae(rgb, alpha, mask, size, inner):
    """(x, y, strength) where thin free-ended lines leave the body; antennae are the longest and thinnest."""
    k = 700 / size
    small = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    to = small.shape[1::-1]
    a, m = fit(alpha, to), fit(mask, to)
    whole = ((reach(small, a, m) > 0) | (a > .4)).astype(np.uint8)
    n, label, stat, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(whole, cv2.MORPH_OPEN, _disc(11)))
    if n < 2:
        return []
    body = (label == 1 + stat[1:, 4].argmax()).astype(np.uint8)
    away = cv2.distanceTransform(1 - body, cv2.DIST_L2, 5)
    n, label, stat, _ = cv2.connectedComponentsWithStats(whole & (1 - cv2.dilate(body, _disc(3))))
    out = []
    for i in range(1, n):
        x, y, w, h, area = stat[i]
        if area < 60 or (not inner[0] and x <= 1) or (not inner[1] and y <= 1) or (not inner[2] and x + w >= to[0] - 1) or (not inner[3] and y + h >= to[1] - 1):
            continue  # it leaves the photo, so its free end is unknown
        ys, xs = np.nonzero(label == i)
        d = away[ys, xs]
        length = float(d.max() - d.min())
        if d.min() < 14 and length > 45:
            out.append((xs[d.argmin()] / to[0], ys[d.argmin()] / to[1], length * float(np.hypot(w, h)) / area))
    return out


def _round_shapes(light, radii):
    """How much each point looks like the centre of a disc, dark or bright."""
    gx, gy = cv2.Sobel(light, cv2.CV_32F, 1, 0), cv2.Sobel(light, cv2.CV_32F, 0, 1)
    size = np.hypot(gx, gy) + 1e-6
    h, w = light.shape
    ys, xs = np.nonzero(size > np.percentile(size, 60))
    ux, uy = gx[ys, xs] / size[ys, xs], gy[ys, xs] / size[ys, xs]
    side = ((np.arctan2(uy, ux) + np.pi) / (2 * np.pi) * 8).astype(int) % 8
    best, size_of = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for r in radii:
        for sign in (-1, 1):
            px, py = np.round(xs + sign * ux * r).astype(int), np.round(ys + sign * uy * r).astype(int)
            ok = (px >= 0) & (py >= 0) & (px < w) & (py < h)
            votes = []
            for d in range(8):  # by direction, so that one straight edge does not count as a circle
                q = ok & (side == d)
                v = np.bincount(py[q] * w + px[q], minlength=w * h).reshape(h, w).astype(np.float32)
                votes.append(cv2.GaussianBlur(v, (0, 0), max(r * .22, 1)))
            v = np.sort(np.array(votes), 0)[2:6].mean(0) * r
            size_of = np.where(v > best, r, size_of)
            best = np.maximum(best, v)
    return best, size_of


def guess_eye(rgb, alpha, mask, focus, frame):
    """Best guess for the eye, as (x, y, radius / width): a round, sharp shape near the place the antennae grow from."""
    h, w = alpha.shape
    size = max(frame[2] * w, frame[3] * h, 60)
    x0, y0 = int(max(frame[0] * w - .08 * size, 0)), int(max(frame[1] * h - .08 * size, 0))
    x1, y1 = int(min((frame[0] + frame[2]) * w + .08 * size, w)), int(min((frame[1] + frame[3]) * h + .08 * size, h))
    edges = x0 > 0, y0 > 0, x1 < w, y1 < h
    rgb, alpha, mask, focus = (v[y0:y1, x0:x1] for v in (rgb, alpha, mask, focus))
    k = 520 / size
    small = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    to = small.shape[1::-1]
    a, f = fit(alpha, to), fit(focus, to)
    light = np.sqrt(np.clip(cv2.cvtColor(np.clip(small, 0, 1).astype(np.float32), cv2.COLOR_RGB2GRAY), 0, 1))
    inside = (blur((a > .5).astype(np.float32), 4) > .8).astype(np.uint8)
    solid = cv2.morphologyEx(inside, cv2.MORPH_OPEN, _disc(12))  # not on a leg or an antenna
    n, label, stat, _ = cv2.connectedComponentsWithStats(solid)
    solid = np.isin(label, [i for i in range(1, n) if stat[i, 4] > .02 * inside.sum()]).astype(np.uint8)
    inside = (solid if solid.any() else inside).astype(np.float32)
    if not inside.any():
        return .5, .5, .035
    score, radius = _round_shapes(cv2.GaussianBlur(light, (0, 0), 1.5), (9, 12, 15, 19, 24, 30))
    score = score * inside * (.3 + f)
    roots = _antennae(rgb, alpha, mask, size, edges)
    if roots:
        gx, gy = np.arange(to[0], dtype=np.float32)[None], np.arange(to[1], dtype=np.float32)[:, None]
        top = max(r[2] for r in roots)
        near = sum((r[2] / top) ** 1.5 * np.exp(-((gx - r[0] * to[0]) ** 2 + (gy - r[1] * to[1]) ** 2) / (.13 * 520) ** 2) for r in roots)
        score = score * (.12 + near)
    y, x = np.unravel_index(np.argmax(score), score.shape)
    return (float((x / to[0] * (x1 - x0) + x0) / w), float((y / to[1] * (y1 - y0) + y0) / h),
            float(np.clip(radius[y, x] * .9 / k / w, .006, .12)))


def reach(rgb, alpha, mask):
    """Everything that belongs to the insect, for framing only: also antennae and legs that the mask lost.

    Thin lines that start at the body are followed outwards. A grass stem may be followed too, which only
    leaves more room, so mistakes here are harmless."""
    h, w = alpha.shape
    body = (np.maximum(alpha, mask) > .5).astype(np.uint8)
    if body.sum() < 200:
        return body
    ys, xs = np.nonzero(body)
    bw, bh = xs.max() - xs.min(), ys.max() - ys.min()
    light = (cv2.GaussianBlur(cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2GRAY), (0, 0), 1) * 255).astype(np.uint8)
    k = _disc(7)
    line = np.maximum(cv2.morphologyEx(light, cv2.MORPH_TOPHAT, k), cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, k)).astype(np.float32)
    line = line / (12 + .25 * blur(light.astype(np.float32), 20))           # a faint line counts on a dark background
    near = cv2.distanceTransform(1 - body, cv2.DIST_L2, 5) <= max(max(bw, bh) * .45, 12)
    thin = ((line > .42) & near & (body == 0)).astype(np.uint8)
    thin = cv2.morphologyEx(thin, cv2.MORPH_CLOSE, _disc(3))
    n, label, stat, _ = cv2.connectedComponentsWithStats(thin)
    touch = np.unique(label[cv2.dilate(body, _disc(6)) > 0])
    out = body.copy()
    for i in touch:
        x, y, cw, ch, area = stat[i]
        length = float(np.hypot(cw, ch))
        if i and length > 25 and area < length * 14 and not (x == 0 or y == 0 or x + cw == w or y + ch == h):
            out[label == i] = 1
    return out


def grow(rgb, mask, add, remove=None):
    """Extend a brush stroke to the whole part it touches: a line along a leg takes the leg."""
    h, w = mask.shape
    k = 700 / w
    size = (700, max(round(h * k), 1))
    small = (np.clip(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), 0, 1) * 255).astype(np.uint8)
    seed = cv2.resize(add.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    have = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > .9
    if not seed.any():
        return add
    g = np.full(seed.shape, cv2.GC_PR_BGD, np.uint8)
    width = max(int(np.ceil(cv2.distanceTransform(seed.astype(np.uint8), cv2.DIST_L2, 3).max())), 2)
    g[cv2.dilate(seed.astype(np.uint8), _disc(width * 10)) == 0] = cv2.GC_BGD   # only near the stroke
    g[seed] = cv2.GC_FGD
    if remove is not None:
        g[cv2.resize(remove.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0] = cv2.GC_BGD
    try:
        cv2.grabCut(small, g, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return add
    part = ((g == cv2.GC_FGD) | (g == cv2.GC_PR_FGD)).astype(np.uint8)
    part = cv2.morphologyEx(part, cv2.MORPH_OPEN, _disc(1)) | seed
    _, label = cv2.connectedComponents((part | have).astype(np.uint8))
    part = np.isin(label, np.unique(label[seed])) & (part > 0)
    out = cv2.resize(part.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    inner = cv2.erode(out, _disc(4))                                            # the edge itself is left to refine()
    return (inner | add.astype(np.uint8)).astype(np.uint8)


def snap(rgb, stroke, off=None, known=None):
    """A rough painted mask, drawn in to the part it covers: what differs from the surroundings just outside it.

    rgb: uint8. The masks are 0..1. off: where the eraser went. known: the insect as already found.
    The stroke comes back as it was when nothing in it stands out, for example when it lies inside a larger part."""
    solid = (stroke > .5).astype(np.uint8)
    ys, xs = np.nonzero(solid)
    if len(xs) == 0:
        return stroke
    h, w = stroke.shape
    r = max(float(cv2.distanceTransform(cv2.copyMakeBorder(solid, 1, 1, 1, 1, cv2.BORDER_REPLICATE), cv2.DIST_L2, 3).max()), 1.5)
    pad = int(r * 5) + 8
    cut = np.s_[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]
    solid = solid[cut]
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb[cut], (0, 0), .8).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    lab[..., 1:] *= 1.5
    out = cv2.distanceTransform(1 - solid, cv2.DIST_L2, 5)
    ring = ((out > max(r * .25, 2)) & (out < r * 2 + 4)).astype(np.float32)
    if known is not None and ring[known[cut] < .3].sum() > 20:
        ring[known[cut] >= .3] = 0
    if ring.sum() < 20:
        return stroke
    # the surroundings, continued into the stroke; a second look leaves out what is not typical there
    mixed = None
    for _ in range(3):
        share = blur(ring, r * 1.4) + 1e-6
        near = np.dstack([blur(lab[..., i] * ring, r * 1.4) for i in range(3)]) / share[..., None]
        away = np.linalg.norm(lab - near, axis=2)
        spread = blur(away * ring, r * 1.4) / share
        mixed = spread if mixed is None else mixed
        ring = ring * (away < 1.6 * spread + 1)
    there = solid > 0
    if off is not None:
        there &= off[cut] < .5
    score = away / (spread + 1.5)
    v = np.clip(score[there] * 10, 0, 255).astype(np.uint8)
    level = max(cv2.threshold(v, 0, 1, cv2.THRESH_OTSU)[0] / 10 * .8, 1.6)
    part = ((score > level) & there).astype(np.uint8)
    part = cv2.morphologyEx(part, cv2.MORPH_CLOSE, _disc(max(int(r * .3), 1))) & there
    n, label, stat, _ = cv2.connectedComponentsWithStats(part)
    keep = [i for i in range(1, n) if stat[i, cv2.CC_STAT_AREA] > max(.02 * there.sum(), 6)]
    part = np.isin(label, keep).astype(np.float32)
    kept = part.sum() / there.sum()
    if kept < .08:
        return stroke
    # where the surroundings are other legs or the body they say little: there the middle of the stroke is taken
    busy = mixed > 1.7 * np.percentile(mixed[there], 35) + 2
    if known is not None:
        busy |= blur((known[cut] > .5).astype(np.float32), r) > .1
    poor = blur(part, r * .8) < .45 * kept * blur(there.astype(np.float32), r * .8)
    depth = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
    core = there & busy & poor & (depth > r * (1 - min(kept * 1.1, 1)))
    part = np.maximum(part, core)
    part = (cv2.morphologyEx(part.astype(np.float32), cv2.MORPH_CLOSE, _disc(max(int(r * .3), 1))) * there).astype(np.float32)
    res = np.zeros_like(stroke)
    res[cut] = cv2.GaussianBlur(part, (0, 0), .9)
    return res


SMALLER = .97   # how close in quality a larger outline must be to win over one inside it
CENTRE = .5     # how much it matters that the click is near the middle


def fit_eye(rgb, x, y, r, alpha=None):
    """Fit an ellipse to the eye outline near (x, y). r: rough radius / width.

    Returns (x, y, rx, ry, angle): centre and radii as shares (radii of the width), angle of rx in degrees.
    alpha: given when (x, y) is only a guess; then the search is wider and stays inside the insect.
    Many ellipses are tried; the winner has an edge along its whole outline. Without one, a circle comes back."""
    h, w = rgb.shape[:2]
    plain = float(x), float(y), float(r), float(r), 0.
    half, rad = 150, 50.                                     # a patch where the rough radius is 50 pixels
    k = rad / max(r * w, 2)
    m = np.float32([[1 / k, 0, x * w - half / k], [0, 1 / k, y * h - half / k]])
    patch = cv2.warpAffine(rgb.astype(np.float32), m, (2 * half, 2 * half), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    lab = cv2.GaussianBlur(cv2.cvtColor(np.clip(patch, 0, 1), cv2.COLOR_RGB2LAB), (0, 0), 2.2)
    loose = alpha is not None
    if loose:
        body = cv2.warpAffine(alpha.astype(np.float32), m, (2 * half, 2 * half), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        body = cv2.GaussianBlur(body, (0, 0), 3)
    turns = np.arange(40) * 2 * np.pi / 40
    cos_t, sin_t = np.cos(turns), np.sin(turns)

    def score(c):
        """c: rows of (cx, cy, a, b, angle)"""
        ca, sa = np.cos(c[:, 4:5]), np.sin(c[:, 4:5])
        ex, ey = c[:, 2:3] * cos_t, c[:, 3:4] * sin_t
        nx, ny = cos_t / c[:, 2:3], sin_t / c[:, 3:4]
        n = np.hypot(nx, ny)
        nx, ny = nx / n, ny / n
        px, py = c[:, 0:1] + ex * ca - ey * sa, c[:, 1:2] + ex * sa + ey * ca
        qx, qy = nx * ca - ny * sa, nx * sa + ny * ca

        def look(d):
            return cv2.remap(lab, (px + qx * d).astype(np.float32), (py + qy * d).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        step = look(4) - look(-4)                            # colour just outside minus just inside
        size = np.linalg.norm(step, axis=2)
        centred = size.mean(1) / peak                        # breaks ties: the middle of a wide edge
        size = np.minimum(size / strong, 1.4)
        mean = step.mean(1)                                  # the same change all round is a real outline
        steady = np.linalg.norm(mean, axis=1) / strong
        dx, dy = half - c[:, 0], half - c[:, 1]
        if loose:
            off = np.hypot(dx, dy) / rad
        else:                                                # people click near the middle: measure it in the ellipse's own size
            off = np.hypot((dx * ca[:, 0] + dy * sa[:, 0]) / c[:, 2], (dy * ca[:, 0] - dx * sa[:, 0]) / c[:, 3])
        area = np.log(np.sqrt(c[:, 2] * c[:, 3]) / rad)
        oval = np.maximum(c[:, 2:4].max(1) / c[:, 2:4].min(1) - 1.6, 0)
        out = 0
        if loose:
            inner = cv2.remap(body, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR)
            rim = cv2.remap(body, (px + qx * 9).astype(np.float32), (py + qy * 9).astype(np.float32), cv2.INTER_LINEAR)
            out = 1.5 * (1 - inner.mean(1)) + 1.2 * (1 - rim.mean(1))   # the outline of the head is not the outline of the eye
        return size.mean(1) + .25 * centred + .8 * np.percentile(size, 20, axis=1) + .5 * np.minimum(steady, 1) - (.07 if loose else CENTRE) * off ** 2 - out - .35 * area ** 2 - .5 * oval

    gx, gy = cv2.Sobel(lab, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(lab, cv2.CV_32F, 0, 1) / 8
    grad = np.sqrt((gx ** 2 + gy ** 2).sum(2))
    strong = max(float(np.percentile(grad[half - 110:half + 110, half - 110:half + 110], 90)) * 8, 3.)
    peak = max(float(grad.max()) * 8, 3.)
    rng = np.random.default_rng(0)
    n, far = (22000, .9) if loose else (9000, .5)
    c = np.stack([half + rng.normal(0, far * rad, n), half + rng.normal(0, far * rad, n), rad * np.exp(rng.uniform(-.75, .75, n)),
                  rad * np.exp(rng.uniform(-.75, .75, n)), rng.uniform(0, np.pi, n)], 1)
    v = score(c)
    # keep several different answers, not only the best one
    found, order = [], np.argsort(-v)
    for q in c[order[:1500]]:
        if all(np.hypot(*(q[:2] - o[:2])) > .3 * rad or abs(np.log(q[2] * q[3] / o[2] / o[3])) > .5 for o in found):
            found.append(q)
            if len(found) == 14:
                break
    c = np.array(found)
    for spread in (.16, .09, .05, .025, .012):               # look closer and closer round each of them
        k_ = 220
        z = rng.normal(0, spread, (len(c), k_, 5))
        z[:, 0] = 0
        t = np.repeat(c[:, None], k_, 1)
        t[..., :2] += z[..., :2] * rad
        t[..., 2:4] *= np.exp(z[..., 2:4])
        t[..., 4] += z[..., 4] * 2
        v = score(t.reshape(-1, 5)).reshape(len(c), k_)
        c = t[np.arange(len(c)), v.argmax(1)]
    v = v.max(1)
    # a patch of colour inside the eye can also have a clear outline: prefer a larger shape that contains it
    win = int(v.argmax())
    for i in np.argsort(c[:, 2] * c[:, 3]):
        if v[i] > SMALLER * v.max() and c[i, 2] * c[i, 3] > 1.3 * c[win, 2] * c[win, 3]:
            d = c[win, :2] - c[i, :2]
            ca, sa = np.cos(c[i, 4]), np.sin(c[i, 4])
            if np.hypot((d[0] * ca + d[1] * sa) / c[i, 2], (d[1] * ca - d[0] * sa) / c[i, 3]) < .7:
                win = int(i)
    cx, cy, a, b, turn = c[win]
    if v.max() < 1.05:
        return plain
    return (float((cx / k + m[0, 2]) / w), float((cy / k + m[1, 2]) / h), float(a / k / w), float(b / k / w), float(np.degrees(turn) % 180))
