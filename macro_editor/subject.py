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


def focus_map(rgb, alpha):
    """0..1: how sharp each part of the insect is."""
    light = cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_RGB2GRAY)
    solid = (alpha > .9).astype(np.float32)
    if solid.sum() < 50:
        return np.zeros(alpha.shape, np.float32)
    e = np.abs(light - cv2.GaussianBlur(light, (0, 0), 1.6)) * cv2.erode(solid, np.ones((9, 9)))
    e = blur(e, 14) / np.maximum(blur(solid, 14), .15)
    return np.clip(e / max(float(np.percentile(e[solid > 0], 92)), 1e-6), 0, 1).astype(np.float32)


def guess_eye(focus, alpha):
    """Best guess: the sharpest spot. Often right, not always, so the app asks for confirmation."""
    y, x = np.unravel_index(np.argmax(blur(focus * (alpha > .9).astype(np.float32), 20)), alpha.shape)
    return x / alpha.shape[1], y / alpha.shape[0]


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
    near = cv2.dilate(body, _disc(max(int(max(bw, bh) * .45), 12)))
    thin = ((line > .42) & (near > 0) & (body == 0)).astype(np.uint8)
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
