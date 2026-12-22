"""Opening photos (JPEG, TIFF, PNG and camera RAW) and saving results."""
from __future__ import annotations

import io
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

from .tools import edge_smooth

RAW_TYPES = {".cr3", ".cr2", ".nef", ".arw", ".dng", ".raf", ".orf", ".rw2"}
IMAGE_TYPES = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}
ORIENTATION = 0x0112


def is_supported(path) -> bool:
    return Path(path).suffix.lower() in RAW_TYPES | IMAGE_TYPES


def collect(paths):
    """Photos among the given files and folders. A RAW and a JPEG of the same shot count once, as RAW."""
    found = []
    for p in map(Path, paths):
        found += sorted(x for x in p.iterdir() if x.is_file()) if p.is_dir() else [p]
    best = {}
    for p in found:
        if not is_supported(p) or not p.is_file():
            continue
        key = (p.parent, p.stem.lower()) if p.suffix.lower() in RAW_TYPES | {".jpg", ".jpeg"} else p
        if key not in best or (p.suffix.lower() in RAW_TYPES and best[key].suffix.lower() not in RAW_TYPES):
            best[key] = p
    return list(best.values())


def original_of(path, names, more=()):
    """For a file this program saved ("photo - look.jpg"): (True, its original or None). Otherwise (False, None).

    names: the looks. more: other places to search, besides the file's own folder."""
    path = Path(path)
    m = re.match(rf"(.+) - (?:{'|'.join(map(re.escape, names))})(?: \d+)?$", path.stem)
    if not m:
        return False, None
    try:
        near = sorted(path.parent.iterdir())
    except OSError:
        near = []
    same = [p for p in [*near, *map(Path, more)] if p.stem == m[1] and is_supported(p) and p.is_file()]
    return True, min(same, key=lambda p: p.suffix.lower() not in RAW_TYPES, default=None)


def load(path):
    """Return (image, exif). image is float32 sRGB, 0..1, upright; exif is bytes or None."""
    path = Path(path)
    if not is_supported(path):
        raise ValueError("סוג הקובץ לא נתמך.")
    if not path.exists():
        raise FileNotFoundError("הקובץ לא נמצא. אולי הוא הועבר או שהכרטיס נותק.")
    try:
        return _load_raw(path) if path.suffix.lower() in RAW_TYPES else _load_image(path)
    except MemoryError:
        raise
    except Exception as e:
        raise ValueError("הקובץ פגום, או בפורמט שהתוכנה לא מכירה.") from e


def thumbnail(path, size=(240, 160)):
    """A quick small picture for the list, or None."""
    try:
        if Path(path).suffix.lower() in RAW_TYPES:
            import rawpy

            with open(path, "rb") as f, rawpy.imread(f) as raw:
                t = raw.extract_thumb()
                source = io.BytesIO(t.data) if t.format == rawpy.ThumbFormat.JPEG else None
        else:
            source = path
        if source is None:
            return None
        with Image.open(source) as im:
            im.draft("RGB", (size[0] * 2, size[1] * 2))
            im = ImageOps.exif_transpose(im).convert("RGB")
            return np.asarray(ImageOps.fit(im, size))
    except Exception:
        return None


def _load_image(path):
    deep = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED) if path.suffix.lower() in {".tif", ".tiff", ".png"} else None
    with Image.open(path) as im:
        exif = _exif_bytes(im)
        if deep is not None and deep.dtype == np.uint16:
            rgb = deep if deep.ndim == 2 else cv2.cvtColor(deep[..., :3], cv2.COLOR_BGR2RGB)
            rgb = np.dstack([rgb] * 3) if rgb.ndim == 2 else rgb
            return rgb.astype(np.float32) / 65535, exif
        icc = im.info.get("icc_profile")
        im = ImageOps.exif_transpose(im).convert("RGB")
        if icc:
            try:
                im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"))
            except ImageCms.PyCMSError:
                pass
        return np.asarray(im, np.float32) / 255, exif


def _load_raw(path):
    import rawpy

    with open(path, "rb") as f, rawpy.imread(f) as raw:  # an open file works with Hebrew folder names on Windows
        preview, exif = _embedded_preview(raw)
        rgb = raw.postprocess(use_camera_wb=True, output_bps=16, no_auto_bright=True,
                              highlight_mode=rawpy.HighlightMode.Blend).astype(np.float32) / 65535
    if preview is not None:
        rgb = match_tone(rgb, preview)
    return denoise(rgb), exif


def _embedded_preview(raw):
    """The JPEG the camera stored inside the RAW file: its look is our starting point."""
    import rawpy

    try:
        thumb = raw.extract_thumb()
    except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
        return None, None
    if thumb.format != rawpy.ThumbFormat.JPEG:
        return None, None
    with Image.open(io.BytesIO(thumb.data)) as im:
        exif = _exif_bytes(im)
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((1200, 1200))
        return np.asarray(im, np.float32) / 255, exif


def match_tone(rgb, preview):
    """Give flat RAW data the brightness curve and colour strength of the camera's own preview."""
    if (rgb.shape[0] > rgb.shape[1]) != (preview.shape[0] > preview.shape[1]):
        return rgb
    size = (400, max(round(400 * preview.shape[0] / preview.shape[1]), 8))
    a, b = (cv2.cvtColor(cv2.GaussianBlur(cv2.resize(x, size, interpolation=cv2.INTER_AREA), (0, 0), 2), cv2.COLOR_RGB2LAB)
            .reshape(-1, 3) for x in (rgb, preview))  # small and blurred: no grain, and tiny shifts do not matter
    edges = np.unique(np.percentile(a[:, 0], np.linspace(0, 100, 41)))
    which = np.clip(np.digitize(a[:, 0], edges) - 1, 0, max(len(edges) - 2, 0))
    points = [(np.median(a[which == i, 0]), np.median(b[which == i, 0])) for i in range(len(edges)) if (which == i).sum() > 20]
    if len(points) < 4:
        return rgb
    x, y = np.array(points).T
    y = np.maximum.accumulate(y)
    # carry the curve smoothly to black and white
    x = np.concatenate([[0], x, [100]])
    y = np.concatenate([[max(0, y[0] - (x[1]) * 1.0)], y, [max(y[-1], 100 if x[-2] > 90 else min(100, y[-1] + (100 - x[-2])))]])
    basis = lambda l, u, v: np.stack([u, v, l * u / 100, l * v / 100, np.ones_like(u), l / 100], -1)
    coef = np.linalg.lstsq(basis(*a.T), b[:, 1:], rcond=None)[0].astype(np.float32)
    out = np.empty_like(rgb)
    for top in range(0, len(rgb), 512):
        lab = cv2.cvtColor(rgb[top:top + 512], cv2.COLOR_RGB2LAB)
        color = basis(lab[..., 0], lab[..., 1], lab[..., 2]) @ coef
        lab[..., 0] = np.interp(lab[..., 0], x, y)
        lab[..., 1:] = color
        out[top:top + 512] = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
    return out


def noise_level(rgb):
    """Typical grain, in lightness units (0..1), measured where the photo is flat."""
    h, w = rgb.shape[:2]
    mid = rgb[h // 6:h * 5 // 6, w // 6:w * 5 // 6]
    light = cv2.cvtColor(mid, cv2.COLOR_RGB2LAB)[..., 0] / 100
    fine = np.abs(light - cv2.GaussianBlur(light, (0, 0), 1.5))
    cells = cv2.resize(fine, (max(w // 40, 1), max(h // 40, 1)), interpolation=cv2.INTER_AREA)
    return float(np.percentile(cells, 30)) * 1.6


def denoise(rgb):
    """Remove grain in proportion to how much there is; clean photos pass through untouched."""
    level = noise_level(rgb)
    if level < .006:
        return rgb
    out, pad = np.empty_like(rgb), 24
    for top in range(0, len(rgb), 512):
        a, z = max(top - pad, 0), min(top + 512 + pad, len(rgb))
        lab = cv2.cvtColor(rgb[a:z], cv2.COLOR_RGB2LAB)
        light = lab[..., 0] / 100
        clean = edge_smooth(edge_smooth(light, 2, (1.6 * level) ** 2), 4, (1.1 * level) ** 2)
        lab[..., 0] = (clean + (light - clean) * .12) * 100  # a trace of grain looks natural
        for c in (1, 2):
            lab[..., c] = edge_smooth(lab[..., c], 6, (350 * level) ** 2)
        res = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
        out[top:top + 512] = res[top - a:top - a + 512]
    return out


def _exif_bytes(im):
    if not len(im.getexif()):
        return None
    exif = Image.Exif()  # a copy: the image itself still needs its orientation tag
    try:
        exif.load(im.getexif().tobytes())
        exif[ORIENTATION] = 1  # the pixels will be upright
        return exif.tobytes()
    except Exception:  # some cameras write tags Pillow cannot write back
        return None


def save(path, rgb8_or_16, exif=None, quality=95):
    """Save without ever replacing an existing file. Returns the path that was written."""
    path = free_name(Path(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".tif", ".tiff"}:
        ok, data = cv2.imencode(".tif", cv2.cvtColor(rgb8_or_16, cv2.COLOR_RGB2BGR))
        if not ok:
            raise OSError(f"השמירה נכשלה: {path.name}")
        path.write_bytes(data.tobytes())
    else:
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        extra = {"exif": exif} if exif else {}
        if path.suffix.lower() != ".png":
            extra.update(quality=quality, subsampling=0)
        Image.fromarray(rgb8_or_16).save(path, icc_profile=icc, **extra)
    return path


def free_name(path: Path) -> Path:
    n, out = 2, path
    while out.exists():
        out = path.with_name(f"{path.stem} {n}{path.suffix}")
        n += 1
    return out
