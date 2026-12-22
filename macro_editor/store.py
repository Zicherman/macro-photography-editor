"""Remembers each photo's edits between sessions. The photo itself and its folder are never touched."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from . import edits
from .subject import model_path

VERSION = 1


def folder() -> Path:
    return Path(os.environ.get("MACRO_EDITOR_DATA") or model_path().parent) / "edits"


def _file(path) -> Path:
    s = os.stat(path)  # name, size and time: the edits survive moving the photo to another folder
    return folder() / (hashlib.sha1(f"{Path(path).name}|{s.st_size}|{int(s.st_mtime)}".encode()).hexdigest() + ".json")


def save(path, data: dict | None):
    """data: look, eye, eye_shape, eye_sure, facing, fix, spots, edits. None forgets the photo."""
    try:
        file = _file(path)
        if data is None:
            file.unlink(missing_ok=True)
            return
        out = dict(data, version=VERSION, photo=Path(path).name)
        out["eye_shape"] = asdict(data["eye_shape"]) if data["eye_shape"] else None
        out["fix"] = [asdict(s) for s in data["fix"]]
        out["spots"] = [asdict(s) for s in data["spots"]]
        out["edits"] = {k: asdict(e) for k, e in data["edits"].items()}
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_suffix(".part")
        part.write_text(json.dumps(out, ensure_ascii=False, default=float), encoding="utf-8")
        part.replace(file)  # all or nothing, also when the computer goes off in the middle
    except OSError as e:
        print("edits were not saved:", e)


def load(path) -> dict | None:
    try:
        d = json.loads(_file(path).read_text(encoding="utf-8"))
        if d["version"] != VERSION:
            return None
        return {"look": d["look"], "eye": tuple(d["eye"]) if d["eye"] else None,
                "eye_shape": edits.Eye(**d["eye_shape"]) if d["eye_shape"] else None,
                "eye_sure": d["eye_sure"], "facing": d["facing"], "fix": [_stroke(s) for s in d["fix"]],
                "spots": [edits.Spot(**s) for s in d["spots"]], "edits": {k: _edit(e) for k, e in d["edits"].items()}}
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as e:
        print("could not read saved edits:", e)
        return None


def _stroke(d):
    return edits.Stroke([tuple(p) for p in d["points"]], d["size"], d["erase"], d.get("snap", False))


def _edit(d):
    areas = [edits.Area(a["id"], a["name"], a["on"], {k: a["values"].get(k, 0) for k in edits.KEYS},
                        [_stroke(s) for s in a["strokes"]], a["soft"],
                        a.get("base", ""), a.get("snap", False), a.get("shape", ""), tuple(a.get("source", ()))) for a in d["areas"]]
    for a in areas:             # version 0.6 kept this for the whole area, not for each stroke
        if a.snap and a.shape and not any(s.snap for s in a.strokes):
            for s in a.strokes:
                s.snap = not s.erase
    g = dict(d["geometry"], rect=tuple(d["geometry"]["rect"]))
    return edits.Edit(areas, edits.Geometry(**g), [edits.Eye(**e) for e in d["eyes"]], d["eyes_sure"])
