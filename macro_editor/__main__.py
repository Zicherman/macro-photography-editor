"""python -m macro_editor photo.CR3 [-o folder]"""
import argparse
import sys
from pathlib import Path

from .session import edit_file


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="macro_editor", description="Four edited versions of each macro photo")
    p.add_argument("photos", nargs="+", type=Path)
    p.add_argument("-o", "--out", type=Path, help="default: a folder named 'edited' beside the photo")
    p.add_argument("--tiff", action="store_true", help="16-bit TIFF instead of JPEG")
    p.add_argument("--no-crop", action="store_true")
    p.add_argument("--eye", type=float, nargs=2, metavar=("X", "Y"), help="where the eye is, 0..1 from the top left")
    p.add_argument("--facing", choices=["left", "right", "camera"], default="camera")
    a = p.parse_args()
    facing = {"left": -1, "right": 1, "camera": 0}[a.facing]
    failed = 0
    for photo in a.photos:
        try:
            for f in edit_file(photo, a.out or photo.parent / "edited", "tif" if a.tiff else "jpg", a.eye, facing, not a.no_crop):
                print(f)
        except Exception as e:
            failed += 1
            print(f"{photo.name}: {e}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
