# Macro Editor

A Windows desktop app that automatically edits macro photos of insects. Drop in a photo, choose one of four finished versions, fine-tune it by hand if you like, and save at full resolution.

![Four suggested versions](docs/versions.png)

## Why

Macro photos often come out flat: the insect blends into the background, fine detail looks soft, and good editing means masking the subject by hand. This project does that work automatically, for a macro photographer who would rather be out taking pictures than learning Lightroom. Everything runs locally, and photos never leave the computer.

## Features

- Opens camera RAW (including Canon CR3), JPEG, PNG and TIFF
- Suggests four versions: Natural, Dramatic, Rich color and Close-up
- Masks the insect automatically, and lets you correct the mask with a rough brush stroke
- Edits each area separately: whole photo, insect, eye, background, and any number of hand-painted masks
- Copies the edit from one place to another with a brush: sample the body, paint a missed leg, and it gets the same look
- Shows the original and the edited photo side by side, with linked zoom
- Removes dust spots with one click
- Remembers every photo's edits between sessions
- Crop, straighten, rotate and flip, with undo and redo
- Saves JPEG, PNG or 16-bit TIFF, and never overwrites the original

![Manual editor](docs/editor.png)

## How it works

1. **RAW development.** LibRaw decodes the file. Its tone curve and colors are then fitted to the camera's own embedded preview, and grain is removed in proportion to the measured noise.
2. **Segmentation.** IS-Net, a neural network running on the CPU through ONNX Runtime, produces a rough mask of the insect. Photos with deep shadows get a second look on a brightened copy, which finds legs and claws hidden in the dark.
3. **Alpha matting.** Closed-form matting refines the edge down to single hairs. Foreground and background colors are estimated separately, so strong edits leave no halo.
4. **Focus map.** Local detail is measured across the insect, so texture and sharpening are added only where the photo is in focus.
5. **Eye detection.** A radial-symmetry search finds round shapes, weighted by focus and by distance from the base of the antennae. An ellipse is then fitted to the eye's outline. It is a guess: one click corrects it, and the ellipse can be adjusted by hand.
6. **Mask correction.** GrabCut extends a brush stroke to the whole body part it touches. Brush strokes on a painted area are drawn in to the part they cover, by matting outward from the middle of the stroke.
7. **Rendering.** Insect and background are edited as separate layers in CIELAB. Full-size files are processed in strips, several at a time, as many as the free memory allows.

The editing rules (gentle color, detail only where in focus, calm backgrounds, room in front of the insect) are based on published guides by macro photographers.

## Technologies

Python, PySide6 (Qt), OpenCV, NumPy, ONNX Runtime, PyMatting, rawpy (LibRaw), Pillow, pytest

The heavy work runs in a separate process, so the window stays responsive.

## Install (Windows)

Requires Python 3.10 to 3.13.

1. Download the repository as a ZIP and extract it.
2. Double-click `Install.bat`. It creates a virtual environment and a desktop shortcut.

The first photo also downloads the segmentation model (about 180 MB). After that, no internet connection is needed.

## Command line

```
pip install -r requirements.txt
python -m macro_editor IMG_1234.CR3 -o edited
```

## Tests

```
pip install pytest
python -m pytest
```

## Status

A work in progress. The interface is in Hebrew.

Built with Claude as an exercise in AI-assisted development.
