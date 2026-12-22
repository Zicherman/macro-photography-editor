import cv2
import numpy as np
import pytest
from PIL import Image

from macro_editor import edits, files, looks, subject
from macro_editor.session import Session


@pytest.fixture(autouse=True)
def fake_detector(monkeypatch):
    """A known oval 'insect', so the tests need no model."""
    def detect(rgb, progress=None):
        m = np.zeros(rgb.shape[:2], np.float32)
        h, w = m.shape
        cv2.ellipse(m, (int(w * .45), int(h * .5)), (int(w * .15), int(h * .25)), 0, 0, 360, 1, -1)
        return cv2.GaussianBlur(m, (0, 0), 3)
    monkeypatch.setattr(subject, "detect", detect)


def photo(w=1500, h=1000):
    r = np.random.default_rng(1)
    im = np.full((h, w, 3), (70, 90, 50), np.float32)
    spots = cv2.resize(r.uniform(90, 200, (h // 6, w // 6, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    m = np.zeros((h, w, 1), np.float32)
    cv2.ellipse(m, (int(w * .45), int(h * .5)), (int(w * .15), int(h * .25)), 0, 0, 360, 1, -1)
    return (im * (1 - m) + spots * m).astype(np.uint8)


@pytest.fixture
def jpg(tmp_path):
    p = tmp_path / "חרק.jpg"  # Hebrew names must work
    exif = Image.Exif()
    exif[0x0110] = "EOS R7"
    Image.fromarray(photo()).save(p, quality=95, exif=exif)
    return p


def test_export_keeps_original_and_exif(jpg, tmp_path):
    before = jpg.read_bytes()
    s = Session(jpg)
    out = s.export("natural", tmp_path / "out")
    again = s.export("natural", tmp_path / "out")
    assert jpg.read_bytes() == before
    assert out != again and out.exists() and again.exists()
    with Image.open(out) as im:
        assert im.getexif()[0x0110] == "EOS R7"


def test_tiff_is_16_bit(jpg, tmp_path):
    out = Session(jpg).export("drama", tmp_path, "tif")
    im = cv2.imdecode(np.frombuffer(out.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    assert im.dtype == np.uint16 and len(np.unique(im)) > 1000


def test_rotated_photo_opens_upright(tmp_path):
    p = tmp_path / "r.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.fromarray(photo()).save(p, exif=exif)
    rgb, saved = files.load(p)
    assert rgb.shape[:2] == (1500, 1000)
    e = Image.Exif()
    e.load(saved)
    assert e[0x0112] == 1


def test_layers_rebuild_the_photo_exactly():
    rgb = photo(3000, 2000).astype(np.float32) / 255
    small = cv2.resize(rgb, (1500, 1000), interpolation=cv2.INTER_AREA)
    a, f, b = subject.upscale_layers(rgb, *subject.refine(small, subject.detect(small)))
    assert np.abs(f * a[..., None] + b * (1 - a[..., None]) - rgb).max() < 1e-4


def test_strips_leave_no_seams(jpg):
    s = Session(jpg)
    whole = looks.render(s.alpha, s.f, s.b, s.focus, looks.LOOKS["drama"], s.stats)
    part = looks.render(s.alpha, s.f, s.b, s.focus, looks.LOOKS["drama"], s.stats, rows=(300, 700))
    assert np.abs(whole[300:700].astype(int) - part).mean() < .5


def test_preview_matches_full_size(tmp_path):
    p = tmp_path / "big.jpg"
    Image.fromarray(photo(3600, 2400)).save(p, quality=95)
    s = Session(p)
    for look in looks.LOOKS:
        small, full = s.preview(look), s.render_full(look)
        full = cv2.resize(full, small.shape[1::-1], interpolation=cv2.INTER_AREA)
        soft = [cv2.GaussianBlur(x.astype(np.float32), (0, 0), 4) for x in (small, full)]  # crops differ by part of a pixel
        assert np.abs(soft[0] - soft[1]).mean() < 2, look


def test_background_darkens_and_insect_does_not(jpg):
    s = Session(jpg)
    out = s.preview("drama", cropped=False).mean(2)
    src, a = s.small.mean(2) * 255, s.view_alpha()
    assert out[a < 12].mean() < src[a < 12].mean() * .7
    assert out[a > 242].mean() > src[a > 242].mean() * .9


@pytest.mark.parametrize("look", looks.LOOKS)
@pytest.mark.parametrize("eye", [(0, 0), (1, 1), (.5, .5)])
@pytest.mark.parametrize("size", [(6000, 4000), (4000, 6000)])
def test_crop_stays_inside(look, eye, size):
    for box in [(.3, .3, .2, .2), (0, 0, 1, 1), (.9, .9, .1, .1)]:
        for facing in (-1, 0, 1):
            x, y, w, h = looks.crop_box(size, box, looks.LOOKS[look], eye, facing)
            assert x >= 0 and y >= 0 and x + w <= 1.0001 and y + h <= 1.0001
            assert w * size[0] / (h * size[1]) == pytest.approx(.8 if look == "closeup" else size[0] / size[1], rel=.01)


def test_suggested_crops_are_gentle_and_keep_the_whole_insect():
    for box in [(.45, .45, .1, .1), (.5, .4, .25, .2), (.1, .1, .5, .6)]:
        for look in ("natural", "drama", "rich"):
            x, y, w, h = looks.crop_box((6000, 4000), box, looks.LOOKS[look], (.5, .5))
            assert w >= .68
            assert x <= box[0] and y <= box[1] and x + w >= box[0] + box[2] and y + h >= box[1] + box[3]


def test_lost_antennae_are_found_for_framing():
    im = np.full((800, 1200, 3), (.25, .3, .2), np.float32)
    mask = np.zeros((800, 1200), np.float32)
    cv2.ellipse(im, (600, 450), (150, 90), 0, 0, 360, (.7, .65, .5), -1)
    cv2.ellipse(mask, (600, 450), (150, 90), 0, 0, 360, 1, -1)
    cv2.line(im, (480, 400), (400, 270), (.6, .55, .45), 4, cv2.LINE_AA)
    x, y, w, h = looks.bounds(subject.reach(im, mask, mask).astype(np.float32))
    assert x * 1200 < 412 and y * 800 < 285


def test_edit_is_the_same_small_and_full_size(tmp_path):
    p = tmp_path / "big.jpg"
    Image.fromarray(photo(3600, 2400)).save(p, quality=95)
    s = Session(p)
    e = edits.new_edit((.1, .1, .7, .7), (.45, .5))
    e.area("insect").values.update(light=40, warmth=30, sharp=20)
    e.area("background").values.update(light=-30, color=-50, blur=40)
    e.area("eye").values.update(light=30)
    e.areas.append(edits.Area("m1", "1", values=dict(dict.fromkeys(edits.KEYS, 0), light=60), strokes=[edits.Stroke([(.2, .2), (.7, .3)], .06)]))
    for change in (dict(), dict(angle=7.), dict(flip=True, quarter=1)):
        for k, v in change.items():
            setattr(e.geometry, k, v)
        e.geometry.rect = edits.shrink_to_fit(e.geometry.rect, e.geometry.angle, edits.turned_size(s.size, e.geometry))
        small, full = s.preview("natural", edit=e), s.render_full("natural", edit=e)
        assert abs(full.shape[1] / full.shape[0] - small.shape[1] / small.shape[0]) < .01
        full = cv2.resize(full, small.shape[1::-1], interpolation=cv2.INTER_AREA)
        soft = [cv2.GaussianBlur(x.astype(np.float32), (0, 0), 4) for x in (small, full)]
        assert np.abs(soft[0] - soft[1]).mean() < 1.5, change


def test_areas_touch_only_their_place(jpg):
    s = Session(jpg)
    plain = s.preview("natural", cropped=False).astype(int)
    a = s.view_alpha()
    e = edits.new_edit((0, 0, 1, 1), None)
    e.area("background").values["light"] = -60
    out = s.preview("natural", edit=e).astype(int)
    assert np.abs(out - plain)[a == 255].max() <= 1 and (plain - out)[a == 0].mean() > 10
    e.area("background").on = False
    assert np.array_equal(s.preview("natural", edit=e), plain)


def test_turning_keeps_the_same_picture_in_the_crop():
    im = np.random.default_rng(0).integers(0, 255, (400, 600, 3), np.uint8)
    g = edits.Geometry((.1, .2, .4, .5))
    first = edits.place(im, g)
    edits.turn_right(g)
    assert np.array_equal(edits.place(im, g), np.rot90(first, -1))
    edits.flip_geometry(g)
    edits.flip_geometry(g)
    for _ in range(3):
        edits.turn_right(g)
    assert np.array_equal(edits.place(im, g), first)
    edits.flip_geometry(g)
    assert np.array_equal(edits.place(im, g), first[:, ::-1])
    edits.turn_right(g)
    before = edits.place(im, g)
    edits.flip_geometry(g)
    assert np.array_equal(edits.place(im, g), before[:, ::-1])


@pytest.mark.parametrize("angle", [-45, -10, 3, 30])
def test_crop_shrinks_to_stay_inside_a_tilted_photo(angle):
    r = edits.shrink_to_fit((0, 0, 1, 1), angle, (6000, 4000))
    assert edits.fits(r, angle, (6000, 4000)) and r[2] > .2


def test_painted_corrections_win(jpg):
    s = Session(jpg)
    s.refine([edits.Stroke([(.80, .12), (.87, .12)], .03), edits.Stroke([(.45, .5)], .04, erase=True)])
    h, w = s.alpha.shape
    assert s.alpha[int(.12 * h), int(.83 * w)] > .9 and s.alpha[int(.5 * h), int(.45 * w)] < .1


def test_no_insect_found(jpg, monkeypatch):
    monkeypatch.setattr(subject, "detect", lambda rgb, progress=None: np.zeros(rgb.shape[:2], np.float32))
    s = Session(jpg)
    assert not s.found_insect
    assert s.preview("closeup").size


def test_denoise_spares_clean_photos_and_calms_grain():
    clean = photo().astype(np.float32) / 255
    clean = cv2.GaussianBlur(clean, (0, 0), 3)
    assert files.denoise(clean) is clean
    noisy = np.clip(clean + np.random.default_rng(0).normal(0, .06, clean.shape), 0, 1).astype(np.float32)
    assert np.abs(files.denoise(noisy) - clean).mean() < np.abs(noisy - clean).mean() * .5


def test_unsupported_file(tmp_path):
    with pytest.raises(ValueError):
        files.load(tmp_path / "x.txt")
