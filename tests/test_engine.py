import cv2
import numpy as np
import pytest
from PIL import Image

from macro_editor import edits, files, looks, subject
from macro_editor.session import Session


real_detect = subject.detect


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
    e = edits.new_edit((.1, .1, .7, .7), edits.Eye(.45, .5, .05, .03, 30))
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


@pytest.mark.parametrize("truth", [(.5, .5, .04, .025, 20.), (.4, .55, .03, .03, 0.), (.6, .45, .05, .03, 100.)])
def test_ellipse_is_fitted_to_the_eye(truth):
    im = np.full((800, 1200, 3), (.7, .65, .5), np.float32)
    x, y, a, b, t = truth
    cv2.ellipse(im, ((x * 1200, y * 800), (2 * a * 1200, 2 * b * 1200), t), (.15, .1, .1), -1, cv2.LINE_AA)
    im = np.clip(im + np.random.default_rng(0).normal(0, .02, im.shape), 0, 1).astype(np.float32)
    e = subject.fit_eye(im, x + .008, y - .01, .034)
    got, want = (edits.area_mask(edits.Area("eye", ""), edits.Edit([], None, [edits.Eye(*v)]), (1200, 800)) > .5 for v in (e, truth))
    assert (got & want).sum() / (got | want).sum() > .9


def test_no_outline_gives_a_circle():
    im = np.full((400, 600, 3), .5, np.float32)
    assert subject.fit_eye(im, .5, .5, .03) == (.5, .5, .03, .03, 0.)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_flaws_are_covered_and_nothing_else_changes(dtype):
    top = np.iinfo(dtype).max
    gy, gx = np.mgrid[:600, :900]
    clean = np.dstack([.3 + gx / 2500, .4 + gy / 2000, .3 + gx / 3000]) + np.random.default_rng(0).normal(0, .006, (600, 900, 3))
    im = (np.clip(clean, 0, 1) * top).astype(dtype)
    dirty = im.copy()
    cv2.circle(dirty, (300, 200), 7, (0, 0, 0), -1)
    cv2.circle(dirty, (4, 590), 6, (top, top, top), -1)      # in the corner
    small = (dirty / (top / 255)).astype(np.uint8)
    spots = [edits.make_spot(small, 300 / 900, 200 / 600, 11 / 900), edits.make_spot(small, 4 / 900, 590 / 600, 10 / 900)]
    out = edits.heal(dirty, spots)
    near = np.hypot(gx - 300, gy - 200) < 11
    assert np.abs(out[near].astype(float) - im[near]).mean() / top < .02
    far = (np.hypot(gx - 300, gy - 200) > 14) & (np.hypot(gx - 4, gy - 590) > 14)
    assert np.array_equal(out[far], dirty[far]) and out.dtype == dtype


def test_flaws_are_covered_in_the_full_size_file(tmp_path):
    im = photo(3600, 2400)
    cv2.circle(im, (400, 300), 22, (255, 255, 255), -1)
    p = tmp_path / "d.jpg"
    Image.fromarray(im).save(p, quality=95)
    s = Session(p)
    spot = edits.make_spot((s.small * 255).astype(np.uint8), 400 / 3600, 300 / 2400, 32 / 3600)
    e = edits.new_edit((.05, .05, .5, .5), None)
    out = s.render_full("natural", edit=e, spots=[spot])
    assert out.shape[:2] == (1200, 1800)
    assert np.abs(out[180, 220].astype(int) - out[260, 420]).max() < 25


def test_strips_give_the_same_picture():
    r = np.random.default_rng(2)
    front, back = (cv2.GaussianBlur(r.integers(0, 255, (700, 900, 3), np.uint8), (0, 0), 1) for _ in "ab")
    alpha = np.zeros((700, 900), np.uint8)
    cv2.circle(alpha, (450, 350), 200, 255, -1, cv2.LINE_AA)
    e = edits.new_edit((0, 0, 1, 1), edits.Eye(.5, .5, .05, .03, 20))
    for values in ({}, {"light": 30, "sharp": 40, "blur": 50, "warmth": 10}):
        e.areas[1].values.update(values)
        whole = edits.compose(front, back, alpha, e)
        parts = edits.compose_strips(front, back, alpha, e, [], None, lambda: False)
        assert np.abs(whole.astype(int) - parts).max() <= 2
    assert edits.compose_strips(front, back, alpha, e, [], None, lambda: True) is None


def test_edit_keeps_white_white_and_fine_detail():
    r = np.random.default_rng(3)
    light = cv2.GaussianBlur(r.normal(0, 1, (400, 1800)).astype(np.float32), (0, 0), 1)
    photo = np.clip(.9 + .04 * light / light.std(), 0, 1)[..., None] * np.float32([.985, .99, 1])
    ones = np.ones(photo.shape[:2], np.float32)
    s = looks.Stats(0., 1., 0., (0., 0., 1., 1.))
    fine = lambda x: np.std(x - cv2.GaussianBlur(x, (0, 0), 2))
    for name, look in looks.LOOKS.items():
        out = looks.insect(photo, ones, look, s, 1.)
        a, b = (cv2.cvtColor(x.astype(np.float32), cv2.COLOR_RGB2LAB) for x in (photo, out))
        assert fine(b[..., 0]) > .9 * fine(a[..., 0]), name
        assert np.hypot(b[..., 1], b[..., 2]).mean() < 1.25 * np.hypot(a[..., 1], a[..., 2]).mean() + .3, name


def test_copied_area_looks_like_the_place_it_came_from():
    photo = np.full((400, 600, 3), 120, np.uint8)
    front, back = np.full_like(photo, 170), np.full_like(photo, 60)
    alpha = np.zeros((400, 600), np.uint8)
    alpha[:, :250] = 255
    e = edits.new_edit((0, 0, 1, 1), edits.Eye(.1, .5, .04, .03))
    e.areas[1].values["light"] = 30
    e.areas[3].values["light"] = -40
    base, values = edits.sample(e, .3, .5, 1.)
    assert (base, values["light"]) == ("insect", 30)
    e.areas[2].values["light"] = 90
    assert edits.sample(e, .1, .5, 1.)[1]["light"] == 100          # the eye, and never past the slider's end
    leg = edits.Area("m1", "leg", values=dict(values), strokes=[edits.Stroke([(.7, .5)], .1)], soft=0, base=base)
    e.areas.append(leg)
    out = edits.compose(front, back, alpha, e, extra=(front, back))
    assert np.array_equal(out[200, 420], out[200, 200]) and out[200, 420, 0] > out[200, 560, 0] + 60
    parts = edits.compose_strips(front, back, alpha, e, [], (front, back), lambda: False)
    assert np.abs(parts.astype(int) - out).max() <= 1
    assert edits.sample(e, .7, .5, 0.) == (base, values)            # a copy of the copy
    assert edits.sample(e, .9, .5, 0.)[0] == "background"


def test_snap_finds_the_leg_under_a_rough_stroke():
    rgb = np.full((600, 900, 3), 50, np.uint8)
    leg = np.zeros((600, 900), np.uint8)
    cv2.line(leg, (200, 100), (700, 450), 1, 14)
    rgb[leg > 0] = 160
    rgb = np.clip(cv2.GaussianBlur(rgb, (0, 0), 1) + np.random.default_rng(0).normal(0, 4, rgb.shape), 0, 255).astype(np.uint8)
    stroke = edits.paint([edits.Stroke([(210 / 900, 107 / 600), (690 / 900, 443 / 600)], .05)], (900, 600))
    got = subject.snap(rgb, stroke) > .5
    want = (leg > 0) & (stroke > .5)
    assert (got & want).sum() / (got | want).sum() > .85
    flat = np.full_like(rgb, 90)
    assert np.array_equal(subject.snap(flat, stroke), stroke)


def test_shadow_beside_a_copied_leg_does_not_turn_black():
    front, back = np.full((300, 400, 3), 5, np.uint8), np.full((300, 400, 3), 24, np.uint8)    # deep shadow: the insect's look is darker
    front[140:160, 100:300] = 120                                                              # and the leg in it
    e = edits.new_edit((0, 0, 1, 1), None)
    e.areas.append(edits.Area("m1", "", strokes=[edits.Stroke([(.3, .5), (.7, .5)], .2)], soft=0, base="insect"))
    out = edits.compose(front, back, np.zeros((300, 400), np.uint8), e, extra=(front, back))
    assert out.min() >= 22 and out[150, 200, 0] >= 118


def test_match_light_reaches_the_brightness_of_the_source():
    front = np.full((300, 400, 3), 110, np.uint8)
    front[:, 200:] = 45
    e = edits.new_edit((0, 0, 1, 1), None)
    leg = edits.Area("m1", "", strokes=[edits.Stroke([(.8, .5)], .1)], soft=0, base="insect", source=(.2, .5))
    e.areas.append(leg)
    alpha = np.full((300, 400), 255, np.uint8)
    show = lambda: edits.compose(front, front, alpha, e, extra=(front, front))
    leg.values["light"] = edits.match_light(e, leg, show())
    assert abs(int(show()[150, 320, 0]) - 110) <= 4
    assert abs(edits.match_light(e, leg, show()) - leg.values["light"]) <= 3


def test_copied_area_keeps_its_detail_in_shadow():
    grain = cv2.GaussianBlur(np.random.default_rng(5).normal(0, 1, (400, 1800)).astype(np.float32), (0, 0), 1.2)
    fine = lambda x: np.std(x[..., 1].astype(np.float32) - cv2.GaussianBlur(x[..., 1].astype(np.float32), (0, 0), 3))
    ones, s, kept = np.ones((400, 1800), np.float32), looks.Stats(.03, 1., 0., (.3, .2, .4, .6)), []
    e = edits.new_edit((0, 0, 1, 1), None)
    e.areas.append(edits.Area("m1", "", strokes=[edits.Stroke([(0, .5), (1, .5)], 1)], soft=0, base="insect"))
    for level in (.5, .12):
        photo = np.dstack([level * (1 + .08 * grain / grain.std())] * 3).astype(np.float32)
        pair = looks.render_layers(ones, photo, photo, ones, looks.LOOKS["rich"], s)
        out = edits.compose(*pair, np.zeros((400, 1800), np.uint8), e, extra=pair)
        kept.append(fine(out) / fine(photo * 255))
    assert kept[1] > .6 * kept[0] and kept[1] > 1.2


def test_parts_in_shadow_are_looked_for_on_a_brighter_copy(monkeypatch):
    class Net:
        looks = 0

        def get_inputs(self):
            return [type("I", (), {"name": "x"})]

        def run(self, _, feed):
            Net.looks += 1
            return [(feed["x"].max(axis=1, keepdims=True) > -.2).astype(np.float32)]     # sees only what is bright enough
    monkeypatch.setattr(subject, "_load_model", lambda progress: Net())
    photo = np.full((200, 300, 3), .01, np.float32)
    photo[50:100, 50:100], photo[50:100, 200:250] = .6, .08
    m = real_detect(photo)
    assert m[75, 75] > .9 and m[75, 225] > .9 and m[150, 150] < .1 and Net.looks == 2
    real_detect(np.clip(photo + .3, 0, 1))
    assert Net.looks == 3                                                                # a bright photo needs one look
