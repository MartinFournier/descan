import sys

import cv2
import numpy as np
import pytest
from PIL import Image, ImageCms

from descan import ingest
from descan.blank import Blank
from descan.imageio import Look, read_look


def write_scan(path, shade):
    """White lid, two well-separated prints."""
    image = np.full((400, 600, 3), 245, np.uint8)
    image[60:340, 40:240] = shade
    image[60:340, 360:560] = shade
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def split(monkeypatch, *args):
    command = ["descan-split", *args, "--recursive", "--no-auto-orient"]
    monkeypatch.setattr(sys, "argv", list(map(str, command)))
    return ingest.main()


@pytest.mark.parametrize("other", ["box2/scan001.png", "box1/SCAN001.jpg"])
@pytest.mark.parametrize("flag", ["--overwrite", "--dry-run", "--verbose"])
def test_scans_of_one_name_are_refused(tmp_path, monkeypatch, caplog, other, flag):
    scans, out = tmp_path / "scans", tmp_path / "out"
    write_scan(scans / "box1/scan001.png", 30)
    write_scan(scans / other, 90)
    assert split(monkeypatch, scans, out, flag) == 2
    assert str(scans / other) in caplog.text
    assert not out.exists()


def test_scans_of_different_names_are_split(tmp_path, monkeypatch):
    scans, out = tmp_path / "scans", tmp_path / "out"
    write_scan(scans / "box1/scan001.png", 30)
    write_scan(scans / "box2/scan002.png", 90)
    assert split(monkeypatch, scans, out) == 0
    assert sorted(path.name for path in out.iterdir()) == [
        f"scan00{scan}_p0{photo}.png" for scan in (1, 2) for photo in (1, 2)
    ]


@pytest.mark.parametrize("kind", ["png", "tif", "jpg"])
def test_crops_keep_the_colour_profile_and_resolution(tmp_path, monkeypatch, kind):
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    scans, out = tmp_path / "scans", tmp_path / "out"
    write_scan(scans / "plain.png", 30)
    with Image.open(scans / "plain.png") as scan:
        scan.save(scans / f"scan.{kind}", dpi=(600, 600), icc_profile=profile)
    assert split(monkeypatch, scans, out) == 0
    look = read_look(out / "scan_p01.png")
    assert look.profile == profile
    assert look.dpi == pytest.approx(600, abs=0.01)
    plain = read_look(out / "plain_p01.png")
    assert (plain.profile, plain.dpi) == (None, None)


def write_prints(path, *seeds):
    """White lid with two textured prints."""
    image = np.full((400, 600, 3), 245, np.uint8)
    for left, seed in zip((40, 360), seeds, strict=True):
        noise = np.random.default_rng(seed).integers(20, 120, (28, 20, 3), np.uint8)
        image[60:340, left : left + 200] = cv2.resize(noise, (200, 280))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def test_another_scan_of_that_name_is_an_error(tmp_path, monkeypatch, caplog):
    out = tmp_path / "out"
    write_prints(tmp_path / "box1/scan001.png", 1, 2)
    write_prints(tmp_path / "box2/scan001.png", 3, 4)
    write_prints(tmp_path / "box2/scan002.png", 5, 6)
    assert split(monkeypatch, tmp_path / "box1", out) == 0
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    (out / "scan001_p01.png").unlink()  # the free number isn't taken either
    del before["scan001_p01.png"]
    assert split(monkeypatch, tmp_path / "box2", out, "--dry-run") == 1
    assert split(monkeypatch, tmp_path / "box2", out, "--debug") == 1
    assert f"Rename {tmp_path / 'box2/scan001.png'}" in caplog.text
    after = {path.name: path.read_bytes() for path in out.glob("*.png")}
    assert after.keys() - before.keys() == {"scan002_p01.png", "scan002_p02.png"}
    assert before.items() <= after.items()
    assert not (out / "debug/scan001_detections.png").exists()
    assert split(monkeypatch, tmp_path / "box2", out, "--overwrite") == 1
    assert before.items() <= {p.name: p.read_bytes() for p in out.glob("*.png")}.items()
    # Its own crops can be replaced.
    assert split(monkeypatch, tmp_path / "box1", out, "--overwrite") == 0
    assert (out / "scan001_p01.png").exists()


def test_a_scan_can_be_split_again_after_its_crops_changed(tmp_path, monkeypatch):
    scans, out = tmp_path / "scans", tmp_path / "out"
    write_prints(scans / "scan001.png", 1, 2)
    assert split(monkeypatch, scans, out) == 0
    assert split(monkeypatch, scans, out) == 0
    first, second = sorted(out.iterdir())
    second.unlink()
    turned = cv2.rotate(cv2.imread(str(first)), cv2.ROTATE_90_CLOCKWISE)
    cv2.imwrite(str(first), turned)
    assert split(monkeypatch, scans, out) == 0
    assert second.exists()
    second.unlink()
    cv2.imwrite(str(first), turned[10:-15, 20:-5])  # and trimmed
    assert split(monkeypatch, scans, out) == 0
    assert second.exists()


def shaded(path, prints=True, tint=(0.93, 0.985, 1.0), shape=(800, 1200)):
    """A yellowish lid, darker to the sides, with a mark; two prints or none."""
    height, width = shape
    across = 1 - 0.15 * np.abs(np.linspace(-1, 1, width))
    light = across[None, :, None] * np.array(tint)
    image = np.full((height, width, 3), 244.0)
    image[700:760, 500:760] = 150
    if prints:
        for left, seed in ((90, 1), (690, 2)):
            tiles = np.random.default_rng(seed).integers(20, 200, (9, 9, 3), np.uint8)
            image[80:640, left : left + 400] = cv2.resize(tiles, (400, 560))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (image * light).round().astype(np.uint8))


def test_a_blank_scan_corrects_the_scanner(tmp_path, monkeypatch):
    scans, out = tmp_path / "scans", tmp_path / "out"
    shaded(scans / "scan.png")
    shaded(scans / "blank.png", prints=False)
    blank = ("--blank", scans / "blank.png")
    split(monkeypatch, scans, tmp_path / "without")
    assert len(list((tmp_path / "without").glob("scan_*"))) != 2
    assert split(monkeypatch, scans, out, *blank) == 0
    assert sorted(path.name for path in out.iterdir()) == [
        "scan_p01.png",
        "scan_p02.png",
    ]
    scan = cv2.imread(str(scans / "scan.png"))
    for path, left in zip(sorted(out.iterdir()), (90, 690), strict=True):
        crop = cv2.imread(str(path))
        assert crop.shape[0] >= 555 and crop.shape[1] >= 395
        # The scan's own pixels, not the corrected ones.
        inside = scan[300:340, left + 100 : left + 160]
        assert cv2.matchTemplate(crop, inside, cv2.TM_SQDIFF).min() == 0


def test_a_blank_scan_must_be_empty_and_of_the_same_area(tmp_path, monkeypatch, caplog):
    scans, out = tmp_path / "scans", tmp_path / "out"
    shaded(scans / "scan.png", tint=(1, 1, 1))
    assert split(monkeypatch, scans, out, "--blank", scans / "scan.png") == 2
    assert "the bed isn't empty" in caplog.text
    assert split(monkeypatch, scans, out, "--blank", tmp_path / "none.png") == 2
    cv2.imwrite(str(tmp_path / "open.png"), np.zeros((800, 1200, 3), np.uint8))
    assert split(monkeypatch, scans, out, "--blank", tmp_path / "open.png") == 2
    assert not out.exists()
    shaded(tmp_path / "wide.png", prints=False, shape=(800, 1500))
    split(monkeypatch, scans, out, "--blank", tmp_path / "wide.png")
    assert "scan.png: not the same area as the blank scan" in caplog.text
    assert list(out.iterdir())


@pytest.mark.parametrize(
    ("shape", "dpi", "fits"),
    [
        ((1000, 700), 300, True),
        ((2000, 1400), 600, True),  # another resolution
        ((2000, 1400), 300, False),  # an area twice as large
        ((2000, 1400), None, True),  # nobody can tell
        ((1000, 800), None, False),
    ],
)
def test_the_blank_scan_is_compared_by_real_size(shape, dpi, fits):
    blank = Blank(np.zeros((1, 1, 3)), (1000, 700), 300)
    assert blank.covers(np.zeros((*shape, 3)), Look(None, dpi)) == fits


def add_pale_print(path, level):
    image = cv2.imread(str(path)).astype(float)
    image[660:790, 820:1080] *= level / 244
    cv2.imwrite(str(path), image.round().astype(np.uint8))


def test_something_in_no_crop_is_reported(tmp_path, monkeypatch, caplog):
    scans, out = tmp_path / "scans", tmp_path / "out"
    for name in ("full", "pale", "only"):
        shaded(scans / f"{name}.png", prints=name != "only")
    shaded(scans / "blank.png", prints=False)
    for name in ("pale", "only"):
        add_pale_print(scans / f"{name}.png", 236)
    blank = ("--blank", scans / "blank.png")
    assert split(monkeypatch, scans, out, *blank, "--debug") == 0
    assert "pale.png: something isn't in any crop" in caplog.text
    assert "no crop of 2 scan(s)" in caplog.text
    assert "full.png" not in caplog.text
    red = {
        path.stem: int((cv2.imread(str(path)) == (0, 0, 255)).all(axis=2).sum())
        for path in (out / "debug").iterdir()
    }
    assert red["only_detections"] > red["full_detections"] * 5
    assert red["pale_detections"] > red["full_detections"] * 5
    # Photos over the limit are missing from the crops too.
    caplog.clear()
    split(monkeypatch, scans, tmp_path / "one", *blank, "--max-photos", 1)
    assert "full.png: something isn't in any crop" in caplog.text


def test_odd_crops_are_listed_whatever_the_resolution(tmp_path, monkeypatch, caplog):
    caplog.set_level("INFO")
    scans, out = tmp_path / "scans", tmp_path / "out"
    scans.mkdir()

    def scan(name, dpi, *boxes):
        image = np.full((1200, 1000, 3), 245, np.uint8)
        for x, y, width, height in boxes:
            image[y : y + height, x : x + width] = 60
        size = (1000 * dpi // 100, 1200 * dpi // 100)
        image = cv2.resize(image, size, interpolation=cv2.INTER_NEAREST)
        Image.fromarray(image).save(scans / name, dpi=(dpi, dpi))

    scan("a.png", 100, (100, 100, 600, 400), (100, 700, 600, 400))
    scan("b.png", 200, (100, 100, 600, 400), (100, 700, 600, 400))
    scan("c.png", 200, (0, 100, 600, 810))
    assert split(monkeypatch, scans, out) == 0
    listed = caplog.text.partition("Worth a second look:")[2]
    assert "c_p01.png: twice the size" in listed
    assert listed.count("_p0") == 1
    caplog.clear()
    assert split(monkeypatch, scans, out) == 0  # nothing new
    assert "second look" not in caplog.text


@pytest.mark.parametrize("overwrite", [(), ("--overwrite",)])
def test_shared_print_does_not_identify_its_sibling(tmp_path, monkeypatch, overwrite):
    out = tmp_path / "out"
    write_prints(tmp_path / "box1/scan001.png", 1, 2)
    write_prints(tmp_path / "box2/scan001.png", 1, 4)
    assert split(monkeypatch, tmp_path / "box1", out) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert split(monkeypatch, tmp_path / "box2", out, *overwrite) == 1
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_unverifiable_flat_crop_cannot_be_overwritten(tmp_path, monkeypatch):
    out = tmp_path / "out"
    write_scan(tmp_path / "box1/scan001.png", 40)
    write_scan(tmp_path / "box2/scan001.png", 90)
    assert split(monkeypatch, tmp_path / "box1", out) == 0
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    assert split(monkeypatch, tmp_path / "box2", out, "--overwrite") == 1
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
