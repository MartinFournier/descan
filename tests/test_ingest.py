import sys

import cv2
import numpy as np
import pytest
from PIL import Image, ImageCms

from descan import ingest
from descan.imageio import read_look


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
    assert split(monkeypatch, tmp_path / "box2", out, "--overwrite") == 0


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
