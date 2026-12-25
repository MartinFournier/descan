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
