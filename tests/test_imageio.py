import shutil

import cv2
import numpy as np
import pytest
from PIL import Image

from descan.identity import read_photo_ids
from descan.imageio import Look, read_image, read_look, write_png

RGB = b"\0" * 16 + b"RGB " + b"profile" * 20
NOISE = np.random.default_rng(1).integers(0, 255, (30, 40, 3), np.uint8)


def test_a_profile_of_other_colours_is_dropped(tmp_path):
    # Gray and CMYK scans are read as RGB.
    gray = RGB.replace(b"RGB ", b"GRAY")
    path = tmp_path / "gray.png"
    Image.new("L", (40, 30)).save(path, icc_profile=gray, dpi=(300, 300))
    assert read_look(path).profile is None
    assert read_look(path).dpi == pytest.approx(300, abs=0.01)


def test_uneven_or_unreadable_details_are_left_out(tmp_path):
    path = tmp_path / "uneven.png"
    Image.new("RGB", (40, 30)).save(path, dpi=(300, 600))
    assert read_look(path) == Look()
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"no picture")
    assert read_look(broken) == Look()


@pytest.mark.skipif(not shutil.which("exiftool"), reason="needs exiftool")
def test_details_change_neither_the_pixels_nor_the_photo_id(tmp_path):
    plain, full = tmp_path / "plain.png", tmp_path / "full.png"
    write_png(plain, NOISE, 6)
    write_png(full, NOISE, 6, Look(RGB, 600))
    assert plain.read_bytes() != full.read_bytes()
    assert np.array_equal(read_image(full), NOISE)
    assert np.array_equal(cv2.imread(str(full)), NOISE)
    ids = read_photo_ids([plain, full])
    assert ids[plain] == ids[full]


def test_replacing_a_file_keeps_its_link_and_permissions(tmp_path):
    real, link = tmp_path / "real.png", tmp_path / "link.png"
    real.write_bytes(b"old")
    real.chmod(0o640)
    link.symlink_to(real)
    write_png(link, NOISE, 6)
    assert link.is_symlink()
    assert np.array_equal(read_image(real), NOISE)
    assert real.stat().st_mode & 0o777 == 0o640
    assert len(list(tmp_path.iterdir())) == 2


def test_exclusive_png_write_leaves_the_existing_name_intact(tmp_path):
    from descan.imageio import write_png

    path = tmp_path / "reserved.png"
    before = b"already here"
    path.write_bytes(before)
    with pytest.raises(FileExistsError):
        write_png(path, np.zeros((6, 8, 3), np.uint8), 0, overwrite=False)
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]
