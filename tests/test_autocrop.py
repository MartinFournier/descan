import errno
import os
import shlex
import sys

import cv2
import numpy as np
import pytest

from descan import autocrop_review
from descan.imageio import Look, read_image, read_look, write_png


def test_trim_box_peels_white_side():
    # 100 tall x 200 wide, white; content only in the left third.
    image = np.full((100, 200, 3), 250, np.uint8)
    image[:, 0:60] = 40
    x0, y0, x1, y1 = autocrop_review.trim_box(
        image, lid_lightness=225.0, edge_fraction=0.9, margin_fraction=0.0
    )
    assert x0 == 0
    assert 55 <= x1 <= 70  # trimmed to just past the content edge
    assert (y0, y1) == (0, 100)


def test_trim_box_all_lid_is_noop():
    image = np.full((50, 50, 3), 255, np.uint8)
    assert autocrop_review.trim_box(image, 225.0, 0.9, 0.0) == (0, 0, 50, 50)


@pytest.fixture
def trim(monkeypatch):
    """Run the command, answering every crop with the same key."""

    def run(key, *args):
        monkeypatch.setattr(cv2, "waitKey", lambda *_: ord(key))
        for name in ("namedWindow", "imshow", "destroyAllWindows"):
            monkeypatch.setattr(cv2, name, lambda *_: None)
        monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
        monkeypatch.setattr(sys, "argv", ["descan-trim", *map(str, args)])
        return autocrop_review.main()

    return run


def write_crop(path, shade=30):
    """A crop with a wide white margin."""
    image = np.full((400, 400, 3), 250, np.uint8)
    image[100:300, 100:300] = shade
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)
    return path.read_bytes()


def test_flagged_crops_never_overwrite_each_other(tmp_path, trim, caplog):
    first = write_crop(tmp_path / "a/x_p01.png", 30)
    second = write_crop(tmp_path / "b/x_p01.png", 90)
    flagged = tmp_path / "to-split/x_p01.png"
    assert trim("f", tmp_path, "--recursive") == 1
    assert flagged.read_bytes() == first
    assert (tmp_path / "b/x_p01.png").read_bytes() == second
    assert "b/x_p01.png left in place" in caplog.text
    flagged.unlink()  # re-split
    assert trim("f", tmp_path, "--recursive") == 0
    assert flagged.read_bytes() == second
    assert trim("f", tmp_path, "--recursive") == 0  # already there
    assert flagged.read_bytes() == second


def test_the_command_for_flagged_crops_can_be_pasted(tmp_path, trim, caplog):
    folder = tmp_path / "Mum's photos"
    write_crop(folder / "x_p01.png")
    caplog.set_level("INFO")
    assert trim("f", folder) == 0
    command = caplog.text.split("(POSIX shell syntax):\n")[1].splitlines()[0]
    assert shlex.split(command) == [
        "descan-crop",
        str(folder / "to-split"),
        str(folder),
        "--replace",
    ]


def test_only_png_crops_are_trimmed(tmp_path, trim, caplog):
    before = write_crop(tmp_path / "photo.jpg")
    assert trim("y", tmp_path) == 2
    assert trim("y", tmp_path / "photo.jpg") == 2
    crop = tmp_path / "x_p01.PNG"
    write_crop(crop)
    assert trim("y", tmp_path) == 0
    assert (tmp_path / "photo.jpg").read_bytes() == before
    assert "1 file(s) that aren't PNG left alone" in caplog.text
    assert cv2.imread(str(crop)).shape[0] < 400


def test_trimming_keeps_the_colour_profile_and_resolution(tmp_path, trim):
    path = tmp_path / "x_p01.png"
    write_crop(path)
    profile = b"\0" * 16 + b"RGB " + b"profile"
    write_png(path, read_image(path), 6, Look(profile, 300))
    before = read_look(path)
    assert before.profile == profile
    assert trim("y", tmp_path) == 0
    assert read_image(path).shape[0] < 400
    assert read_look(path) == before


def test_a_crop_that_cannot_be_saved_stays_whole(tmp_path, trim, caplog, monkeypatch):
    before = write_crop(tmp_path / "x_p01.png")

    def full(_):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", full)
        assert trim("y", tmp_path) == 1
    assert "x_p01.png left as it was: [Errno" in caplog.text
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {"x_p01.png": before}
    assert trim("y", tmp_path) == 0


@pytest.mark.parametrize("lid", [(205, 232, 240), (212, 212, 212)])  # yellowed, gray
def test_a_blank_scan_tells_the_colour_of_the_lid(tmp_path, trim, caplog, lid):
    crop, blank = tmp_path / "crops/x_p01.png", tmp_path / "blank.png"
    write_crop(crop)
    image = cv2.imread(str(crop))
    image[(image == 250).all(axis=2)] = lid
    cv2.imwrite(str(crop), image)
    cv2.imwrite(str(blank), np.full((600, 400, 3), lid, np.uint8))
    assert trim("y", crop.parent) == 0
    assert cv2.imread(str(crop)).shape[0] == 400  # not seen as margin
    assert trim("y", crop.parent, "--blank", crop) == 2  # not an empty bed
    assert trim("y", crop.parent, "--blank", blank) == 0
    trimmed = cv2.imread(str(crop))
    assert 200 <= trimmed.shape[0] < 215
    assert (trimmed[20:-20, 20:-20] == 30).all()


def test_trim_cannot_process_its_own_calibration(tmp_path, monkeypatch):
    import sys

    from descan import autocrop_review
    from descan.imageio import write_png

    blank = tmp_path / "blank.png"
    image = np.full((600, 800, 3), 205, np.uint8)
    image[220:380, 300:500] = 170
    write_png(blank, image, 6)
    alias = tmp_path / "alias.png"
    alias.hardlink_to(blank)
    before = blank.read_bytes()
    monkeypatch.setattr(
        sys, "argv", ["descan-trim", str(tmp_path), "--blank", str(blank)]
    )

    def unexpected_review(*_):
        pytest.fail("the calibration image must never be offered for trim")

    monkeypatch.setattr(autocrop_review, "review", unexpected_review)
    assert autocrop_review.main() == 0
    assert blank.read_bytes() == alias.read_bytes() == before
