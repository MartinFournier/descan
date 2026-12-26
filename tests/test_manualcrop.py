import sys

import cv2
import numpy as np
import pytest

from descan import manualcrop
from descan.imageio import Look, read_look, write_png


@pytest.fixture
def crop(monkeypatch):
    """Run the command as if two boxes were drawn on every image."""
    halves = [(0, 0, 20, 30), (20, 0, 40, 30)]
    monkeypatch.setattr(manualcrop, "select_boxes", lambda *_: halves)
    for name in ("destroyAllWindows", "waitKey"):
        monkeypatch.setattr(cv2, name, lambda *_: 0)

    def run(*args):
        command = ["descan-crop", *args, "--no-auto-orient"]
        monkeypatch.setattr(sys, "argv", list(map(str, command)))
        return manualcrop.main()

    return run


def fill(folder, *names):
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        cv2.imwrite(str(folder / name), np.zeros((30, 40, 3), np.uint8))


def names(folder):
    return {path.relative_to(folder).as_posix() for path in folder.rglob("*.png")}


def test_replace_only_deletes_the_file_itself(tmp_path, crop):
    others = {"beach_party_p20.png", "beach_p01_p30.png", "beach_p07.png"}
    fill(tmp_path, "beach.png", *others)
    assert crop(tmp_path / "beach.png", tmp_path, "--replace") == 0
    assert names(tmp_path) == {"beach_p08.png", "beach_p09.png", *others}


def test_replace_keeps_the_pieces_of_another_file_of_that_name(tmp_path, crop):
    flagged, out = tmp_path / "to-split", tmp_path / "out"
    for _ in range(2):
        fill(flagged, "x_p01.png")
        assert crop(flagged, out, "--replace") == 0
    assert names(flagged) == set()
    assert names(out) == {f"x_p01_p0{number}.png" for number in range(1, 5)}


def test_replace_keeps_the_original_if_a_piece_was_not_written(
    tmp_path, crop, monkeypatch
):
    fill(tmp_path, "x.png", "x_p02.png")
    monkeypatch.setattr(manualcrop, "next_start_index", lambda *_: 1)
    assert crop(tmp_path / "x.png", tmp_path, "--replace") == 0
    assert "x.png" in names(tmp_path)


def test_crops_are_numbered_after_existing_ones(tmp_path, crop):
    scans, out = tmp_path / "scans", tmp_path / "out"
    fill(scans, "a[1].png")
    fill(out, "a[1]_p09.png", "a[1]_party_p50.png")
    assert crop(scans, out) == 0
    assert {"a[1]_p10.png", "a[1]_p11.png"} <= names(out)


def test_overwrite_refuses_files_of_one_name(tmp_path, crop):
    scans, out = tmp_path / "scans", tmp_path / "out"
    fill(scans / "box1", "x.png")
    fill(scans / "box2", "x.png")
    assert crop(scans, out, "--recursive", "--overwrite") == 2
    assert names(scans) == {"box1/x.png", "box2/x.png"}
    assert not out.exists()
    assert crop(scans, out, "--recursive", "--replace") == 0
    assert len(names(out)) == 4


def test_crops_keep_the_colour_profile_and_resolution(tmp_path, crop):
    profile = b"\0" * 16 + b"RGB " + b"profile"
    write_png(
        tmp_path / "x.png", np.zeros((30, 40, 3), np.uint8), 6, Look(profile, 300)
    )
    assert crop(tmp_path / "x.png", tmp_path) == 0
    assert read_look(tmp_path / "x_p01.png") == read_look(tmp_path / "x.png")
    assert read_look(tmp_path / "x_p01.png").profile == profile


@pytest.mark.parametrize("kind", ["same-directory", "hardlink", "symlink", "case"])
def test_overwrite_cannot_replace_queued_input(tmp_path, crop, monkeypatch, kind):
    scans, out = tmp_path / "scans", tmp_path / "out"
    fill(scans, "x.png")
    fill(scans, "X_P01.PNG" if kind == "case" else "x_p01.png")
    source = next(p for p in scans.iterdir() if p.name != "x.png")
    keep = source.read_bytes()
    if kind in {"hardlink", "symlink"}:
        out.mkdir()
        if kind == "hardlink":
            (out / "x_p01.png").hardlink_to(source)
        else:
            (out / "x_p01.png").symlink_to(source)
    else:
        out = scans
    boxes = iter([[(0, 0, 6, 6)], []])
    monkeypatch.setattr(manualcrop, "select_boxes", lambda *_: next(boxes))
    assert crop(scans, out, "--overwrite") == 1
    assert source.read_bytes() == keep
    assert (scans / "x.png").is_file()


@pytest.mark.parametrize("sidecar", ["x_p01.png.xmp", "X_P01.XMP", "x_p01_01.png.xmp"])
def test_cannot_attach_orphan_sidecar_to_new_crop(tmp_path, crop, sidecar):
    fill(tmp_path, "x.png")
    (tmp_path / sidecar).write_text("unrelated edits")
    assert crop(tmp_path / "x.png", tmp_path, "--replace") == 1
    assert names(tmp_path) == {"x.png"}
    assert (tmp_path / sidecar).read_text() == "unrelated edits"


def test_replace_cannot_also_overwrite_other_crops(tmp_path, crop, monkeypatch):
    scans, out = tmp_path / "scans", tmp_path / "out"
    fill(scans, "x.png")
    out.mkdir()
    source, destination = scans / "x.png", out / "x_p01.png"
    assert cv2.imwrite(str(destination), np.full((40, 65, 3), 120, np.uint8))
    before = source.read_bytes(), destination.read_bytes()
    monkeypatch.setattr(
        manualcrop, "select_boxes", lambda *_: pytest.fail("must refuse before review")
    )
    with pytest.raises(SystemExit) as error:
        crop(source, out, "--replace", "--overwrite")
    assert error.value.code == 2
    assert (source.read_bytes(), destination.read_bytes()) == before
