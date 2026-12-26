import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from descan import turn_photos as T
from descan.imageio import Look, read_image, read_look, write_png
from descan.models import ModelMissing, require
from descan.orient import rotate_right_angle
from descan.timeline_index import default_index_directory, open_index
from descan.timeline_plan import Decision, save_decisions
from descan.timeline_scan import PhotoFile, store


@pytest.fixture
def turn(monkeypatch, tmp_path):
    """Run the command, pressing these keys."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    def run(keys, *args):
        pressed = iter(keys)
        monkeypatch.setattr(cv2, "waitKey", lambda ms: -1 if ms else ord(next(pressed)))
        for name in ("namedWindow", "imshow", "destroyAllWindows"):
            monkeypatch.setattr(cv2, name, lambda *_: None)
        monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)
        monkeypatch.setattr(sys, "argv", ["descan-turn", *map(str, args)])
        return T.main()

    return run


def crops(folder, count):
    folder.mkdir()
    for number in range(count):
        noise = np.random.default_rng(number).integers(0, 255, (30, 40, 3), np.uint8)
        write_png(folder / f"p{number:02}.png", noise, 6, Look(None, 300))
    return {path.name: read_image(path) for path in sorted(folder.iterdir())}


def turns(folder, before):
    """How far each file was turned, if its pixels are otherwise the same."""
    return {
        name: next(
            n
            for n in range(4)
            if np.array_equal(read_image(folder / name), rotate_right_angle(image, n))
        )
        for name, image in before.items()
    }


def test_only_the_pages_left_with_enter_are_saved(tmp_path, turn, caplog):
    caplog.set_level("INFO")
    folder = tmp_path / "crops"
    before = crops(folder, 12)
    look = read_look(folder / "p00.png")
    files = {path.name: path.read_bytes() for path in folder.iterdir()}
    # Photo 1 twice and photo 2 four times, then photo 3 of the next page.
    assert turn("112222\r3q", folder) == 0
    changed = {n for n, data in files.items() if (folder / n).read_bytes() != data}
    assert changed == {"p00.png"}
    assert turns(folder, before)["p00.png"] == 2
    assert read_look(folder / "p00.png") == look
    assert "Turned 1 photo(s)" in caplog.text
    assert "--start 'p09.png'" in caplog.text

    assert turn("3\r", folder, "--start", "p09.png") == 0
    assert turns(folder, before)["p11.png"] == 1
    assert turn("", folder, "--start", "p99.png") == 2


def test_suggested_turns_are_saved_unless_undone(tmp_path, turn, monkeypatch):
    folder = tmp_path / "crops"
    before = crops(folder, 2)
    monkeypatch.setattr(T, "suggest", lambda *_: (3, "date"))
    # The second is right as it is. Going back doesn't suggest anything again.
    monkeypatch.setattr(T, "PAGE", 1)
    monkeypatch.setattr(T, "COLUMNS", 1)
    assert turn("\r1b\r1\r", folder) == 0
    assert turns(folder, before) == {"p00.png": 3, "p01.png": 0}
    assert turn("\r\r", folder, "--no-suggest") == 0
    assert turns(folder, before) == {"p00.png": 3, "p01.png": 0}


def test_dated_and_edited_photos_are_left_out(tmp_path, turn, caplog):
    folder = tmp_path / "crops"
    before = crops(folder, 3)
    (folder / "p01.png.xmp").write_text("edits")
    db = open_index(default_index_directory(folder), create=True)
    for name in before:
        store(db, PhotoFile(folder / name, "s", name))
    save_decisions(db, {"p00.png": Decision("dated", "1994-XX-XX")})
    db.commit()
    db.close()
    (tmp_path / "data/descan/other").mkdir()
    (tmp_path / "data/descan/other/index.sqlite").write_text("damaged")
    assert turn("1\r", folder) == 0
    assert turns(folder, before) == {"p00.png": 0, "p01.png": 0, "p02.png": 1}
    assert "2 photo(s) with a timeline decision or a sidecar" in caplog.text


def test_a_photo_that_cannot_be_saved_or_read_stays(tmp_path, turn, monkeypatch):
    folder = tmp_path / "crops"
    before = crops(folder, 2)
    (folder / "broken.png").write_bytes(b"no picture")

    def full(*_):
        raise OSError("No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(T, "write_png", full)
        assert turn("1\r", folder) == 1
    assert turns(folder, before) == {"p00.png": 0, "p01.png": 0}
    assert (folder / "broken.png").read_bytes() == b"no picture"


def test_the_window_fits_every_shape():
    for shape in ((300, 7, 3), (7, 300, 3), (300, 300, 3)):
        tile = T.Tile(Path("é" * 80), np.zeros(shape, np.uint8), "date", 1)
        T.draw([tile] * T.PAGE, 300, "title")


def test_a_printed_date_says_which_way_is_up():
    try:
        require("stamps")
    except ModelMissing as error:
        pytest.skip(str(error))
    photo = np.full((800, 1200, 3), (90, 110, 70), np.uint8)
    cv2.putText(
        photo, "94 8 28", (900, 760), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (40, 120, 250), 4
    )
    for sideways in range(4):
        found, why = T.suggest(rotate_right_angle(photo, sideways), True)
        assert (found + sideways) % 4 == 0
        assert why == ("date" if sideways else "")


def test_turn_protects_custom_index_and_every_sidecar(tmp_path, turn):
    folder = tmp_path / "crops"
    before = crops(folder, 4)
    (folder / "p00_01.png.xmp").write_text("Darktable duplicate")
    (folder / "p01.jpg").write_bytes(b"other owner")
    (folder / "p01.xmp").write_text("shared sidecar")
    custom = tmp_path / "custom"
    db = open_index(custom, create=True)
    store(db, PhotoFile(folder / "p02.png", "s", "p02.png"))
    save_decisions(db, {"p02.png": Decision("dated", "2004-XX-XX")})
    db.commit()
    db.close()
    assert turn("1\r", folder, "--index", custom, "--no-suggest") == 0
    assert turns(folder, before) == {
        "p00.png": 0,
        "p01.png": 0,
        "p02.png": 0,
        "p03.png": 1,
    }
    assert turn("", folder, "--index", tmp_path / "missing", "--no-suggest") == 2


def test_turn_rechecks_sidecars_at_save(tmp_path, turn):
    folder = tmp_path / "crops"
    before = crops(folder, 1)
    path = folder / "p00.png"
    tile = T.prepare(path, 100, False, False)
    tile.turns = 1
    (folder / "p00_01.png.xmp").write_text("appeared since review")
    assert T.save([tile], 6) == (0, 1)
    assert turns(folder, before)["p00.png"] == 0
