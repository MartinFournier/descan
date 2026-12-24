import os
import shutil
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pytest

from descan import timeline_link as L
from descan.imageio import write_png
from descan.orient import rotate_right_angle
from descan.timeline_evidence import assess, load_photos
from descan.timeline_index import open_index
from descan.timeline_review import Review
from descan.timeline_scan import Observation, PhotoFile, store


@pytest.fixture
def setup(tmp_path):
    rng = np.random.default_rng(1)
    scans, photos = tmp_path / "scans", tmp_path / "photos"
    scans.mkdir()
    photos.mkdir()
    pages = []
    for number in range(2):
        page = rng.integers(0, 255, (700, 900, 3), dtype=np.uint8)
        page = cv2.GaussianBlur(page, (0, 0), 2)
        write_png(scans / f"scan_{number}.png", page, 1)
        pages.append(page)
    db = open_index(tmp_path / "index", create=True, shared=True)

    def add(name, image, **details):
        write_png(photos / f"{name}.png", image, 1)
        store(db, PhotoFile(photos / f"{name}.png", "s", name, **details))
        db.commit()

    yield scans, pages, db, add
    db.close()


def test_links_every_rotation_and_rejects_changed_pixels(setup):
    scans, pages, db, add = setup
    for turns in range(4):
        crop = pages[turns % 2][300:500, 40:340]
        add(f"turned{turns}", rotate_right_angle(crop, turns))
    changed = pages[0][100:300, 500:800].copy()
    changed[0, 0] ^= 255
    add("changed", changed)
    add("blank", np.full((200, 300, 3), 243, np.uint8))
    add("whole", pages[0])
    add("camera", pages[0][10:210, 10:310], has_exposure=True)

    counts = L.link(db, scans)
    assert (counts["linked"], counts["missing"]) == (4, 3)
    rows = {row["photo_id"]: row for row in db.execute("SELECT * FROM link")}
    assert set(rows) == {f"turned{turns}" for turns in range(4)}
    for turns in range(4):
        row = rows[f"turned{turns}"]
        assert Path(row["scan"]).name == f"scan_{turns % 2}.png"
        assert (row["x"], row["y"], row["turns"]) == (40, 300, turns)
        assert (row["width"], row["height"]) == (300, 200)
    assert L.link(db, scans)["linked"] == 0


def test_odd_scans_are_left_out_and_moved_scans_found_again(setup, caplog):
    scans, pages, db, add = setup
    add("a", pages[0][300:500, 40:340])
    add("b", pages[1][300:500, 40:340])
    (scans / "empty.png").touch()
    shutil.copy(scans / "scan_0.png", os.fsencode(scans) + b"/\xe9.png")
    counts = L.link(db, scans)
    assert (counts["linked"], counts["scans"]) == (2, 3)
    assert "\ufffd.png: left out" in caplog.text
    assert "empty.png" in caplog.text

    moved = scans.with_name("moved")
    moved.mkdir()
    (scans / "scan_0.png").rename(moved / "scan_0.png")
    (scans / "scan_1.png").rename(scans / "gone.png")
    assert L.link(db, moved)["linked"] == 1
    links = dict(db.execute("SELECT photo_id, scan FROM link"))
    assert links == {
        "a": str(moved / "scan_0.png"),
        "b": str(scans / "scan_1.png"),  # kept until another is found
    }


def test_scan_date_is_flagged_and_scan_filters_review(setup, tmp_path, monkeypatch):
    scans, pages, db, add = setup
    own = Observation("sidecar", "XMP:DateTimeOriginal", "capture", "x", "2009-05-01")
    add("a", pages[0][50:250, 50:350], observations=[own])
    add("b", pages[1][50:250, 50:350])
    monkeypatch.setattr(L, "read_dates", lambda s: dict.fromkeys(s, "2009-05-01"))
    L.link(db, scans)
    photos = {photo.id: photo for photo in load_photos(db)}
    result = assess(photos["a"], date(2026, 1, 1))
    assert result.group == "check"
    assert "scan file" in result.reasons[0]
    review = Review(db, tmp_path / "index", tmp_path / "photos")
    assert review.matching({"scan": str(scans / "scan_1.png")}) == ["b"]
