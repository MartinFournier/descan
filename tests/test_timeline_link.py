import json
import os
import shutil
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pytest

from descan import timeline_link as L
from descan.imageio import write_png
from descan.orient import rotate_right_angle
from descan.timeline_batches import load_batches
from descan.timeline_evidence import assess, load_photos
from descan.timeline_index import INDEX_NAME, UPGRADES, open_index
from descan.timeline_review import Review
from descan.timeline_scan import Observation, PhotoFile, store

TODAY = date(2026, 1, 1)
SCANNED = "2009-05-01"


def adder(db, photos):
    def add(name, image, **details):
        write_png(photos / f"{name}.png", image, 1)
        store(db, PhotoFile(photos / f"{name}.png", "s", name, **details))
        db.commit()

    return add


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
    yield scans, pages, db, adder(db, photos)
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


def second_parent(pages, scans, name):
    """Another scan with the same print in it, at another place."""
    page = pages[1].copy()
    page[400:600, 500:800] = pages[0][50:250, 50:350]
    write_png(scans / name, page, 1)


@pytest.fixture
def scan_dates(monkeypatch):
    """What each scan file says of its own date, by name."""
    dates = {"scan_0.png": SCANNED}
    monkeypatch.setattr(
        L,
        "read_dates",
        lambda paths: {p: dates[p.name] for p in paths if p.name in dates},
    )
    return dates


def crop_with_a_date(setup, day=SCANNED, stamp=None, readings=()):
    scans, pages, db, add = setup
    own = Observation("sidecar", "XMP:DateTimeOriginal", "capture", day, day)
    add("a", pages[0][50:250, 50:350], observations=[own])
    if stamp:
        db.execute(
            "INSERT INTO stamp VALUES ('a', 1, ?, 1, ?)", (stamp, json.dumps(readings))
        )
        db.commit()
    return scans, pages, db


def judged(db):
    (photo,) = load_photos(db)
    return photo, assess(photo, TODAY)


@pytest.mark.parametrize("name", ["another.png", "zz.png"])  # before, after scan_0
@pytest.mark.parametrize("later", [False, True])
def test_several_scans_leave_a_conflict_open(setup, scan_dates, name, later):
    day = "1994-08-28"
    scans, pages, db = crop_with_a_date(setup, stamp="'94 8 28", readings=[day])
    if later:
        L.link(db, scans)
        photo, known = judged(db)
        assert (photo.scan, photo.scan_date) == (scans / "scan_0.png", SCANNED)
        # One scan, whose date the sidecar repeats: the print is right.
        assert (known.group, known.suggested) == ("stamp", day)
    second_parent(pages, scans, name)
    counts = L.link(db, scans)
    assert (counts["unclear"], counts["linked"]) == (1, 0 if later else 1)
    photo, open_ = judged(db)
    assert (photo.scan, photo.scan_date) == (None, None)
    assert photo.maybe_scans == sorted([scans / name, scans / "scan_0.png"])
    assert (open_.group, open_.suggested) == ("check", SCANNED)
    assert open_.options == [day]
    assert "May be a scan date" in " ".join(open_.reasons)


@pytest.mark.parametrize("name", ["another.png", "zz.png"])
def test_several_scans_settle_no_metadata_or_reading(setup, scan_dates, name):
    scans, pages, db = crop_with_a_date(setup)
    second_parent(pages, scans, name)
    L.link(db, scans)
    _, plain = judged(db)
    assert (plain.group, plain.own) == ("check", [])  # not approved in bulk
    readings = ["2009-05-01", "2009-01-05"]
    db.execute(
        "INSERT INTO stamp VALUES ('a', 1, '5 1 09', 1, ?)", [json.dumps(readings)]
    )
    _, read = judged(db)
    assert (read.group, read.options) == ("check", readings)
    # Without a scan from that day, the same date is as good as any other.
    scan_dates.clear()
    (scans / name).touch()
    (scans / "scan_0.png").touch()
    L.link(db, scans)
    assert judged(db)[1].group == "sidecar"


def test_an_extra_scan_can_be_deleted_or_moved(setup, scan_dates):
    scans, pages, db = crop_with_a_date(setup)
    second_parent(pages, scans, "zz.png")
    away = scans.with_name("away")
    away.mkdir()
    shutil.copy(scans / "zz.png", away)
    L.link(db, scans)
    assert L.link(db, scans)["unclear"] == 1

    # A drive that isn't there doesn't settle it, wherever else we look.
    hidden = scans.rename(scans.with_name("hidden"))
    L.link(db, away)
    photo, _ = judged(db)
    assert photo.maybe_scans == [away / "zz.png", scans / "scan_0.png"]
    hidden.rename(scans)
    shutil.rmtree(away)
    assert L.link(db, scans)["unclear"] == 1

    (scans / "zz.png").unlink()
    assert L.link(db, scans)["unclear"] == 0
    assert judged(db)[0].scan == scans / "scan_0.png"
    second_parent(pages, scans, "zz.png")
    assert L.link(db, scans)["unclear"] == 1


def test_only_what_is_new_is_searched(setup, monkeypatch):
    scans, pages, db, add = setup
    read = []
    real = L.read_image
    monkeypatch.setattr(
        L, "read_image", lambda path: read.append(path.name) or real(path)
    )
    add("a", pages[0][50:250, 50:350])
    add("lost", pages[0][50:250, 50:350][::-1])
    L.link(db, scans)
    read.clear()
    assert L.link(db, scans)["missing"] == 1
    assert read == []
    add("b", pages[1][50:250, 50:350])
    assert L.link(db, scans)["linked"] == 1
    assert "a.png" not in read and {"b.png", "scan_0.png", "scan_1.png"} <= set(read)
    # One searched for in only some of the folders is looked for in the rest.
    other = scans.with_name("other")
    other.mkdir()
    second_parent(pages, other, "scan_9.png")
    assert L.link(db, other)["unclear"] == 2
    # A photo that was away has missed what was searched meanwhile.
    db.execute("DELETE FROM file WHERE photo_id = 'b'")
    write_png(scans / "scan_2.png", np.roll(pages[1], 7, axis=1), 1)
    L.link(db, scans)
    add("b", pages[1][50:250, 50:350])
    L.link(db, scans)
    found = {photo.id: photo.maybe_scans for photo in load_photos(db)}
    assert scans / "scan_2.png" in found["b"]


def test_an_unfinished_search_settles_nothing(setup, scan_dates, monkeypatch):
    scans, pages, db = crop_with_a_date(setup)
    second_parent(pages, scans, "zz.png")
    real = L.StripTable.search
    waiting = [KeyboardInterrupt]

    def stop(table, image):
        if np.array_equal(image, pages[0]):
            return real(table, image)
        if waiting and not np.array_equal(image, pages[1]):
            raise waiting.pop()
        return real(table, image)

    monkeypatch.setattr(L.StripTable, "search", stop)
    with pytest.raises(KeyboardInterrupt):
        L.link(db, scans)
    photo, known = judged(db)
    assert (photo.scan, photo.maybe_scans) == (None, [scans / "scan_0.png"])
    assert known.group == "check"
    assert load_batches(db) == []
    assert L.link(db, scans)["unclear"] == 1


def test_links_of_an_older_index_count_once_searched_again(setup, scan_dates, tmp_path):
    scans, pages, db, _ = setup
    old = tmp_path / "old"
    old.mkdir()
    with closing(sqlite3.connect(old / INDEX_NAME)) as before:
        for step in range(11):
            before.executescript(UPGRADES[step])
        before.execute(
            "INSERT INTO link VALUES ('a', ?, ?, 50, 50, 300, 200, 0)",
            (str(scans / "scan_0.png"), SCANNED),
        )
        before.execute("PRAGMA user_version = 11")
        before.commit()
    with closing(open_index(old, shared=True)) as upgraded:
        scans, pages, _ = crop_with_a_date(
            (scans, pages, upgraded, adder(upgraded, tmp_path / "photos"))
        )
        assert judged(upgraded)[0].scan is None
        L.link(upgraded, scans)
        assert judged(upgraded)[0].scan == scans / "scan_0.png"


def test_review_corrupt_replacement_must_not_remain_known(setup, scan_dates):
    scans, pages, db, add = setup
    add("a", pages[0][300:500, 40:340])
    L.link(db, scans)
    (photo,) = load_photos(db)
    assert photo.scan == scans / "scan_0.png"
    (scans / "scan_0.png").write_bytes(b"not an image")
    L.link(db, scans)
    (photo,) = load_photos(db)
    assert photo.scan is None
    assert photo.maybe_scan_dates == []
    assert db.execute(
        "SELECT 1 FROM meta WHERE key = ?", (f"linking {scans}",)
    ).fetchone()
    write_png(scans / "scan_0.png", pages[0], 1)
    L.link(db, scans)
    (photo,) = load_photos(db)
    assert photo.scan == scans / "scan_0.png"
    assert photo.scan_date == SCANNED
