import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from descan import exiftool as X
from descan import timeline
from descan import timeline_scan as T
from descan.timeline_index import (
    INDEX_NAME,
    default_index_directory,
    open_index,
    orphaned_indexes,
    thumbnail_path,
)

needs_exiftool = pytest.mark.skipif(
    shutil.which("exiftool") is None, reason="needs exiftool"
)


def make_photo(path, shade, *tags):
    image = np.full((60, 90, 3), shade, np.uint8)
    path.write_bytes(cv2.imencode(path.suffix, image)[1].tobytes())
    tag(path, *tags)
    return path


def tag(path, *tags):
    if tags:
        subprocess.run(
            ["exiftool", "-q", "-overwrite_original", *tags, str(path)], check=True
        )


@pytest.fixture
def index(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    directory = tmp_path / "index"
    db = open_index(directory, create=True)
    yield photos, directory, db
    db.close()


def test_filename_dates_written_by_descan_are_not_evidence():
    own = T.filename_observation(Path("1994-XX-XX__Person_seq001__beach.png"))
    assert (own.kind, own.date) == ("derived", "1994-XX-XX")
    phone = T.filename_observation(Path("IMG_20190704_101500.jpg"))
    assert (phone.kind, phone.date) == ("filename", "2019-07-04")
    assert T.filename_observation(Path("scan_19941399.png")) is None
    assert T.filename_observation(Path("beach_2001_p04.png")) is None


@needs_exiftool
def test_scan_keeps_conflicting_sources_apart(index):
    photos, directory, db = index
    image = make_photo(photos / "a.jpg", 90, "-EXIF:DateTimeOriginal=2009:05:01 10:00")
    tag(image, "-XMP-photoshop:DateCreated=1994")
    subprocess.run(
        ["exiftool", "-q", "-XMP-exif:DateTimeOriginal=1994:08:28", f"{image}.xmp"],
        check=True,
    )
    T.scan(db, photos, directory)
    found = {
        (row["source"], row["tag"]): (row["raw"], row["date"])
        for row in db.execute("SELECT * FROM observation WHERE kind = 'capture'")
    }
    assert found == {
        ("image", "ExifIFD:DateTimeOriginal"): ("2009:05:01 10:00:00", "2009-05-01"),
        ("image", "XMP-photoshop:DateCreated"): ("1994", "1994-XX-XX"),
        ("sidecar", "XMP-exif:DateTimeOriginal"): ("1994:08:28", "1994-08-28"),
    }


@needs_exiftool
def test_scan_is_incremental_and_never_touches_photos(index):
    photos, directory, db = index
    first = make_photo(photos / "a.jpg", 90)
    make_photo(photos / "b.png", 160)

    def snapshot():
        return {
            p.name: (hashlib.sha256(p.read_bytes()).digest(), p.stat().st_mtime_ns)
            for p in photos.iterdir()
        }

    before = snapshot()
    assert T.scan(db, photos, directory)["read"] == 2
    assert T.scan(db, photos, directory)["read"] == 0
    assert snapshot() == before

    photo_id = db.execute(
        "SELECT photo_id FROM file WHERE path = ?", (str(first),)
    ).fetchone()[0]
    assert thumbnail_path(directory, photo_id).exists()

    # Renaming and editing metadata keep the identity; only that file is re-read.
    renamed = first.rename(photos / "c.jpg")
    tag(renamed, "-DateTimeOriginal=1994:08:28 10:00:00")
    counts = T.scan(db, photos, directory)
    assert (counts["read"], counts["removed"]) == (1, 1)
    row = db.execute("SELECT photo_id FROM file WHERE path = ?", (str(renamed),))
    assert row.fetchone()[0] == photo_id


@needs_exiftool
def test_scan_links_copies_and_survives_bad_files(index):
    photos, directory, db = index
    original = make_photo(photos / "a.jpg", 90)
    shutil.copy(original, photos / "copy.jpg")
    (photos / "broken.jpg").write_bytes(b"not an image")
    counts = T.scan(db, photos, directory)
    assert (counts["files"], counts["photos"], counts["unreadable"]) == (3, 2, 1)


@needs_exiftool
def test_scan_reads_heic(index):
    pillow_heif = pytest.importorskip("pillow_heif")
    photos, directory, db = index
    path = photos / "IMG_1.HEIC"
    pillow_heif.from_bytes("RGB", (64, 48), bytes(64 * 48 * 3)).save(path)
    tag(path, "-DateTimeOriginal=2019:07:04 10:00:00")
    assert T.scan(db, photos, directory)["unreadable"] == 0
    dates = db.execute("SELECT date FROM observation WHERE kind = 'capture'").fetchall()
    assert [row[0] for row in dates] == ["2019-07-04"]


@needs_exiftool
@needs_exiftool
def test_scan_reads_signed_gps_positions(index):
    photos, directory, db = index
    west = ("-GPSLatitude=45.5", "-GPSLatitudeRef=N")
    west += ("-GPSLongitude=73.25", "-GPSLongitudeRef=W")
    make_photo(photos / "a.jpg", 10, *west)
    make_photo(photos / "b.jpg", 20, *west)
    sidecar = photos / "b.jpg.xmp"
    tag(sidecar, "-XMP-exif:GPSLatitude=-33.5", "-XMP-exif:GPSLongitude=-70.5")
    make_photo(photos / "c.jpg", 30, *(t.partition("=")[0] + "=0" for t in west[::2]))
    T.scan(db, photos, directory)
    rows = db.execute("SELECT path, source, raw FROM observation WHERE kind = 'gps'")
    assert sorted((Path(path).name, source, raw) for path, source, raw in rows) == [
        ("a.jpg", "image", "45.500000, -73.250000"),
        ("b.jpg", "image", "45.500000, -73.250000"),
        ("b.jpg", "sidecar", "-33.500000, -70.500000"),
    ]


def test_full_disk_stops_the_scan_and_can_be_resumed(index, monkeypatch):
    photos, directory, db = index
    make_photo(photos / "a.jpg", 90)

    def disk_full(target, data):
        raise OSError("No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(T, "write_thumbnail", disk_full)
        with pytest.raises(OSError, match="No space"):
            T.scan(db, photos, directory)
    assert T.scan(db, photos, directory) == {
        "files": 1,
        "read": 1,
        "removed": 0,
        "photos": 1,
        "unreadable": 0,
        "skipped": 0,
    }


@needs_exiftool
def test_one_bad_file_does_not_stop_the_scan(index, caplog):
    photos, directory, db = index
    good = make_photo(photos / "ok.jpg", 90)
    locked = make_photo(photos / "locked.jpg", 120)
    locked.chmod(0)
    shutil.copy(good, os.fsencode(photos) + b"/ann\xe9e.jpg")
    shutil.copy(good, photos / "x\n-all=\n-overwrite_original\ny.jpg")
    before = good.read_bytes()
    counts = T.scan(db, photos, directory)
    if os.access(locked, os.R_OK):
        pytest.skip("running as root")
    assert (counts["files"], counts["skipped"]) == (3, 2)
    assert "ann\ufffde.jpg: left out" in caplog.text
    assert "locked.jpg: left out (Permission denied)" in caplog.text
    assert db.execute("SELECT COUNT(*) FROM file").fetchone()[0] == 2
    assert good.read_bytes() == before

    locked.chmod(0o600)
    assert T.scan(db, photos, directory)["read"] == 1


@needs_exiftool
def test_folders_that_cannot_be_opened_keep_their_photos(index, caplog):
    photos, directory, db = index
    album = photos / "album"
    album.mkdir()
    make_photo(album / "a.jpg", 90)
    make_photo(photos / "b.jpg", 120)
    T.scan(db, photos, directory)
    album.chmod(0)
    try:
        if os.access(album, os.R_OK):
            pytest.skip("running as root")
        counts = T.scan(db, photos, directory)
    finally:
        album.chmod(0o700)
    assert (counts["removed"], counts["skipped"]) == (0, 1)
    assert "album: left out" in caplog.text
    shutil.rmtree(album)
    assert T.scan(db, photos, directory)["removed"] == 1


@needs_exiftool
def test_only_the_photos_own_readable_sidecar_counts(index, caplog):
    photos, directory, db = index
    image = make_photo(photos / "a.jpg", 90)
    date = "-XMP-exif:DateTimeOriginal=1994:08:28"
    copy = photos / "a_01.jpg.xmp"  # a darktable duplicate's
    subprocess.run(["exiftool", "-q", date, str(copy)], check=True)
    T.scan(db, photos, directory)
    dates = "SELECT date FROM observation WHERE source = 'sidecar'"
    assert db.execute(dates).fetchall() == []

    own = copy.rename(f"{image}.xmp")
    own.chmod(0)
    if os.access(own, os.R_OK):
        pytest.skip("running as root")
    assert T.scan(db, photos, directory)["skipped"] == 1
    assert "a.jpg: left out (can't read a.jpg.xmp)" in caplog.text
    own.chmod(0o600)
    assert T.scan(db, photos, directory)["read"] == 1
    assert [row[0] for row in db.execute(dates)] == ["1994-08-28"]


@needs_exiftool
def test_an_edit_that_keeps_size_and_time_is_noticed(index):
    photos, directory, db = index
    image = make_photo(photos / "a.jpg", 90, "-DateTimeOriginal=1994:08:28 10:00:00")
    T.scan(db, photos, directory)
    before = image.stat()
    data = image.read_bytes().replace(b"1994:08:28", b"1995:08:28")
    image.write_bytes(data)
    os.utime(image, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert T.scan(db, photos, directory)["read"] == 1


def test_damaged_indexes_are_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    for name in ("a", "b"):
        (tmp_path / "descan" / name).mkdir(parents=True)
    (tmp_path / "descan" / "a" / INDEX_NAME).write_bytes(b"not a database" * 99)
    (tmp_path / "descan" / "b" / INDEX_NAME).mkdir()
    assert orphaned_indexes() == []


@needs_exiftool
def test_old_exiftool_is_refused(index, monkeypatch):
    photos, directory, db = index
    make_photo(photos / "a.jpg", 90)
    monkeypatch.setattr(X, "read_metadata", lambda paths, *_: {p: {} for p in paths})
    with pytest.raises(X.ExiftoolError, match="ImageDataHash"):
        T.scan(db, photos, directory)
    assert db.execute("SELECT COUNT(*) FROM file").fetchone()[0] == 0


@needs_exiftool
def test_moved_folder_keeps_its_index(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    make_photo(old / "a.jpg", 90)

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["descan-timeline", "scan", *map(str, args)])
        return timeline.main()

    assert run(old) == 0
    assert run(old, "--moved-from", old) == 2
    first = default_index_directory(old)
    (first / "kept").touch()
    old.rename(new)
    assert run(new, "--moved-from", old) == 0
    assert (default_index_directory(new) / "kept").exists()
    assert not first.exists()

    other = tmp_path / "other"
    new.rename(other)
    assert run(other) == 0
    assert f"scan {other} --moved-from {new}" in caplog.text
    # The advice works although this scan already made an index.
    assert run(other, "--moved-from", new) == 0
    assert (default_index_directory(other) / "kept").exists()
    assert run(other, "--moved-from", new) == 2  # no index there any more
    assert (default_index_directory(other) / "kept").exists()
    assert run(other, "--index", other / "index") == 2  # inside the photos
