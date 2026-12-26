import json
import os
import shutil
import subprocess
import sys
import zlib

import cv2
import numpy as np
import pytest

from descan import rename_photos, timeline
from descan import timeline_write as W
from descan.exiftool import ExiftoolError, edit_sidecars
from descan.timeline_evidence import assess, load_photos
from descan.timeline_index import open_index, review_session
from descan.timeline_life import Life, save_lives
from descan.timeline_plan import Decision, save_decisions

pytestmark = pytest.mark.skipif(
    shutil.which("exiftool") is None, reason="needs exiftool"
)
EDITED = b"""<?xml version="1.0" encoding="UTF-8"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="XMP Core 4.4.0-Exiv2">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:exif="http://ns.adobe.com/exif/1.0/"
    xmlns:darktable="http://darktable.sf.net/"
   exif:DateTimeOriginal="2019:07:04 10:11:12"
   darktable:history_end="1">
   <darktable:history><rdf:Seq>
     <rdf:li darktable:num="0" darktable:operation="exposure"
      darktable:params="0000803f"/>
   </rdf:Seq></darktable:history>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""


def tags(path):
    command = ["exiftool", "-json", "-G1", "-n", "-XMP:all", str(path)]
    return json.loads(subprocess.run(command, capture_output=True).stdout)[0]


class Collection:
    def __init__(self, folder, monkeypatch):
        self.photos, self.index = folder / "photos", folder / "index"
        self.photos.mkdir()
        self.monkeypatch = monkeypatch

    def add(self, name, *options):
        path = self.photos / name
        seed = zlib.crc32(name.encode())
        image = np.random.default_rng(seed).integers(0, 255, (40, 60, 3), np.uint8)
        cv2.imwrite(str(path), image)
        if options:
            command = ["exiftool", "-q", "-overwrite_original", *options, str(path)]
            subprocess.run(command, check=True)
        return path

    def run(self, command, *options):
        argv = ["descan-timeline", command, self.photos, "--index", self.index]
        self.monkeypatch.setattr(sys, "argv", list(map(str, [*argv, *options])))
        return timeline.main()

    def decide(self, **decisions):
        db = open_index(self.index)
        rows = db.execute("SELECT path, photo_id FROM file").fetchall()
        ids = {row["path"].rpartition("/")[2][:-4]: row["photo_id"] for row in rows}
        save_decisions(db, {ids[name]: value for name, value in decisions.items()})
        db.close()

    def files(self):
        return {p.name: p.read_bytes() for p in sorted(self.photos.iterdir())}


@pytest.fixture
def collection(tmp_path, monkeypatch, caplog):
    caplog.set_level("INFO")
    return Collection(tmp_path, monkeypatch)


def dated(day, **details):
    return Decision("dated", day, **details)


def test_dates_are_written_kept_apart_and_undone(collection, caplog):
    for name in ("new", "edited", "decade", "span", "open"):
        collection.add(f"{name}.jpg")
    (collection.photos / "edited.jpg.xmp").write_bytes(EDITED)
    assert collection.run("scan") == 0
    collection.decide(
        new=dated("1994-XX-XX"),
        edited=dated("1994-08-XX"),
        decade=dated("199X-XX-XX"),
        span=dated("1993/1996"),
        open=Decision("unknown"),
    )
    before = collection.files()
    assert collection.run("write") == 0
    assert "2 sidecar(s) to write" in caplog.text and "Add --apply" in caplog.text
    assert "XMP can't hold (2)" in caplog.text
    assert collection.files() == before

    assert collection.run("write", "--apply") == 0
    after = collection.files()
    assert after.keys() - before.keys() == {"new.jpg.xmp"}
    changed = {name for name in before if before[name] != after[name]}
    assert changed == {"edited.jpg.xmp"}
    new = tags(collection.photos / "new.jpg.xmp")
    assert (new["XMP-exif:DateTimeOriginal"], new["XMP-photoshop:DateCreated"]) == (
        1994,
        1994,
    )
    edited = tags(collection.photos / "edited.jpg.xmp")
    assert edited["XMP-exif:DateTimeOriginal"] == "1994:08"
    assert edited["XMP-darktable:HistoryParams"] == "0000803f"

    caplog.clear()
    assert collection.run("write", "--apply") == 0
    assert "0 sidecar(s) written" in caplog.text
    assert "files that already say so (2)" in caplog.text
    assert collection.files() == after

    assert collection.run("write", "--undo") == 0
    assert collection.files() == after
    assert collection.run("write", "--undo", "--apply") == 0
    assert collection.files() == before


def test_written_dates_never_become_evidence(collection):
    collection.add("a.jpg")
    collection.run("scan")
    collection.decide(a=dated("1994-XX-XX"))
    collection.run("write", "--apply")
    sidecar = collection.photos / "a.jpg.xmp"

    def group():
        collection.run("scan")
        db = open_index(collection.index)
        (photo,) = load_photos(db)
        db.close()
        assert any(e.source == "sidecar" for e in photo.evidence)
        return assess(photo, W.parse_date("2024").latest).group

    assert group() == "undated"
    # darktable saves the year as its first day.
    options = ["-XMP-exif:DateTimeOriginal=1994:01:01 00:00:00"]
    options += ["-XMP-photoshop:DateCreated="]
    command = ["exiftool", "-q", "-overwrite_original", *options, str(sidecar)]
    subprocess.run(command, check=True)
    assert group() == "undated"


def test_undo_leaves_later_edits_and_follows_renames(collection, caplog):
    for name in ("kept", "moved"):
        collection.add(f"{name}.jpg")
    collection.run("scan")
    collection.decide(kept=dated("1994-XX-XX"), moved=dated("1995-XX-XX"))
    collection.run("write", "--apply")
    later = collection.photos / "kept.jpg.xmp"
    later.write_bytes(later.read_bytes() + b"\n")
    for end in ("jpg", "jpg.xmp"):
        (collection.photos / f"moved.{end}").rename(collection.photos / f"x.{end}")
    collection.run("scan")
    assert collection.run("write", "--undo", "--apply") == 1
    assert "kept.jpg.xmp: not undone (edited" in caplog.text
    assert set(collection.files()) == {"kept.jpg", "kept.jpg.xmp", "x.jpg"}


def test_a_second_write_still_undoes_to_the_start(collection):
    collection.add("a.jpg")
    (collection.photos / "a.jpg.xmp").write_bytes(EDITED)
    collection.run("scan")
    before = collection.files()
    for day in ("1994-XX-XX", "1995-08-28"):
        collection.decide(a=dated(day))
        assert collection.run("write", "--apply") == 0
    written = tags(collection.photos / "a.jpg.xmp")
    assert written["XMP-exif:DateTimeOriginal"] == "1995:08:28"
    collection.run("write", "--undo", "--apply")
    assert collection.files() == before


def test_a_corrected_day_keeps_the_camera_time(collection):
    camera = ["-DateTimeOriginal=2019:07:04 10:11:12", "-ExposureTime=1/60"]
    collection.add("late.jpg", *camera)
    collection.add("right.jpg", *camera)
    collection.run("scan")
    collection.decide(late=dated("2018-07-04"), right=dated("2019-07-04"))
    collection.run("write", "--apply")
    assert not (collection.photos / "right.jpg.xmp").exists()
    written = tags(collection.photos / "late.jpg.xmp")
    assert written["XMP-exif:DateTimeOriginal"] == "2018:07:04 10:11:12"


def test_places_are_written_only_when_asked_and_missing(collection):
    collection.add("here.jpg")
    collection.add("own.jpg", "-GPSPosition=1 N, 2 E")
    collection.add("two.jpg")
    collection.run("scan")
    db = open_index(collection.index)
    house = Life("h", "House", "event", None, 45.5, -73.5)
    save_lives(db, {"h": house, "t": Life("t", "Trip", "event", None, 10.0, 10.0)})
    db.close()
    collection.decide(
        here=Decision(life=("h",)),
        own=Decision(life=("h",)),
        two=Decision(life=("h", "t")),
    )
    collection.run("write", "--apply")
    assert not list(collection.photos.glob("*.xmp"))
    collection.run("write", "--apply", "--places")
    assert [p.name for p in collection.photos.glob("*.xmp")] == ["here.jpg.xmp"]
    found = tags(collection.photos / "here.jpg.xmp")
    assert found["XMP-exif:GPSLatitude"] == 45.5
    assert found["XMP-exif:GPSLongitude"] == -73.5
    collection.run("scan")
    db = open_index(collection.index)
    assert all(W.location(photo) != (45.5, -73.5) for photo in load_photos(db))
    db.close()


def test_doubtful_files_are_left_alone(collection, caplog):
    collection.add("both.jpg")
    collection.add("both.png")
    (collection.photos / "both.xmp").write_bytes(EDITED)
    collection.add("broken.jpg")
    (collection.photos / "broken.jpg.xmp").write_bytes(b"<x:xmpmeta")
    changed = collection.add("changed.jpg")
    collection.run("scan")
    collection.decide(**dict.fromkeys(("both", "broken", "changed"), dated("1994")))
    changed.write_bytes(changed.read_bytes() + b"more")
    before = collection.files()
    assert collection.run("write", "--apply") == 1
    assert collection.files() == before
    assert "may be another file's" in caplog.text
    assert "changed since the last scan" in caplog.text
    assert "broken.jpg.xmp: left alone" in caplog.text


def test_a_sidecar_that_changes_meanwhile_is_not_replaced(collection, monkeypatch):
    collection.add("a.jpg")
    collection.add("b.jpg")
    first = collection.photos / "a.jpg.xmp"
    first.write_bytes(EDITED)
    collection.run("scan")
    collection.decide(a=dated("1994-XX-XX"), b=dated("1994-XX-XX"))
    real = W.edit_sidecars

    def slow(items):
        first.write_bytes(b"edited")
        (collection.photos / "b.jpg.xmp").write_bytes(b"made")
        return real(items)

    monkeypatch.setattr(W, "edit_sidecars", slow)
    assert collection.run("write", "--apply") == 1
    assert first.read_bytes() == b"edited"
    assert (collection.photos / "b.jpg.xmp").read_bytes() == b"made"
    assert not list(collection.photos.glob(".descan*"))
    db = open_index(collection.index)
    assert db.execute("SELECT COUNT(*) FROM sidecar").fetchone()[0] == 0
    db.close()


def test_an_open_review_stops_it(collection, caplog):
    collection.add("a.jpg")
    collection.run("scan")
    with review_session(collection.index):
        assert collection.run("write", "--apply") == 2
    assert "already open" in caplog.text


def xmp(name, day=None):
    """A sidecar with an edit of its own, as darktable saves it."""
    text = EDITED.replace(b"exposure", name.encode())
    own = f'exif:DateTimeOriginal="{day}"'.encode() if day else b""
    return text.replace(b'exif:DateTimeOriginal="2019:07:04 10:11:12"', own)


def test_undo_gives_back_an_edit_made_between_two_writes(collection, caplog):
    collection.add("a.jpg")
    sidecar = collection.photos / "a.jpg.xmp"
    sidecar.write_bytes(xmp("exposure"))
    collection.run("scan")
    collection.decide(a=dated("1994-XX-XX"))
    collection.run("write", "--apply")
    later = xmp("crop", "1994:01:01 00:00:00")
    sidecar.write_bytes(later)
    collection.decide(a=dated("1995-XX-XX"))
    collection.run("write", "--apply")
    assert collection.run("write", "--undo", "--apply") == 1
    assert sidecar.read_bytes() == later
    assert "--originals has what it held" in caplog.text
    saved = collection.photos.parent / "saved"
    assert collection.run("write", "--originals", saved) == 0
    assert {p.read_bytes() for p in saved.iterdir()} == {xmp("exposure"), later}
    assert collection.run("write", "--originals", saved) == 2  # not empty
    assert collection.run("write", "--originals", collection.photos / "x") == 2
    assert not (collection.photos / "x").exists()


def shift(collection, *names):
    """Rename photos and sidecars, each to the next name, as renumbering does."""
    for name, new in reversed(list(zip(names, names[1:], strict=False))):
        for end in ("jpg", "jpg.xmp"):
            (collection.photos / f"{name}.{end}").rename(
                collection.photos / f"{new}.{end}"
            )


@pytest.mark.parametrize("again", [False, True])
def test_undo_never_mixes_up_photos_that_swapped_names(collection, again):
    for number in range(1, 4):
        collection.add(f"p{number}.jpg")
        sidecar = collection.photos / f"p{number}.jpg.xmp"
        sidecar.write_bytes(xmp("same", f"200{number}:05:05 00:00:00"))
    before = collection.files()
    collection.run("scan")
    collection.decide(**{f"p{n}": dated("1994-XX-XX") for n in range(1, 4)})
    collection.run("write", "--apply")
    shift(collection, "p1", "p2", "p3", "p4")
    collection.run("scan")
    if again:
        collection.decide(**{f"p{n}": dated("1995-XX-XX") for n in range(2, 5)})
        collection.run("write", "--apply")
    assert collection.run("write", "--undo", "--apply") == 0
    after = collection.files()
    for number in range(1, 4):
        for end in ("jpg", "jpg.xmp"):
            assert after[f"p{number + 1}.{end}"] == before[f"p{number}.{end}"]


def test_undo_says_so_when_a_photo_has_moved(collection, caplog):
    collection.add("a.jpg")
    collection.run("scan")
    collection.decide(a=dated("1994-XX-XX"))
    collection.run("write", "--apply")
    (collection.photos / "trip").mkdir()
    for end in ("jpg", "jpg.xmp"):
        path = collection.photos / f"a.{end}"
        path.rename(collection.photos / "trip" / path.name)
    caplog.clear()
    for _ in range(2):
        assert collection.run("write", "--undo", "--apply") == 1
    assert "run scan, then try again" in caplog.text
    assert "0 sidecar(s) put back" in caplog.text
    collection.run("scan")
    assert collection.run("write", "--undo", "--apply") == 0
    assert not list(collection.photos.rglob("*.xmp"))


def test_undo_goes_back_through_repeated_writes_and_undos(collection):
    collection.add("a.jpg")
    collection.run("scan")
    before = collection.files()
    for days in (("1994", "1995", "1994"), ("1994",)):
        for day in days:
            collection.decide(a=dated(f"{day}-XX-XX"))
            assert collection.run("write", "--apply") == 0
        assert collection.run("write", "--undo", "--apply") == 0
        assert collection.files() == before
        assert collection.run("write", "--undo", "--apply") == 0


@pytest.mark.parametrize("touched", [False, True])
def test_undo_tells_renamed_copies_apart_by_their_times(collection, caplog, touched):
    for name in ("a", "b"):
        collection.add(f"{name}.jpg")
    first, second = (collection.photos / f"{name}.jpg" for name in "ab")
    second.write_bytes(first.read_bytes())
    for number, name in enumerate("ab", 1):
        sidecar = collection.photos / f"{name}.jpg.xmp"
        sidecar.write_bytes(xmp("same", f"200{number}:05:05 00:00:00"))
    before = collection.files()
    collection.run("scan")
    collection.decide(a=dated("1994-XX-XX"))
    collection.run("write", "--apply")
    for name, new in ("ac", "bd"):
        for end in ("jpg", "jpg.xmp"):
            (collection.photos / f"{name}.{end}").rename(
                collection.photos / f"{new}.{end}"
            )
            if touched:
                os.utime(collection.photos / f"{new}.{end}")
    collection.run("scan")
    moved = collection.files()
    assert collection.run("write", "--undo", "--apply") == touched
    if touched:
        assert "copies of this photo held different things" in caplog.text
        assert collection.files() == moved
    else:
        after = collection.files()
        assert after["c.jpg.xmp"] == before["a.jpg.xmp"]
        assert after["d.jpg.xmp"] == before["b.jpg.xmp"]


@pytest.mark.parametrize("writes", [1, 2])
def test_an_interrupted_write_can_be_repeated_and_undone(
    collection, monkeypatch, writes
):
    collection.add("a.jpg")
    sidecar = collection.photos / "a.jpg.xmp"
    sidecar.write_bytes(EDITED)
    collection.run("scan")
    if writes == 2:
        collection.decide(a=dated("1994-XX-XX"))
        collection.run("write", "--apply")
    collection.decide(a=dated("1995-XX-XX"))

    def stop(*_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(W, "_replace", stop)
        assert collection.run("write", "--apply") == 130
    for repeat in (False, True):
        if repeat:
            assert collection.run("write", "--apply") == 0
        assert collection.run("write", "--undo", "--apply") == 0
        assert sidecar.read_bytes() == EDITED


def test_dates_no_longer_given_are_taken_out(collection, caplog):
    for name in ("span", "cleared", "own", "edited", "kept"):
        collection.add(f"{name}.jpg")
    (collection.photos / "own.jpg.xmp").write_bytes(EDITED)
    collection.run("scan")
    before = collection.files()
    names = ("span", "cleared", "own", "edited", "kept")
    collection.decide(**dict.fromkeys(names, dated("1994-XX-XX")))
    collection.run("write", "--apply")
    written = collection.files()
    changed = collection.photos / "edited.jpg.xmp"
    changed.write_bytes(changed.read_bytes() + b"\n")
    collection.decide(
        span=dated("1993/1996"),
        cleared=Decision(),
        own=Decision("unknown"),
        edited=Decision(),
    )
    caplog.clear()
    assert collection.run("write") == 1
    assert "3 old date(s) to be taken out" in caplog.text
    assert "edited.jpg.xmp still says 1994-XX-XX" in caplog.text
    assert collection.run("write", "--apply") == 1
    after = collection.files()
    assert after.pop("edited.jpg.xmp") and after.pop("kept.jpg.xmp")
    assert after == before
    changed.write_bytes(written["edited.jpg.xmp"])
    assert collection.run("write", "--apply") == 0
    assert not changed.exists()


def test_taking_a_date_out_keeps_the_place(collection):
    collection.add("a.jpg")
    collection.run("scan")
    before = collection.files()
    db = open_index(collection.index)
    save_lives(db, {"h": Life("h", "House", "event", None, 45.5, -73.5)})
    db.close()
    collection.decide(a=dated("1994-XX-XX", life=("h",)))
    collection.run("write", "--apply", "--places")
    collection.decide(a=Decision(life=("h",)))
    for _ in range(2):
        assert collection.run("write", "--apply") == 0
        found = tags(collection.photos / "a.jpg.xmp")
        assert found["XMP-exif:GPSLatitude"] == 45.5
        assert "XMP-exif:DateTimeOriginal" not in found
    assert collection.run("write", "--undo", "--apply") == 0
    assert collection.files() == before


def test_a_corrected_date_is_never_evidence_when_it_comes_back(collection):
    collection.add("a.jpg")
    collection.run("scan")
    for day in ("1994-XX-XX", "1985-XX-XX"):
        collection.decide(a=dated(day))
        collection.run("write", "--apply")
    for path in (collection.photos / "a.jpg.xmp",):
        path.write_bytes(xmp("crop", "1994:01:01 00:00:00"))
    collection.run("scan")
    db = open_index(collection.index)
    (photo,) = load_photos(db)
    db.close()
    assert assess(photo, W.parse_date("2024").latest).group == "undated"


def test_what_a_sidecar_said_itself_stays_evidence(collection):
    collection.add("a.jpg")
    sidecar = collection.photos / "a.jpg.xmp"
    text = EDITED.replace(b"exif:DateTimeOriginal", b"exif:DateTimeDigitized")
    sidecar.write_bytes(text.replace(b"2019:07:04 10:11:12", b"1994:08:28 10:00:00"))
    collection.run("scan")
    collection.decide(a=dated("1994-08-28"))
    collection.run("write", "--apply")
    collection.run("scan")
    db = open_index(collection.index)
    (photo,) = load_photos(db)
    db.close()
    kinds = {e.tag: e.kind for e in photo.evidence if e.source == "sidecar"}
    assert kinds["XMP-exif:DateTimeOriginal"] == "derived"
    assert set(kinds.values()) == {"derived", "digitized"}


def test_the_sidecars_own_time_of_day_is_kept(collection):
    camera = ["-DateTimeOriginal=2019:07:04 10:11:12"]
    collection.add("zone.jpg", *camera, "-ExposureTime=1/60")
    collection.add("scan.jpg")
    for name in ("zone", "scan"):
        text = xmp("crop", "2019-07-05T05:30:00.55-04:00")
        (collection.photos / f"{name}.jpg.xmp").write_bytes(text)
    collection.run("scan")
    collection.decide(zone=dated("2018-07-05"), scan=dated("1994-07-05"))
    assert collection.run("write", "--apply") == 0
    found = {
        name: tags(collection.photos / f"{name}.jpg.xmp")["XMP-exif:DateTimeOriginal"]
        for name in ("zone", "scan")
    }
    assert found == {"zone": "2018:07:05 05:30:00.55-04:00", "scan": "1994:07:05"}


def test_a_listing_leaves_out_what_could_not_be_written(collection, caplog):
    collection.add("a.jpg")
    (collection.photos / "a.jpg.xmp").write_bytes(b"<x:xmpmeta")
    collection.run("scan")
    collection.decide(a=dated("1994-XX-XX"))
    assert collection.run("write") == 1
    assert "0 sidecar(s) to write" in caplog.text
    assert "a.jpg.xmp: left alone" in caplog.text


def test_half_a_sidecar_is_never_left_behind(tmp_path, monkeypatch):
    def refuse(*_):
        raise PermissionError("no hard links here")

    def full(*_):
        raise OSError("no space left")

    monkeypatch.setattr(W.os, "link", refuse)
    with monkeypatch.context() as patch:
        patch.setattr(W, "rename_new", full)
        with pytest.raises(OSError, match="no space"):
            W._replace(tmp_path / "a.xmp", EDITED, None, lambda: None)
    assert not list(tmp_path.iterdir())
    W._replace(tmp_path / "a.xmp", EDITED, None, lambda: None)
    assert (tmp_path / "a.xmp").read_bytes() == EDITED


def test_empty_lists_from_darktable_are_no_loss():
    empty = b"<darktable:masks_history><rdf:Seq/></darktable:masks_history>"
    text = EDITED.replace(b"  </rdf:Description>", empty + b"</rdf:Description>")
    assert empty in text
    (result,) = edit_sidecars([(text, {"XMP-exif:DateTimeOriginal": "1994"})])
    assert isinstance(result, bytes)


def test_a_result_that_is_not_xml_is_refused():
    text = EDITED.replace(b'"UTF-8"', b'"ISO-8859-1"')
    text = text.replace(b"exposure", "été".encode("latin-1"))
    (result,) = edit_sidecars([(text, {"XMP-exif:DateTimeOriginal": "1994"})])
    assert isinstance(result, ExiftoolError)


def test_an_edit_that_loses_something_is_refused(monkeypatch):
    from descan import exiftool

    real = exiftool._call

    def lossy(arguments, given=b""):
        return real(arguments, given.replace(b"-over", b"-XMP-darktable:all=\n-over"))

    monkeypatch.setattr(exiftool, "_call", lossy)
    (result,) = edit_sidecars([(EDITED, {"XMP-exif:DateTimeOriginal": "1994"})])
    assert isinstance(result, ExiftoolError) and "something else" in str(result)


def undone(collection):
    db = open_index(collection.index)
    rows = db.execute("SELECT undone FROM sidecar ORDER BY id").fetchall()
    db.close()
    return [row[0] for row in rows]


def test_undo_reports_a_sidecar_left_behind_by_its_photo(collection, caplog):
    photo = collection.add("a.jpg")
    collection.run("scan")
    collection.decide(a=dated("1994-XX-XX"))
    collection.run("write", "--apply")
    photo.rename(collection.photos / "b.jpg")
    collection.run("scan")
    assert collection.run("write", "--undo", "--apply") == 1
    assert "its photo has another name now" in caplog.text
    (collection.photos / "a.jpg.xmp").rename(collection.photos / "b.jpg.xmp")
    collection.run("scan")
    assert collection.run("write", "--undo", "--apply") == 0
    assert list(collection.files()) == ["b.jpg"]


def test_a_copy_does_not_hide_what_could_not_be_undone(collection, caplog):
    photo = collection.add("a.jpg")
    collection.run("scan")
    collection.decide(a=dated("1994-XX-XX"))
    collection.run("write", "--apply")
    sidecar = collection.photos / "a.jpg.xmp"
    sidecar.write_bytes(sidecar.read_bytes() + b"\n")
    shutil.copy(photo, collection.photos / "copy.jpg")
    collection.run("scan")
    assert collection.run("write", "--undo", "--apply") == 1
    assert "a.jpg.xmp: not undone (edited" in caplog.text


def test_undo_says_when_it_stops_at_an_edit_before_the_same_date(collection, caplog):
    collection.add("a.jpg")
    sidecar = collection.photos / "a.jpg.xmp"
    sidecar.write_bytes(xmp("crop", "2001:05:05 00:00:00"))
    collection.run("scan")
    collection.decide(a=dated("1994-XX-XX"))
    collection.run("write", "--apply")
    edit = tags(sidecar)["XMP-exif:DateTimeOriginal"]
    later = sidecar.read_bytes().replace(b"1994", b"2003")
    assert edit == 1994 and later != sidecar.read_bytes()
    sidecar.write_bytes(later)
    collection.run("write", "--apply")
    assert collection.run("write", "--undo", "--apply") == 1
    assert sidecar.read_bytes() == later
    assert "not undone" in caplog.text


def test_a_copy_renamed_over_another_gets_its_own_sidecar_back(collection):
    first = collection.add("a.jpg")
    shutil.copy(first, collection.photos / "b.jpg")
    for number, name in enumerate("ab", 1):
        sidecar = collection.photos / f"{name}.jpg.xmp"
        sidecar.write_bytes(xmp("same", f"200{number}:05:05 00:00:00"))
    second = (collection.photos / "b.jpg.xmp").read_bytes()
    collection.run("scan")
    collection.decide(a=dated("1994-XX-XX"))
    collection.run("write", "--apply")
    for end in ("jpg", "jpg.xmp"):
        (collection.photos / f"b.{end}").replace(collection.photos / f"a.{end}")
    collection.run("scan")
    assert collection.run("write", "--undo", "--apply") == 1  # the other is gone
    assert collection.files()["a.jpg.xmp"] == second


def test_an_interrupted_undo_is_finished_without_complaint(collection, monkeypatch):
    collection.add("a.jpg")
    sidecar = collection.photos / "a.jpg.xmp"
    sidecar.write_bytes(EDITED)
    collection.run("scan")
    for year in ("1994", "1995"):
        collection.decide(a=dated(f"{year}-XX-XX"))
        collection.run("write", "--apply")
    real = W._put_back

    def stop(*arguments):
        real(*arguments)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(W, "_put_back", stop)
        assert collection.run("write", "--undo", "--apply") == 130
    assert sidecar.read_bytes() == EDITED
    assert collection.run("write", "--undo", "--apply") == 0
    assert undone(collection) == [1, 1]


def kinds(collection):
    collection.run("scan")
    db = open_index(collection.index)
    (photo,) = load_photos(db)
    db.close()
    return {e.kind for e in photo.evidence if e.source == "sidecar"}


@pytest.mark.parametrize("renamed", [False, True])
def test_a_replaced_picture_keeps_what_descan_wrote_apart(collection, caplog, renamed):
    photo = collection.add("a.jpg")
    collection.run("scan")
    collection.decide(a=dated("1994-XX-XX"))
    collection.run("write", "--apply")
    cv2.imwrite(str(photo), cv2.imread(str(photo))[2:, 2:])  # trimmed
    name = "a"
    if renamed:
        name = "b"
        for end in ("jpg", "jpg.xmp"):
            (collection.photos / f"a.{end}").rename(collection.photos / f"b.{end}")
    assert kinds(collection) == {"derived"}
    # Nothing was decided for this picture, so its date is listed but stays.
    assert collection.run("write", "--apply") == 1
    assert "written for the picture that was there before" in caplog.text
    sidecar = collection.photos / f"{name}.jpg.xmp"
    written = sidecar.read_bytes()
    sidecar.write_bytes(xmp("crop", "1994:01:01 00:00:00"))
    assert kinds(collection) == {"derived"}
    sidecar.write_bytes(written)
    collection.run("scan")
    assert collection.run("write", "--undo", "--apply") == 0
    assert not sidecar.exists()


def test_only_the_folder_of_the_index_is_written(collection, caplog):
    collection.add("a.jpg")
    (collection.photos / "trip").mkdir()
    collection.run("scan")
    collection.decide(a=dated("1994-XX-XX"))
    top, collection.photos = collection.photos, collection.photos / "trip"
    saved = ("--originals", top / "saved")
    for options in (("--apply",), ("--undo", "--apply"), saved):
        assert collection.run("write", *options) == 2
    assert "That index is for" in caplog.text
    assert sorted(path.name for path in top.iterdir()) == ["a.jpg", "trip"]


@pytest.mark.parametrize("places", [(), ("--places",)])
def test_a_date_kept_by_an_edit_is_listed_not_claimed_gone(collection, caplog, places):
    collection.add("a.jpg")
    sidecar = collection.photos / "a.jpg.xmp"
    collection.run("scan")
    db = open_index(collection.index)
    save_lives(db, {"h": Life("h", "House", "event", None, 45.5, -73.5)})
    db.close()
    collection.decide(a=dated("1994-XX-XX", life=("h",)))
    collection.run("write", "--apply")
    sidecar.write_bytes(xmp("crop", "1994:01:01 00:00:00"))
    collection.decide(a=dated("1995-XX-XX", life=("h",)))
    collection.run("write", "--apply", *places)
    collection.decide(a=Decision(life=("h",)))
    before = collection.files()
    for _ in range(2):
        assert collection.run("write", "--apply") == 1
    assert "an edit kept it" in caplog.text
    assert collection.files() == before
    assert len(undone(collection)) == 2


def test_a_date_that_cannot_be_checked_is_listed(collection, caplog):
    photo = collection.add("a.jpg")
    collection.run("scan")
    collection.decide(a=dated("1994-XX-XX"))
    collection.run("write", "--apply")
    os.utime(photo)
    collection.decide(a=Decision("unknown"))
    assert collection.run("write", "--apply") == 1
    assert "may still have a date you no longer give" in caplog.text


def test_taking_a_date_out_never_changes_the_place(collection):
    collection.add("a.jpg")
    collection.run("scan")
    db = open_index(collection.index)
    here = Life("h", "Here", "event", None, 45.5, -73.5)
    save_lives(db, {"h": here, "t": Life("t", "There", "event", None, 10.0, 20.0)})
    db.close()
    collection.decide(a=dated("1994-XX-XX", life=("h",)))
    collection.run("write", "--apply", "--places")
    collection.decide(a=Decision(life=("t",)))
    collection.run("write", "--apply")
    found = tags(collection.photos / "a.jpg.xmp")
    assert found["XMP-exif:GPSLatitude"] == 45.5
    assert "XMP-exif:DateTimeOriginal" not in found


def test_a_date_added_since_the_scan_stays_evidence(collection):
    collection.add("a.jpg")
    collection.run("scan")
    text = xmp("crop", "1994:08:28 10:00:00").replace(
        b"DateTimeO", b"DateTimeDigitizedO"
    )
    text = text.replace(b"DateTimeDigitizedOriginal", b"DateTimeDigitized")
    (collection.photos / "a.jpg.xmp").write_bytes(text)
    collection.decide(a=dated("1994-08-28"))
    collection.run("write", "--apply")
    assert kinds(collection) == {"derived", "digitized"}


def test_midnight_added_by_an_editor_is_not_a_time(collection):
    camera = ["-DateTimeOriginal=2019:07:04 10:11:12", "-ExposureTime=1/60"]
    collection.add("a.jpg", *camera)
    collection.run("scan")
    collection.decide(a=dated("1994-XX-XX"))
    collection.run("write", "--apply")
    sidecar = collection.photos / "a.jpg.xmp"
    sidecar.write_bytes(xmp("crop", "1994:01:01 00:00:00"))
    collection.run("scan")
    collection.decide(a=dated("1994-08-28"))
    collection.run("write", "--apply")
    assert tags(sidecar)["XMP-exif:DateTimeOriginal"] == "1994:08:28 10:11:12"


def test_long_names_are_exported(collection):
    name = "é" * 120
    collection.add(f"{name}.jpg")
    (collection.photos / f"{name}.jpg.xmp").write_bytes(EDITED)
    collection.run("scan")
    collection.decide(**{name: dated("1994-XX-XX")})
    collection.run("write", "--apply")
    saved = collection.photos.parent / "saved"
    assert collection.run("write", "--originals", saved) == 0
    assert [path.read_bytes() for path in saved.iterdir()] == [EDITED]


def test_a_listing_leaves_out_what_is_in_the_way(collection, caplog):
    collection.add("link.jpg")
    collection.add("folder.jpg")
    (collection.photos / "link.jpg.xmp").symlink_to("nowhere")
    (collection.photos / "folder.jpg.xmp").mkdir()
    collection.run("scan")
    collection.decide(link=dated("1994"), folder=dated("1994"))
    assert collection.run("write") == 0
    assert "something else where the sidecar goes (2)" in caplog.text
    with pytest.raises(SystemExit):
        collection.run("write", "--originals", "x", "--undo")


def after(monkeypatch, name, change):
    """Run ``change`` once, right after the named step of the plan."""
    real, waiting = getattr(W, name), [change]

    def step(*arguments):
        found = real(*arguments)
        if waiting:
            waiting.pop()()
        return found

    monkeypatch.setattr(W, name, step)


def replaced(collection, name="a.jpg"):
    """Another picture under the same name, with the size and time it had."""
    path = collection.photos / name
    old = path.stat()
    path.with_name("new").write_bytes(path.read_bytes()[::-1])
    path.with_name("new").replace(path)
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))


def moved(collection):
    (collection.photos / "a.jpg").rename(collection.photos.parent / "a.jpg")


def disowned(collection):
    """The sidecar in the other form is now the one that counts."""
    (collection.photos / "a.jpg.xmp").write_bytes(b"another editor's")


def shared(collection):
    (collection.photos / "a.CR2").write_bytes(b"a raw file")


AFTER_PLANNING = [
    (replaced, "a.jpg changed, moved or is gone"),
    (moved, "a.jpg changed, moved or is gone"),
    (disowned, "which sidecar belongs to a.jpg changed"),
    (shared, "which sidecar belongs to a.jpg changed"),
]


@pytest.mark.parametrize(("change", "reason"), AFTER_PLANNING)
@pytest.mark.parametrize("step", ["write", "undo", "withdraw", "withdraw place"])
def test_a_sidecar_is_left_alone_when_its_photo_changes_after_planning(
    collection, monkeypatch, caplog, change, reason, step
):
    collection.add("a.jpg")
    sidecar = collection.photos / "a.xmp"
    sidecar.write_bytes(EDITED)
    collection.run("scan")
    options, hook = ["--apply"], "edit_sidecars"
    if step == "withdraw place":
        options.append("--places")
        db = open_index(collection.index)
        save_lives(db, {"home": Life("home", "Home", "event", None, 45.5, -73.5)})
        db.close()
    collection.decide(a=dated("1994-XX-XX", life=("home",)))
    if step != "write":
        assert collection.run("write", *options) == 0
        hook = "_read_contents"
        if step == "undo":
            options, hook = ["--undo", "--apply"], "_check_place"
        else:
            collection.decide(a=Decision("unknown", life=("home",)))
    held = sidecar.read_bytes()
    assert (held == EDITED) == (step == "write")
    caplog.clear()
    with monkeypatch.context() as patch:
        after(patch, hook, lambda: change(collection))
        assert collection.run("write", *options) == 1
    assert sidecar.read_bytes() == held
    assert f"a.xmp: left alone ({reason}" in caplog.text or (
        "a.xmp still says 1994" in caplog.text and reason in caplog.text
    )
    assert not list(collection.photos.glob(".descan*"))
    db = open_index(collection.index)
    rows = db.execute("SELECT original, undone FROM sidecar").fetchall()
    db.close()
    assert [tuple(row) for row in rows] == ([] if step == "write" else [(EDITED, 0)])


@pytest.mark.parametrize("change", [replaced, moved, shared])
def test_no_sidecar_is_made_for_a_photo_that_changed(collection, monkeypatch, change):
    collection.add("a.jpg")
    collection.run("scan")
    collection.decide(a=dated("1994-XX-XX"))
    after(monkeypatch, "edit_sidecars", lambda: change(collection))
    # Beside a raw file, a.jpg.xmp is still this photo's alone.
    assert collection.run("write", "--apply") == (0 if change is shared else 1)
    made = (collection.photos / "a.jpg.xmp").exists()
    assert made == (change is shared)


def test_a_sidecar_another_editor_saves_during_undo_is_kept(collection, monkeypatch):
    collection.add("a.jpg")
    collection.run("scan")
    collection.decide(a=dated("1994-XX-XX"))
    collection.run("write", "--apply")
    sidecar = collection.photos / "a.jpg.xmp"
    after(monkeypatch, "_check_place", lambda: sidecar.write_bytes(EDITED))
    assert collection.run("write", "--undo", "--apply") == 1
    assert sidecar.read_bytes() == EDITED


@pytest.mark.parametrize("operation", ["undo", "withdraw"])
def test_review_shared_sidecar_must_not_be_mutated(collection, operation):
    collection.add("a.jpg")
    sidecar = collection.photos / "a.xmp"
    sidecar.write_bytes(EDITED)
    assert collection.run("scan") == 0
    collection.decide(a=dated("1994-08-XX"))
    assert collection.run("write", "--apply") == 0
    assert sidecar.read_bytes() != EDITED
    collection.add("a.png")
    before = collection.files()
    if operation == "undo":
        status = collection.run("write", "--undo", "--apply")
    else:
        collection.decide(a=Decision("unknown"))
        status = collection.run("write", "--apply")
    assert collection.files() == before
    assert status != 0
    (collection.photos / "a.png").unlink()
    if operation == "undo":
        status = collection.run("write", "--undo", "--apply")
    else:
        status = collection.run("write", "--apply")
    assert status == 0
    assert sidecar.read_bytes() == EDITED


@pytest.mark.parametrize(
    ("bulk", "origin"),
    [
        (True, 'approved with "Select all"'),
        (None, "older approval with unknown provenance"),
    ],
)
def test_dates_a_clock_correction_contradicts_are_held_back(
    collection, caplog, bulk, origin
):
    for name, day in {"a": "03:01", "b": "05:10", "c": "07:04"}.items():
        collection.add(
            f"{name}.jpg",
            f"-DateTimeOriginal=2008:{day} 10:11:12",
            "-ExposureTime=1/60",
            "-Model=Canon",
            "-ExifIFD:SerialNumber=420115",
        )
    collection.run("scan")
    collection.decide(b=dated("2008-05-XX", bulk=bulk, tag="Trip"))
    assert collection.run("write", "--apply") == 0
    sidecar = collection.photos / "b.jpg.xmp"
    earlier = sidecar.read_bytes()
    assert "Select all" not in caplog.text

    # Two photos seen one by one show that the clock was a year slow.
    collection.decide(a=dated("2009-03-01"), c=dated("2009-07-04"))
    assert collection.run("write", "--apply") == 0
    assert f"b.jpg: left out 2008-05-XX, {origin}" in caplog.text
    assert "it may be 2009-05-10" in caplog.text
    assert sidecar.read_bytes() == earlier  # not taken out before someone chooses
    assert "2 sidecar(s) written" in caplog.text
    assert collection.run("write", "--undo", "--apply") == 0
    collection.run("write", "--apply")
    assert not sidecar.exists()

    # The plan keeps the tag, which nothing contradicts.
    caplog.clear()
    assert collection.run("export") == 0
    assert "b.jpg: left out 2008-05-XX" in caplog.text
    entries = json.loads((collection.index / "plan.json").read_text())["photos"]
    assert sorted((e.get("date"), e.get("tag")) for e in entries if "date" in e) == [
        ("2009-03-01", None),
        ("2009-07-04", None),
    ]
    assert [set(e) for e in entries if "tag" in e] == [{"id", "file", "status", "tag"}]
    assert [e["tag"] for e in entries if e.get("status") == "doubted"] == ["Trip"]
    collection.monkeypatch.setattr(
        sys,
        "argv",
        [
            "descan-rename",
            str(collection.photos),
            "--timeline",
            str(collection.index / "plan.json"),
        ],
    )
    assert rename_photos.main() == 0
    assert "skip b.jpg (its date is in doubt" in caplog.text

    collection.decide(b=dated("2009-05-10", basis="clock"))
    collection.run("write", "--apply")
    assert sidecar.exists()
