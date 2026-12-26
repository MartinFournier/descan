import shutil
import sqlite3
import subprocess
from dataclasses import replace
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pytest

from descan.timeline_clock import clock_corrections
from descan.timeline_evidence import Evidence, Photo, load_photos, recorded_date
from descan.timeline_index import INDEX_NAME, UPGRADES, open_index
from descan.timeline_plan import Decision, load_decisions, save_decisions
from descan.timeline_review import Review, ReviewError
from descan.timeline_scan import Observation, PhotoFile, device_of, scan, store

TODAY = date(2026, 12, 1)
TAG = "ExifIFD:DateTimeOriginal"


def shoot(*days, camera="Canon", device="Canon no. 1234"):
    return {
        day: Photo(
            day,
            [Path(f"/{day}.jpg")],
            camera=camera,
            device=device,
            has_exposure=True,
            evidence=[Evidence("image", TAG, "capture", day, day)],
        )
        for day in days
    }


def judge(photos, approved):
    decisions = {
        key: value if isinstance(value, Decision) else Decision("dated", value)
        for key, value in approved.items()
    }
    return clock_corrections(photos, decisions, TODAY)


def suggest(photos, approved):
    return {key: found.suggested for key, found in judge(photos, approved).items()}


SLOW = {"2008-03-01": "2009-03-01", "2008-07-04": "2009-07-04"}  # by one year


def test_wrong_year_needs_two_agreeing_days():
    photos = shoot("2008-03-01", "2008-05-10", "2008-07-04")
    photos["same day"] = replace(photos["2008-03-01"], id="same day")
    assert suggest(photos, {"2008-03-01": "2009-03-01"}) == {}
    del photos["same day"]
    found = judge(photos, SLOW)
    assert {key: item.suggested for key, item in found.items()} == {
        "2008-05-10": "2009-05-10"
    }
    assert "1 year slow" in found["2008-05-10"].reasons[0]


def test_nothing_outside_the_approved_photos_is_changed():
    photos = shoot("2008-01-01", *SLOW, "2008-07-05", "2010-06-01")
    assert suggest(photos, SLOW) == {}


def test_a_day_that_disagrees_ends_the_correction():
    days = ["2010-01-01", "2010-01-05", "2010-01-07", "2010-02-01", "2010-02-05"]
    late = {"2010-01-01": "2010-01-31", "2010-02-05": "2010-03-07"}  # 30 days
    assert set(suggest(shoot(*days), late)) == set(days[1:4])
    right = {**late, "2010-01-07": "2010-01-07"}
    assert suggest(shoot(*days), right) == {}
    vague = {**late, "2010-01-07": "2010-01"}
    assert suggest(shoot(*days), vague) == {}
    fitting = {**late, "2010-01-07": "2010-02"}
    assert set(suggest(shoot(*days), fitting)) == {"2010-01-05", "2010-02-01"}


def test_a_year_can_also_be_a_number_of_days():
    # 366 days over a February 29: the first pair alone looks like one year.
    photos = shoot("2008-01-10", "2008-02-10", "2008-02-29")
    leap = {"2008-01-10": "2009-01-10", "2008-02-29": "2009-03-01"}
    assert suggest(photos, leap) == {"2008-02-10": "2009-02-10"}
    photos = shoot("2008-01-10", "2008-03-10", "2008-03-20")
    days = {"2008-01-10": "2009-01-10", "2008-03-20": "2009-03-21"}
    assert suggest(photos, days) == {"2008-03-10": "2009-03-11"}
    # Where both would do, whole years are likelier.
    photos = shoot("2008-03-01", "2008-05-10", "2008-07-04", "2008-08-01")
    assert suggest(photos, SLOW)["2008-05-10"] == "2009-05-10"
    found = judge(photos, {**SLOW, "2008-08-01": "2008-08-01"})  # put right
    assert "1 year slow" in found["2008-05-10"].reasons[0]


def test_a_range_after_the_last_exact_day_changes_nothing_before_it():
    photos = shoot(*SLOW, "2008-05-10", "2008-07-10")
    for later in ("2009-07", "1994"):
        found = suggest(photos, {**SLOW, "2008-07-10": later})
        assert found == {"2008-05-10": "2009-05-10"}


def test_photos_left_for_later_are_still_corrected():
    photos = shoot(*SLOW, "2008-05-10")
    assert suggest(photos, {**SLOW, "2008-05-10": Decision("deferred")})
    assert not suggest(photos, {**SLOW, "2008-05-10": Decision("unknown")})


def test_recorded_date_is_one_day_from_the_image_itself():
    def seen(*claims):
        return Photo(
            "x", [], evidence=[Evidence(s, TAG, "capture", d, d) for s, d in claims]
        )

    day = date(2008, 5, 10)
    assert recorded_date(seen(("image", "2008-05-10"))) == day
    assert recorded_date(seen(("image", "2008-05-10"), ("sidecar", "1994"))) == day
    assert recorded_date(seen(("sidecar", "2008-05-10"))) is None
    assert recorded_date(seen(("image", "2008-05"))) is None
    several = seen(("image", "2008-05-10"), ("image", "2008-05-11"))
    assert recorded_date(several) is None


@pytest.mark.parametrize("last", ["2009-07-05", "2008-07-04", "2009-07"])
def test_disagreeing_correct_or_vague_photos_give_nothing(last):
    photos = shoot("2008-03-01", "2008-05-10", "2008-07-04")
    assert suggest(photos, {**SLOW, "2008-07-04": last}) == {}


def test_accepted_corrections_are_not_proof():
    photos = shoot("2008-03-01", "2008-05-10", "2008-07-04")
    accepted = Decision("dated", "2009-07-04", basis="clock")
    assert suggest(photos, {**SLOW, "2008-07-04": accepted}) == {}


def test_review_only_stamp_does_not_veto_camera_clock_correction():
    middle = "2008-05-10"
    photos = shoot(*SLOW, middle)
    photos[middle].stamp = "02 4 2"
    photos[middle].stamp_dates = ["2002-04-02"]
    assert suggest(photos, SLOW) == {middle: "2009-05-10"}
    photos[middle].stamp = "'02 4 2"
    assert suggest(photos, SLOW) == {}


def test_other_cameras_scans_prints_and_future_dates_are_left_alone():
    photos = shoot(*SLOW, "2008-05-10", "2008-05-12", "2008-05-14")
    photos["2008-05-10"].device = "Nikon no. 1234"
    photos["2008-05-12"].has_exposure = False
    photos["2008-05-14"].stamp_dates = ["2008-05-14"]
    assert suggest(photos, SLOW) == {}
    photos["2008-05-14"].stamp_dates = ["2009-05-14"]
    assert suggest(photos, SLOW) == {"2008-05-14": "2009-05-14"}
    photos = shoot("2024-01-01", "2024-12-15", "2024-12-30")
    slow = {"2024-01-01": "2026-01-01", "2024-12-30": "2026-12-30"}
    assert suggest(photos, slow) == {}


def test_review_offers_and_withdraws_corrections(tmp_path):
    db = open_index(tmp_path, create=True)
    for day in ("2008-03-01", "2008-05-10", "2008-07-04"):
        seen = [Observation("image", TAG, "capture", day, day)]
        store(
            db,
            PhotoFile(
                Path(f"/{day}.jpg"),
                "s",
                day,
                camera="Canon",
                device="Canon no. 1234",
                has_exposure=True,
                observations=seen,
            ),
        )
    review = Review(db, tmp_path, Path("/"))
    review.decide({"action": "date", "ids": ["2008-03-01"], "date": "2009-03-01"})
    review.decide({"action": "date", "ids": ["2008-07-04"], "date": "2009-07-04"})
    assert review.matching({"group": "clock"}) == ["2008-05-10"]
    with pytest.raises(ReviewError, match="page by page"):  # never in bulk
        review.decide({"action": "accept", "filter": {}, "revision": review.revision})
    assert "2008-05-10" not in review.decisions
    # The camera's own date stays on offer.
    shown = review.assessments["2008-05-10"]
    assert shown.options == ["2009-05-10", "2008-05-10"]
    review.decide({"action": "accept", "ids": ["2008-05-10"]})
    kept = load_decisions(db)["2008-05-10"]
    assert (kept.date, kept.basis) == ("2009-05-10", "clock")
    review.undo({})
    # The same goes for picking it from the options, but not for the photo's own.
    for picked, basis in (("2009-05-10", "clock"), ("2008-05-10", None)):
        request = {"action": "date", "ids": ["2008-05-10"], "offered": True}
        review.decide({**request, "date": picked})
        assert review.decisions["2008-05-10"].basis == basis
        review.undo({})
    review.undo({})
    assert review.matching({"group": "clock"}) == []
    db.close()


def test_two_cameras_of_one_model_have_their_own_clocks():
    # One was a year slow; the other, used on the same days, was right.
    slow = shoot(*SLOW, "2008-05-10", device="Canon no. 1234")
    right = {
        f"other {day}": replace(photo, id=f"other {day}", device="Canon no. 5678")
        for day, photo in shoot(*SLOW, "2008-05-10", "2008-05-11").items()
    }
    assert suggest({**slow, **right}, SLOW) == {"2008-05-10": "2009-05-10"}
    # A day from each isn't two days from one.
    first, last = SLOW.items()
    mixed = dict([first, (f"other {last[0]}", last[1])])
    assert suggest({**slow, **right}, mixed) == {}


def test_a_model_alone_is_not_a_camera():
    photos = shoot(*SLOW, "2008-05-10", device=None)
    assert suggest(photos, SLOW) == {}
    photos = shoot(*SLOW, "2008-05-10")
    photos["2008-05-10"].device = None
    assert suggest(photos, SLOW) == {}


@pytest.mark.parametrize(
    ("serials", "device"),
    [
        ({"ExifIFD:SerialNumber": 420115}, "Canon no. 420115"),
        ({"ExifIFD:SerialNumber": "0042", "Canon:SerialNumber": 42}, "Canon no. 0042"),
        ({"Canon:SerialNumber": "H0042"}, "Canon no. H0042"),
        ({"ExifIFD:LensSerialNumber": 420115}, None),
        ({"ExifIFD:SerialNumber": float("inf")}, None),  # 12E456 and 34E999
        *(
            ({"ExifIFD:SerialNumber": value}, None)
            for value in ("", "0000000", 0, "12345678", "None", "unknown", "----")
        ),
        ({}, None),
    ],
)
def test_only_a_real_serial_number_tells_cameras_apart(serials, device):
    assert device_of(serials, "Canon") == device
    assert device_of(serials, None) is None


@pytest.mark.skipif(shutil.which("exiftool") is None, reason="needs exiftool")
def test_serial_numbers_are_read_from_photos(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    for number, serial in enumerate(["420115", "420116", "12E45", ""]):
        path = photos / f"{number}.jpg"
        cv2.imwrite(str(path), np.full((16, 16, 3), number * 60, np.uint8))
        options = ["-Make=Canon", "-Model=Canon EOS", f"-ExifIFD:SerialNumber={serial}"]
        command = ["exiftool", "-q", "-overwrite_original", *options, str(path)]
        subprocess.run(command, check=True)
    db = open_index(tmp_path / "index", create=True)
    scan(db, photos, tmp_path / "index")
    found = [photo.device for photo in load_photos(db)]
    assert found == ["Canon EOS no. 420115", "Canon EOS no. 420116", None, None]
    db.execute("UPDATE file SET photo_id = (SELECT MIN(photo_id) FROM file)")
    (copies,) = load_photos(db)
    assert copies.device is None  # they disagree
    db.close()


@pytest.fixture
def bulk(tmp_path):
    """Photos of a camera a year slow, all approved in bulk, then two set right."""
    db = open_index(tmp_path, create=True)
    days = ["2008-02-01", *SLOW, "2008-05-10", "2008-05-20", "2008-08-01"]
    for photo in shoot(*days).values():
        seen = [Observation("image", TAG, "capture", photo.id, photo.id)]
        store(
            db,
            PhotoFile(
                photo.paths[0],
                "s",
                photo.id,
                camera=photo.camera,
                device=photo.device,
                has_exposure=True,
                observations=seen,
            ),
        )
    store(db, PhotoFile(Path("/print.jpg"), "s", "print"))
    db.commit()
    review = Review(db, tmp_path, Path("/"))
    review.decide({"action": "accept", "filter": {}, "revision": 0})
    assert review.matching({}) == ["print"]
    for day, right in SLOW.items():
        review.decide({"action": "date", "ids": [day], "date": right})
    yield review
    db.close()


WRONG = ["2008-05-10", "2008-05-20"]


def test_photos_approved_in_bulk_come_back_if_the_clock_was_wrong(bulk):
    assert bulk.matching({"group": "clock"}) == WRONG
    assert bulk.matching({"state": "done"}) == ["2008-02-01", "2008-08-01", *SLOW]
    # They keep their date until someone chooses.
    assert load_decisions(bulk.db)["2008-05-10"].date == "2008-05-10"
    shown = next(
        photo for photo in bulk.listing({})["photos"] if photo["id"] == "2008-05-10"
    )
    assert (shown["doubted"], shown["status"]) == (True, "dated")
    assert (shown["date"], shown["suggested"]) == ("2008-05-10", "2009-05-10")
    assert shown["options"] == ["2009-05-10", "2008-05-10"]
    # The same after a restart, and never all together.
    again = Review(bulk.db, bulk.directory, Path("/"))
    assert again.doubted == set(WRONG)
    with pytest.raises(ReviewError, match="page by page"):
        again.decide({"action": "accept", "filter": {}, "revision": 0})


def test_corrections_of_photos_approved_in_bulk_can_be_used_and_undone(bulk):
    bulk.decide({"action": "accept", "ids": [*WRONG, "2008-08-01"]})
    for day in WRONG:
        kept = load_decisions(bulk.db)[day]
        assert (kept.date, kept.basis, kept.bulk) == (
            day.replace("2008", "2009"),
            "clock",
            False,
        )
    assert bulk.decisions["2008-08-01"].date == "2008-08-01"  # not in doubt
    assert not bulk.doubted
    bulk.undo({})
    assert bulk.doubted == set(WRONG)
    bulk.undo({})  # one of the two that were set right
    assert not bulk.doubted


def test_keeping_the_cameras_date_says_that_its_clock_was_right(bulk):
    day = WRONG[0]
    keep = {"action": "date", "ids": [day], "date": day, "offered": True}
    assert bulk.decide(keep)["changed"] == 1
    assert not bulk.decisions[day].bulk
    assert not bulk.doubted  # it was right in between, so the other may be too


def test_a_doubted_date_is_no_proof_for_other_photos(bulk):
    together = {"action": "event", "ids": [WRONG[0], "print"]}
    bulk.decide(together)
    assert bulk.assessments["print"].suggested is None
    bulk.undo({})
    bulk.undo({})
    assert not bulk.doubted
    bulk.decide(together)
    assert bulk.assessments["print"].suggested == "2008-05-10"


def test_photos_approved_in_bulk_that_fit_the_correction_stay_approved():
    photos = shoot(*SLOW, "2008-05-10")
    for text, found in (("2009", False), ("2009-05-10", False), ("2008", True)):
        approved = {**SLOW, "2008-05-10": Decision("dated", text, bulk=True)}
        assert bool(suggest(photos, approved)) == found


@pytest.mark.parametrize("version", [13, 14])
def test_migration_can_reopen_old_camera_approval(tmp_path, version):
    middle = "2008-05-10"
    dates = {**SLOW, middle: middle}
    with sqlite3.connect(tmp_path / INDEX_NAME) as db:
        for step in range(version):
            db.executescript(UPGRADES[step])
        db.execute(f"PRAGMA user_version = {version}")
        db.executemany(
            "INSERT INTO decision (photo_id, status, date) VALUES (?, 'dated', ?)",
            dates.items(),
        )

    db = open_index(tmp_path)
    old = load_decisions(db)
    assert all(decision.bulk is None for decision in old.values())
    photos = shoot(*dates)
    assert suggest(photos, old) == {middle: "2009-05-10"}
    save_decisions(db, {middle: replace(old[middle], tag="Still unknown")})
    assert load_decisions(db)[middle].bulk is None
    save_decisions(db, {middle: Decision("dated", middle)})
    assert load_decisions(db)[middle].bulk is False
    assert not suggest(photos, load_decisions(db))
    db.close()
