from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from descan.timeline_clock import clock_corrections
from descan.timeline_evidence import Evidence, Photo, recorded_date
from descan.timeline_index import open_index
from descan.timeline_plan import Decision, load_decisions
from descan.timeline_review import Review
from descan.timeline_scan import Observation, PhotoFile, store

TODAY = date(2026, 12, 1)
TAG = "ExifIFD:DateTimeOriginal"


def shoot(*days, camera="Canon"):
    return {
        day: Photo(
            day,
            [Path(f"/{day}.jpg")],
            camera=camera,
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


def test_other_cameras_scans_prints_and_future_dates_are_left_alone():
    photos = shoot(*SLOW, "2008-05-10", "2008-05-12", "2008-05-14")
    photos["2008-05-10"].camera = "Nikon"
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
                has_exposure=True,
                observations=seen,
            ),
        )
    review = Review(db, tmp_path, Path("/"))
    review.decide({"action": "date", "ids": ["2008-03-01"], "date": "2009-03-01"})
    review.decide({"action": "date", "ids": ["2008-07-04"], "date": "2009-07-04"})
    assert review.matching({"group": "clock"}) == ["2008-05-10"]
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
