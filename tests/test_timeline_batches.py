from pathlib import Path

import pytest

from descan.timeline_index import open_index
from descan.timeline_review import Review
from descan.timeline_scan import Observation, PhotoFile, store

ROOT = Path("/photos")
SMALL, LARGE = (900, 1300), (1200, 1800)


@pytest.fixture
def build(tmp_path):
    db = open_index(tmp_path, create=True)

    def make(*prints, camera=()):
        """Each print is a name, the number of its scan, and its size."""
        for name, scan, (width, height) in prints:
            photo = PhotoFile(ROOT / f"{name}.jpg", "s", name)
            if name in camera:
                photo.has_exposure = True
                day = "2019-07-04"
                tag = "ExifIFD:DateTimeOriginal"
                photo.observations = [Observation("image", tag, "capture", day, day)]
            store(db, photo)
            db.execute(
                "INSERT INTO link VALUES (?, ?, NULL, 0, 0, ?, ?, 0, NULL)",
                (name, f"/scans/scan{scan}.png", width, height),
            )
        db.commit()
        return Review(db, tmp_path, ROOT)

    yield make
    db.close()


def date(review, **days):
    for name, day in days.items():
        review.decide({"action": "date", "ids": [name], "date": day})


def test_batches_follow_the_scans_and_the_print_size(build):
    turned = (LARGE[1] + 9, LARGE[0] - 9)
    review = build(
        ("a", 9, LARGE),
        ("b", 10, turned),  # after scan9, not after scan1
        ("c", 10, SMALL),
        ("d", 11, SMALL),
        ("e", 11, LARGE),
        ("f", 12, SMALL),
        ("g", 13, LARGE),  # none on scan12
    )
    groups = {frozenset(batch.pages) for batch in review.batches}
    assert groups == {frozenset("abe"), frozenset("cdf")}
    shown = review.matching({"batch": review.batch_of["c"]})
    assert shown == ["c", "d", "f"]


def test_a_date_is_offered_only_between_prints_that_agree(build):
    review = build(
        *((name, place, LARGE) for place, name in enumerate("abcde")),
        ("z", 2, LARGE),
        camera=("z",),
    )
    date(review, b="1994-07")
    assert review.assessments["c"].group == "undated"
    date(review, d="1994-12")
    found = review.assessments["c"]
    assert (found.group, found.suggested, found.options) == (
        "batch",
        None,
        ["1994-07/1994-12"],
    )
    # Not beyond them, nor over the photo's own good date.
    assert {review.assessments[key].group for key in "ae"} == {"undated"}
    assert review.assessments["z"].group == "camera"
    date(review, d="1999")
    assert review.assessments["c"].group == "undated"


def test_batches_stop_where_scan_numbers_jump(build):
    review = build(
        *((f"p{number}", number, LARGE) for number in ("0001", "0002", "0450", "0451")),
    )
    assert {frozenset(batch.pages) for batch in review.batches} == {
        frozenset(("p0001", "p0002")),
        frozenset(("p0450", "p0451")),
    }


def test_times_in_scan_names_only_give_the_order(build):
    review = build(("a", "20150302", LARGE), ("b", "20150409", LARGE))
    assert [set(batch.pages) for batch in review.batches] == [{"a", "b"}]


def test_dating_a_print_on_the_same_scan_keeps_the_offer(build):
    prints = [(name, place, LARGE) for place, name in enumerate("abcd")]
    review = build(*prints, ("x", 1, LARGE))
    date(review, a="1994-07", c="1994-12")
    assert review.assessments["b"].options == ["1994-07/1994-12"]
    date(review, x="1994-08")
    assert review.assessments["b"].options == ["1994-07/1994-12"]
    review.decide({"action": "clear", "ids": ["a"]})
    assert review.assessments["b"].options == ["1994-08/1994-12"]


def test_a_borrowed_date_proves_nothing(build):
    review = build(*((name, place, LARGE) for place, name in enumerate("abcd")))
    date(review, a="1994-07", c="1994-08")
    offer = {"action": "date", "ids": ["b"], "date": "1994-07/1994-08"}
    review.decide({**offer, "offered": True})
    assert review.decisions["b"].basis == "batch"
    review.decide({"action": "clear", "ids": ["c"]})
    date(review, d="1994-09")
    assert review.assessments["c"].options == ["1994-07/1994-09"]
