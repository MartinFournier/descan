from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pytest

from descan import stamps as S
from descan import timeline_stamps as T
from descan.imageio import write_png
from descan.models import ModelMissing, require
from descan.timeline_evidence import Evidence, Photo, assess
from descan.timeline_index import open_index, stamp_path
from descan.timeline_scan import PhotoFile, store

TODAY = date(2026, 12, 1)


@pytest.mark.parametrize(
    ("text", "dates"),
    [
        ("'94 8 28", ["1994-08-28"]),
        ("8 28 '94", ["1994-08-28"]),
        ("99  8 20", ["1999-08-20"]),
        ("'01 8 3", ["2001-08-03"]),
        ("28 8 '06", ["2006-08-28"]),
        ("3 4 '04", ["2004-03-04", "2004-04-03"]),
        ("'01 1 1", ["2001-01-01"]),
        # The apostrophe is easily missed.
        ("01 8 3", ["2001-08-03"]),
        ("03 5 10", ["2003-05-10"]),
        ("01 12 3", ["2001-12-03"]),
        ("28 8 06", ["2006-08-28"]),
        ("3 4 04", ["2004-03-04", "2004-04-03"]),
        ("04 03 05", ["2004-03-05", "2005-04-03", "2005-03-04"]),
        ("'06 08 03", ["2006-08-03"]),
        ("3 4 '94", ["1994-03-04", "1994-04-03"]),
        ("28/08/1994 16:49", ["1994-08-28"]),
        ("2008/08/15 00:33", ["2008-08-15"]),
        ("02-20-2019 09:36:37", ["2019-02-20"]),
        ("AUG 94", ["1994-08-XX"]),
        ("JUL 65", ["1965-07-XX"]),
        ("28 AUG 1994", ["1994-08-28"]),
        ("AUGUST 28 1994", ["1994-08-28"]),
        ("'05 AUG 06", ["2005-08-06"]),
        ("05 AUG '06", ["2006-08-05"]),
        ("05 AUG 06", ["2006-08-05", "2005-08-06"]),
        ("'94 AUG 28", ["1994-08-28"]),
        ("AUG 05 06", ["2006-08-05"]),
    ],
)
def test_parse_stamp(text, dates):
    assert S.parse_stamp(text, TODAY) == dates


@pytest.mark.parametrize(
    "text",
    [
        "",
        "12",
        "A3873",
        "555 12 34",
        "31/02/1994",
        "10 0 94",
        "02/04/2",
        "'06 08 3",
        "28/08/2031",
    ]
    + ["6 5 43", "MARCO 94", "12:30"]
    + ["02/11/2", "02 04 2", "01 8 03", "0 8 08", "04 7 94"],
)
def test_parse_stamp_rejects(text):
    assert S.parse_stamp(text, TODAY) == []


@pytest.fixture
def networks():
    try:
        require("stamps")
    except ModelMissing as error:
        pytest.skip(str(error))


def printed(text, turns=0):
    rng = np.random.default_rng(0)
    photo = rng.integers(40, 110, (900, 1300, 3), dtype=np.uint8)
    photo = cv2.GaussianBlur(photo, (0, 0), 3)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(photo, text, (820, 840), font, 1.5, (60, 170, 255), 3, cv2.LINE_AA)
    return np.ascontiguousarray(np.rot90(photo, turns))


def test_find_stamp_upright_and_on_its_side(networks):
    for turns in (0, 1, 3):
        stamp = S.find_stamp(printed("28/08/1994", turns))
        assert stamp is not None
        assert stamp.dates == ("1994-08-28",)
    assert S.find_stamp(printed("")) is None


@pytest.mark.parametrize("text", ["'01 8 3", "'03 5 10", "'06 11 24", "'94 8 28"])
def test_find_stamp_with_a_short_year(networks, text):
    stamp = S.find_stamp(printed(text))
    assert stamp is not None
    assert S.parse_stamp(text)[0] in stamp.dates


def read_as(monkeypatch, box, *texts):
    """What is found when the versions of one upright line read like this."""
    monkeypatch.setattr(S, "find_text", lambda image: [box])
    readings = iter([*texts, *[("", 0.0)] * 3])  # nothing upside down
    monkeypatch.setattr(S, "read_line", lambda line: S.Reading(*next(readings)))
    return S.find_stamp(np.zeros((900, 1300, 3), np.uint8))


BOTTOM = (800, 800, 1100, 840)


def test_a_weakly_supported_reading_is_not_offered(monkeypatch):
    clear = ("28/08/1994", 0.9)
    odd = read_as(monkeypatch, BOTTOM, clear, clear, ("23/08/1994", 0.7))
    assert odd.dates == ("1994-08-28",)
    close = read_as(monkeypatch, BOTTOM, clear, ("23/08/1994", 0.7), ("", 0.0))
    assert close.dates == ("1994-08-28", "1994-08-23")


def test_text_in_the_middle_of_a_photo_is_no_stamp(monkeypatch):
    assert read_as(monkeypatch, BOTTOM, *[("28/08/1994", 0.5)] * 3) is None  # unsure
    middle = (500, 430, 800, 470)
    assert read_as(monkeypatch, middle, *[("28/08/1994", 0.9)] * 3) is None


def test_digits_upside_down_at_the_top_are_no_stamp(monkeypatch):
    # 99 8 20 is 02 8 66 the other way up; a camera prints along the bottom.
    top = (800, 60, 1100, 100)
    assert read_as(monkeypatch, top, *[("99 8 20", 0.9)] * 3) is None
    assert read_as(monkeypatch, BOTTOM, *[("99 8 20", 0.9)] * 3).dates


def test_a_missed_thin_one_is_put_back():
    # Each digit is a stripe; the 1 in "7 14 89" was not read.
    at = {"7": 0.1, "1": 0.4, "4": 0.5, "8": 0.8, "9": 0.9}
    strip = np.zeros((40, 400, 3), np.uint8)
    for centre in at.values():
        strip[5:35, round(centre * 400) - 4 : round(centre * 400) + 4] = 255
    seen = tuple((digit, centre) for digit, centre in at.items() if digit != "1")
    assert S._with_missed_ones(S.Reading("7 4 89", 0.9, seen), strip) == "7 14 89"
    strip[:, 140:180] = 0
    assert S._with_missed_ones(S.Reading("7 4 89", 0.9, seen), strip) is None


def test_read_stamps_keeps_a_picture_and_resumes(networks, tmp_path):
    index = tmp_path / "index"
    db = open_index(index, create=True)
    for name, text in (("a", "28/08/1994"), ("b", "")):
        write_png(tmp_path / f"{name}.png", printed(text), 1)
        store(db, PhotoFile(tmp_path / f"{name}.png", "s", name))
    (tmp_path / "bad.png").write_bytes(b"x")
    store(db, PhotoFile(tmp_path / "bad.png", "s", "bad"))
    store(db, PhotoFile(tmp_path / "1 gone.png", "s", "a"))  # a copy, now deleted
    counts = T.read_stamps(db, index)
    assert counts == {"read": 2, "found": 1, "unreadable": 1}
    assert stamp_path(index, "a").exists()
    assert not stamp_path(index, "b").exists()
    assert T.read_stamps(db, index)["read"] == 0
    db.close()


def judge(dates, *evidence, text="text", **details):
    photo = Photo("x", [Path("/x.jpg")], evidence=list(evidence), **details)
    photo.stamp, photo.stamp_dates = text, dates
    return assess(photo, TODAY)


def test_stamp_evidence():
    def claim(value, source="image"):
        return Evidence(source, "ExifIFD:DateTimeOriginal", "capture", value, value)

    assert judge(["1994-08-28"]).suggested == "1994-08-28"
    both = ["1994-03-04", "1994-04-03"]
    assert judge(both).suggested is None
    # A doubtful file date that matches one reading settles it.
    settled = judge(both, claim("1994-04-03"))
    assert (settled.group, settled.suggested) == ("stamp", "1994-04-03")
    scanned = judge(["1994-08-28"], claim("2009-05-01"))
    assert scanned.suggested == "1994-08-28"
    assert "2009-05-01" in scanned.reasons[1]
    typed = judge(["1994-08-28"], claim("1995-01-01", "sidecar"))
    assert (typed.group, typed.suggested) == ("check", "1995-01-01")
    differs = judge(["1994-08-28"], claim("2019-07-04"), has_exposure=True)
    assert (differs.group, differs.suggested) == ("check", "2019-07-04")


def test_a_number_that_may_be_a_day_is_not_suggested_as_a_year():
    for text in ("DEC 25", "AUG 12", "12 AUG", "DEC 25 10:30", "25 DEC 16:45"):
        assert not S.year_is_sure(text)
    for text in ("DEC '25", "AUG 94", "AUG 2012", "28 AUG 12", "AUG 94 10:30"):
        assert S.year_is_sure(text)
    doubtful = judge(["2012-08-XX"], text="AUG 12")
    assert (doubtful.suggested, doubtful.options) == (None, ["2012-08-XX"])
    assert "day" in doubtful.reasons[1]


def test_stamp_is_compared_with_every_date():
    image = Evidence("image", "ExifIFD:DateTimeOriginal", "capture", "x", "2009-05-01")
    sidecar = Evidence("sidecar", "XMP:DateCreated", "capture", "x", "1994-04-03")
    result = judge(["1994-03-04", "1994-04-03"], image, sidecar)
    assert (result.group, result.suggested) == ("stamp", "1994-04-03")
    assert result.reasons[1:] == ["The image says 2009-05-01"]


@pytest.mark.parametrize(
    ("text", "candidate"), [("02 4 2", "2002-04-02"), ("01 8 3", "2001-08-03")]
)
def test_inferred_numeric_stamp_is_a_review_option_only(text, candidate):
    dates = S.parse_stamp(text, TODAY)
    assert dates == [candidate]
    found = assess(Photo("x", [], stamp=text, stamp_dates=dates), TODAY)
    assert (found.suggested, found.options, found.trusted, found.own) == (
        None,
        dates,
        False,
        [],
    )


def test_explicit_stamp_year_remains_evidence():
    text = "'01 8 3"
    dates = S.parse_stamp(text, TODAY)
    found = assess(Photo("x", [], stamp=text, stamp_dates=dates), TODAY)
    assert (found.suggested, found.trusted, found.own) == ("2001-08-03", True, dates)


def test_inferred_numeric_stamp_leaves_independently_trusted_metadata_alone():
    text = "5 1 09"
    day = "2009-05-01"
    stamp_dates = S.parse_stamp(text, TODAY)
    assert stamp_dates == [day, "2009-01-05"]
    photo = Photo(
        "x",
        [Path("/x.jpg")],
        stamp=text,
        stamp_dates=stamp_dates,
        evidence=[Evidence("sidecar", "XMP:DateCreated", "capture", day, day)],
    )
    found = assess(photo, TODAY)
    assert (found.group, found.suggested, found.own) == ("sidecar", day, [day])
