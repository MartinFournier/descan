from datetime import date
from pathlib import Path

import pytest

from descan.dates import format_range
from descan.timeline_evidence import Assessment, Photo, with_guess
from descan.timeline_index import open_index
from descan.timeline_names import name_dates, read_names
from descan.timeline_report import write_report
from descan.timeline_review import Review, ReviewError
from descan.timeline_scan import Observation, PhotoFile, store

TODAY = date(2026, 12, 25)
UNDATED = Assessment("undated", None, [])


def read(*names):
    found = read_names(names, TODAY)
    return format_range(found[0]) if found else None


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Noël 1994", "1994-12-XX"),
        ("Noël_94", "1994-12-XX"),  # as macOS stores accents
        ("été 89", "1989-06/1989-09"),
        ("ete89", "1989-06/1989-09"),
        ("Summer '05", "2005-06/2005-09"),
        ("hiver 1994", "1993-12/1995-03"),
        ("dec-jan 1994", "1993-12/1995-03"),
        ("juin-juillet 1994", "1994-06/1994-07"),
        ("Pâques 1990", "1990-03/1990-04"),
        ("beach 1994", "1994-XX-XX"),
        ("1994-08", "1994-08-XX"),
        ("1994_08_28 beach", "1994-08-28"),
        ("28 août 1994", "1994-08-28"),
        ("1er juillet 1994", "1994-07-01"),
        ("August 28th, 1994", "1994-08-28"),
        ("1993-1996", "1993/1996"),
        ("1993-96", "1993/1996"),
        ("années 80", "198X-XX-XX"),
        ("Années 1980", "198X-XX-XX"),
        ("the 80's", "198X-XX-XX"),
        ("1980s", "198X-XX-XX"),
        ("Mum '80", "1980-XX-XX"),
        ("Noël 1994-03", "1994-12-XX"),  # the third picture
        ("été 1994-12", "1994-06/1994-09"),
        ("mariage 1985-05", "1985-05-XX"),
        ("du 1 au 15 juillet 1994", "1994-07-XX"),
        ("14-21 juillet 1994", "1994-07-XX"),
        ("July 14-21, 1994", "1994-07-XX"),
        ("24 et 25 décembre 1994", "1994-12-XX"),
        ("28 août au 4 septembre 1994", "1994-08/1994-09"),
        ("25 déc 1994 - 2 janv 1995", "1994-12/1995-03"),
        ("1994-08-28 au 1994-09-04", "1994-08-28/1994-09-04"),
        ("1994-08-28 au 30", "1994-XX-XX"),
        ("1998-02 à 1999-05", "1998-02/1999-05"),
        ("Hiver 93-94", "1993-12/1994-03"),
        ("été 89-90", "1989/1990"),
        ("1999-00", "1999/2000"),
        ("années 2000", "200X-XX-XX"),
        ("the 2000s", "200X-XX-XX"),
        ("1910s", "191X-XX-XX"),
        ("Noël (1994)", "1994-12-XX"),
        ("Sam 2001", "2001-XX-XX"),
    ],
)
def test_dates_people_write(name, expected):
    assert read(name) == expected


@pytest.mark.parametrize(
    "name",
    [
        "beach",
        "Noël",
        "DSC_1994",
        "IMG_2001",
        "scan 1994",
        "p1994",
        "juin 12",  # the 12th?
        "beach 94",
        "12 94",
        "1950-2010",
        "2094",
        "route 19945",
        "marche 94",
        "1234",
        "années 70-80",
        "1970s-1980s",
        "avant 1960",
        "vers 1950",
        "before 1960",
        "après Noël 1994",
        "Grandma June 80th birthday",
        "Tante May 90 ans",
        "1er mai 40 ans de Papa",
        "Noël 50 photos",
        "clip 30s",
        "100_1994",
        "_MG_1994",
        "IMG_E1994",
        "SAM_2001",
        "MVI_1994",
        "Image (1994)",
        "P1010001 (2001)",
        "IMG_20150302_1994",
        "Numérisation 2015-03-02",
        "numérisé en 2012",
        "wallpaper 1920x1080",
        "négatif 2000dpi",
    ],
)
def test_names_that_say_nothing(name):
    assert read(name) is None


def test_folders_complete_the_file_name():
    assert read("beach", "Noël", "1994") == "1994-12-XX"
    assert read("beach", "1994", "Noël") == "1994-XX-XX"
    assert read("Noël 1994", "Summer 1989") == "1994-12-XX"  # the closest wins
    assert read_names(("beach", "Noël", "1994"), TODAY)[1] == "1994/Noël"


def named(path, known=UNDATED, **details):
    photo = Photo("x", [Path(path)], **details)
    return name_dates({"x": photo}, {"x": known}, Path("/p1994"), TODAY).get("x")


def test_only_offered_and_silent_when_a_good_date_fits():
    found = named("/p1994/Noël 1994/beach.jpg")
    assert (found.suggested, found.options) == (None, ["1994-12-XX"])
    assert "Noël 1994" in found.reasons[0]
    assert named("/p1994/a.jpg") is None  # the photo folder's own name says nothing
    assert named("/p1994/1999-01-01__Me 1987_seq001__a.jpg") is None  # descan's own
    good = Assessment("camera", "1994-12-24", [], trusted=True)
    assert named("/p1994/Noël 1994/a.jpg", good) is None
    other = Assessment("camera", "2019-07-04", [], trusted=True)
    kept = with_guess(other, named("/p1994/Noël 1994/a.jpg", other))
    assert (kept.group, kept.suggested) == ("camera", "2019-07-04")
    assert kept.options == ["1994-12-XX", "2019-07-04"]


def test_scan_names_are_used_when_the_photos_own_say_nothing():
    scan = Path("/scans/Album 1987/page 3.png")
    assert named("/p1994/a.jpg", scan=scan).options == ["1987-XX-XX"]
    assert named("/p1994/1990/a.jpg", scan=scan).options == ["1990-XX-XX"]


def test_a_date_only_in_the_filename_is_a_name_like_any_other(tmp_path):
    db = open_index(tmp_path, create=True)
    seen = [Observation("filename", "name", "filename", "1994-08-28", "1994-08-28")]
    path = Path("/photos/1994-08-28 beach.jpg")
    store(db, PhotoFile(path, "s", "a", observations=seen))
    store(db, PhotoFile(Path("/photos/b.jpg"), "s", "b"))
    review = Review(db, tmp_path, Path("/photos"))
    found = review.assessments["a"]
    assert (found.group, found.suggested) == ("name", None)
    assert found.options == ["1994-08-28"]
    picked = {"action": "date", "date": "1994-08-28", "offered": True}
    review.decide({"action": "event", "ids": ["a", "b"]})
    review.decide({**picked, "ids": ["a"]})
    assert review.decisions["a"].basis == "name"
    assert review.assessments["b"].suggested is None
    db.close()


def test_a_reading_other_photos_settled_is_no_proof(tmp_path):
    db = open_index(tmp_path, create=True)
    for name in "abc":
        store(db, PhotoFile(Path(f"/photos/{name}.jpg"), "s", name))
    readings = '["1994-03-04", "1994-04-03"]'
    db.execute("INSERT INTO stamp VALUES ('a', 1, '3 4 ''94', 1, ?)", (readings,))
    review = Review(db, tmp_path, Path("/photos"))
    review.decide({"action": "event", "ids": ["a", "b"]})
    review.decide({"action": "date", "ids": ["b"], "date": "1994-04-03"})
    assert review.assessments["a"].suggested == "1994-04-03"
    review.decide({"action": "accept", "ids": ["a"]})
    assert review.decisions["a"].basis == "event"
    # Choosing the other reading is the person's own judgement.
    review.decide(
        {"action": "date", "ids": ["a"], "date": "1994-03-04", "offered": True}
    )
    assert review.decisions["a"].basis is None
    db.close()


def test_names_never_date_photos_by_themselves(tmp_path):
    db = open_index(tmp_path, create=True)
    root = Path("/photos")
    taken = [Observation("image", "ExifIFD:DateTimeOriginal", "capture", "x", "2019")]
    for name in ("Noël 1994/a", "Noël 1994/b", "c"):
        store(db, PhotoFile(root / f"{name}.jpg", "s", name[-1]))
    store(db, PhotoFile(root / "1994/d.jpg", "s", "d", observations=taken))
    review = Review(db, tmp_path, root)
    assert review.matching({"group": "name"}) == ["a", "b"]
    assert review.assessments["d"].suggested == "2019"  # doubtful, yet kept
    for request in ({"ids": ["a"]}, {"filter": {"group": "name"}, "revision": 0}):
        with pytest.raises(ReviewError):
            review.decide({"action": "accept", **request})
    # Picking it is fine, but it is no proof for the photo's event.
    review.decide({"action": "event", "ids": ["a", "c"]})
    picked = {"action": "date", "ids": ["a"], "offered": True}
    review.decide({**picked, "date": review.assessments["a"].options[0]})
    assert review.decisions["a"].basis == "name"
    assert review.assessments["c"].group == "undated"

    report = write_report(db, tmp_path, root, TODAY).parent
    assert "Could be 1994-12-XX" in (report / "name-1.html").read_text()
    db.close()
