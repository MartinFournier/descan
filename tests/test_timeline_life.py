import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import pytest

from descan import timeline_life as L
from descan.dates import FIRST_PHOTOGRAPH, DateRange, parse_date
from descan.timeline_evidence import Assessment
from descan.timeline_index import INDEX_NAME, UPGRADES, open_index
from descan.timeline_plan import Decision, load_decisions
from descan.timeline_review import Review, ReviewError, StaleError
from descan.timeline_scan import Observation, PhotoFile, store

TODAY = date(2024, 6, 1)
ROOT = Path("/photos")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("1994-07", (date(1994, 7, 1), date(1994, 7, 31))),
        ("1988/1996", (date(1988, 1, 1), date(1996, 12, 31))),
        ("2010/", (date(2010, 1, 1), TODAY)),
        ("2024/", (date(2024, 1, 1), date(2024, 12, 31))),
        ("/", None),
        ("2030/", None),
        ("/1700", None),
        ("soon", None),
    ],
)
def test_dates_can_have_an_open_end(text, expected):
    assert L.parse_limits(text, TODAY) == (DateRange(*expected) if expected else None)
    assert L.parse_limits("/2004", TODAY).latest == date(2004, 12, 31)


def test_positions_are_checked():
    assert L.parse_point(" 45.5017,-73.5673 ") == (45.5017, -73.5673)
    for text in ("91, 0", "0, 181", "45.5", "here", "nan, 1", ""):
        assert L.parse_point(text) is None
    assert L.is_near((45.5, -73.5), (45.508, -73.5))
    assert not L.is_near((45.5, -73.5), (45.51, -73.5))
    assert L.is_near((0.0, 179.999), (0.0, -179.999))


def limit(text):
    return L.Limit(parse_date(text), "Laval") if text else L.Limit(None, "A and B")


@pytest.mark.parametrize(
    "known, within, group, suggested",
    [
        # Narrowed, or left alone when it already fits.
        (("event", "1990/1999", []), "1988/1994", "life", "1990/1994"),
        (("camera", "1994-08-28", [], True), "1994", "camera", "1994-08-28"),
        (("check", "199X", []), "1988/1994", "check", "1990/1994"),
        # Contradicted: only the photo's own good date stays suggested.
        (("camera", "2005-01-02", [], True), "1994", "check", "2005-01-02"),
        (("event", "2005", []), "1994", "check", None),
        (("event", "2005", [], True), "1994", "check", None),
        (("check", "2005-01-02", []), "1994", "check", "1994-XX-XX"),
        # Several readings of a printed date.
        (("stamp", None, ["1994-03-04", "1994-04-03"], True), "1994-04/1994-06")
        + ("stamp", "1994-04-03"),
        (("stamp", None, ["1994-03-04", "1994-04-03"], True), "1994", "stamp", None),
        (("stamp", None, ["1994-03-04", "1994-04-03"], True), "1980", "check", None),
        # Nothing known: a short span is worth suggesting, a lifetime isn't.
        (("undated", None, []), "1988/1994", "life", "1988/1994"),
        (("undated", None, []), "1931/2004", "life", None),
        (("undated", None, []), None, "check", None),
        (("camera", "1994", [], True), None, "check", "1994"),
    ],
)
def test_limits_narrow_what_is_known(known, within, group, suggested):
    day, options, *trusted = known[1:]
    own = ([day] if day else options) if trusted and known[0] != "event" else []
    before = Assessment(known[0], day, [], options, trusted=bool(trusted), own=own)
    result = L.narrow(before, limit(within))
    assert (result.group, result.suggested) == (group, suggested)
    assert day is None or day in (result.suggested, *result.options)


def test_only_the_photos_own_readings_count():
    stamp = ["1994-03-04", "1994-04-03"]
    for name in ("1994-XX-XX", "1994-07-XX"):
        known = Assessment("stamp", None, [], [name, *stamp], trusted=True, own=stamp)
        assert L.narrow(known, limit("1994-04/1996")).suggested == "1994-04-03"
        assert L.narrow(known, limit("1994-07/1994-08")).suggested is None


def test_a_clock_correction_gives_way_to_the_date_that_fits():
    known = Assessment("clock", "2004-07-05", [], [], True, own=["2005-07-05"])
    result = L.narrow(known, limit("2005-07"))
    assert (result.group, result.suggested) == ("check", "2005-07-05")
    assert "2004-07-05" in result.options


def test_nobody_was_photographed_before_photography():
    span = L.Life("x", "Gran", "person", "1820/1830").span(TODAY)
    assert (span.earliest, span.latest) == (FIRST_PHOTOGRAPH, date(1830, 12, 31))


def add(db, name, day=None, where=None, **details):
    seen = [Observation("image", "ExifIFD:DateTimeOriginal", "capture", day, day)]
    seen = seen if day else []
    if where:
        seen.append(Observation("image", "GPS", "gps", where, None))
    path = ROOT / f"{name}.jpg"
    store(db, PhotoFile(path, "s", name, observations=seen, **details))


@pytest.fixture
def setup(tmp_path):
    db = open_index(tmp_path, create=True, shared=True)
    add(db, "camera", "2019-07-04", has_exposure=True)
    add(db, "near", where="45.501000, -73.500000")
    add(db, "plain")
    add(db, "other")
    db.commit()
    yield db, tmp_path, Review(db, tmp_path, ROOT)
    db.close()


def make(review, name, dates="", where="", kind="event", **more):
    request = {"name": name, "dates": dates, "where": where, "kind": kind, **more}
    return review.change_life(request)["id"]


def shown(review, name):
    photos = review.listing({"state": "all"})["photos"]
    return next(photo for photo in photos if photo["id"] == name)


def test_adding_a_photo_narrows_it_and_can_be_undone(setup):
    db, directory, review = setup
    house = make(review, "House", "1988/1994")
    review.decide({"action": "attach", "ids": ["plain"], "life": house})
    photo = shown(review, "plain")
    assert (photo["suggested"], photo["life"], photo["status"]) == (
        "1988/1994",
        ["House"],
        None,
    )
    assert Review(db, directory, ROOT).decisions["plain"].life == (house,)
    assert [p["id"] for p in review.listing({"life": house})["photos"]] == ["plain"]
    # Approving it isn't a guess: the reviewer said so.
    review.decide({"action": "accept", "ids": ["plain"]})
    assert review.decisions["plain"] == Decision(
        "dated", "1988/1994", basis=None, life=(house,)
    )
    review.undo({})
    review.undo({})
    assert shown(review, "plain")["suggested"] is None


def test_several_life_events_combine_or_conflict(setup):
    _, _, review = setup
    house = make(review, "House", "1988/1994")
    gran = make(review, "Gran", "1931/1990", kind="person")
    trip = make(review, "Trip", "2001")
    for life in (house, gran):
        review.decide({"action": "attach", "ids": ["plain"], "life": life})
    assert shown(review, "plain")["suggested"] == "1988/1990"
    review.decide({"action": "attach", "ids": ["plain"], "life": trip})
    photo = shown(review, "plain")
    assert photo["suggested"] is None and "don't overlap" in photo["reasons"][0]
    review.decide({"action": "detach", "ids": ["plain"], "life": trip})
    assert shown(review, "plain")["suggested"] == "1988/1990"


def test_a_narrowed_guess_stays_a_guess(setup):
    _, _, review = setup
    house = make(review, "House", "1988/1994")
    review.decide({"action": "event", "ids": ["plain", "other"]})
    review.decide({"action": "date", "ids": ["other"], "date": "1990/1999"})
    review.decide({"action": "attach", "ids": ["plain"], "life": house})
    assert shown(review, "plain")["suggested"] == "1990/1994"
    review.decide({"action": "accept", "ids": ["plain"]})
    assert review.decisions["plain"].basis is not None


def test_a_reading_that_only_a_guess_chose_is_no_proof(setup):
    db, directory, _ = setup
    readings = '["1994-03-04", "1994-04-03"]'
    for name in ("plain", "other"):
        db.execute(
            "INSERT INTO stamp VALUES (?, 1, '3 4 ''94', 1, ?)", (name, readings)
        )
    review = Review(db, directory, ROOT)
    year = make(review, "Trip", "1994")
    april = make(review, "Spring", "1994-04/1994-06")
    review.decide({"action": "attach", "ids": ["plain", "near"], "life": year})
    review.decide({"action": "attach", "ids": ["other"], "life": april})
    review.decide({"action": "event", "ids": ["plain", "near"]})
    review.decide({"action": "date", "ids": ["near"], "date": "1994-04-03"})
    review.decide({"action": "accept", "ids": ["plain", "other"]})
    assert review.decisions["plain"].basis == "event"  # both readings are in 1994
    assert review.decisions["other"].basis is None  # the reviewer settled it


def test_picking_a_name_within_a_life_event_is_still_a_name(tmp_path):
    db = open_index(tmp_path, create=True)
    add(db, "Noël 1994/a")
    review = Review(db, tmp_path, ROOT)
    house = make(review, "House", "1960/1994-12-15")
    key = "Noël 1994/a"
    review.decide({"action": "attach", "ids": [key], "life": house})
    offered = shown(review, key)["options"]
    assert offered == ["1994-12-01/1994-12-15"]
    review.decide({"action": "date", "ids": [key], "date": offered[0], "offered": True})
    assert review.decisions[key].basis is not None
    db.close()


def test_confirmed_faces_are_never_handed_to_someone_else(setup):
    _, _, review = setup
    gran = make(review, "Gran", "1931/2004", kind="person", followed=True)
    review._apply({"plain": Decision(person=0), "other": Decision(person=-1)})
    for change in (
        {"name": "Paul", "dates": "1980/1992", "followed": True},
        {"name": "Gran", "dates": "1931/2004", "id": gran},
        {"name": "Gran", "id": gran, "remove": True},
    ):
        with pytest.raises(ReviewError, match="2 photo.*Gran.*Forget face"):
            make(review, change.pop("name"), kind="person", **change)
    make(review, "Gran", "1930/2004", kind="person", followed=True, id=gran)
    for state, name in (("yes", "plain"), ("no", "other")):
        found = review.matching({"state": "all", "person": state})
        assert found == [name]
        review.decide({"action": "forget", "ids": found})
    make(review, "Paul", "1980/1992", kind="person", followed=True)


def test_a_person_can_be_followed_after_confirming_faces(setup):
    _, _, review = setup
    review._apply({"plain": Decision(person=0)})
    make(review, "Gran", "1931/2004", kind="person", followed=True)


def test_life_event_changes_can_be_undone(setup):
    db, _, review = setup
    house = make(review, "House", "1988/1994")
    review.decide({"action": "attach", "ids": ["plain"], "life": house})
    make(review, "Home", "1990/1994", id=house)
    review.decide({"action": "detach", "ids": ["plain"], "life": house})
    review.change_life({"id": house, "remove": True})
    assert review.undo({})["what"] == "removing Home"
    assert review.undo({})["what"] == "the last change (1 photos)"
    assert shown(review, "plain")["life"] == ["Home"]
    assert review.undo({})["what"] == "the change to House"
    assert shown(review, "plain")["suggested"] == "1988/1994"
    assert L.load_lives(db)[house].name == "House"
    review.undo({})
    assert review.undo({})["what"] == "adding House"
    assert L.load_lives(db) == review.lives == {}


def test_adding_twice_changes_nothing(setup):
    _, _, review = setup
    ids = [make(review, name) for name in ("A", "B")]
    for life in ids:
        review.decide({"action": "attach", "ids": ["plain"], "life": life})
    again = review.decide({"action": "attach", "ids": ["plain"], "life": ids[0]})
    assert again == {"changed": 0, "skipped": 1}


def test_photos_that_are_gone_do_not_hold_a_life_event(setup):
    db, directory, review = setup
    house = make(review, "House", "1988/1994")
    review.decide({"action": "attach", "ids": ["plain"], "life": house})
    db.execute("DELETE FROM file WHERE photo_id = 'plain'")
    db.commit()
    review = Review(db, directory, ROOT)
    review.change_life({"id": house, "remove": True})
    assert not review.lives


def test_a_saved_change_can_be_undone_whatever_follows(setup, monkeypatch):
    _, _, review = setup
    with monkeypatch.context() as patch:
        patch.setattr(review, "_reassess", lambda: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            review.decide({"action": "date", "ids": ["plain"], "date": "1994"})
    review.undo({})
    assert "plain" not in review.decisions or not review.decisions["plain"].decided


def test_decided_dates_outside_are_flagged_but_kept(setup):
    _, _, review = setup
    house = make(review, "House", "1988/1994")
    review.decide({"action": "date", "ids": ["plain"], "date": "2001"})
    review.decide({"action": "attach", "ids": ["plain"], "life": house})
    photo = shown(review, "plain")
    assert photo["date"] == "2001-XX-XX" and "outside House" in photo["reasons"][0]


def test_places_are_offered_never_added(setup):
    _, _, review = setup
    house = make(review, "House", where="45.5, -73.5")
    make(review, "Summer", "2019-07", "10, 10")
    make(review, "No place", "2019-07")
    names = {
        key: [offer["name"] for offer in shown(review, key)["offers"]]
        for key in ("near", "camera", "plain")
    }
    assert names == {"near": ["House"], "camera": ["Summer"], "plain": []}
    assert not review.decisions
    # The rest of an event follows a photo that was added.
    review.decide({"action": "event", "ids": ["near", "plain"]})
    review.decide({"action": "attach", "ids": ["near"], "life": house})
    assert [o["id"] for o in shown(review, "plain")["offers"]] == [house]
    assert shown(review, "near")["offers"] == []


def test_only_the_followed_person_limits_confirmed_faces(setup):
    _, _, review = setup
    make(review, "Old", "1931/1940", kind="person", followed=True)
    make(review, "Gran", "1990/1999", kind="person", followed=True)
    assert [x.name for x in review.lives.values() if x.followed] == ["Gran"]
    review._apply({"plain": Decision(person=0), "other": Decision(person=-1)})
    assert shown(review, "plain")["suggested"] == "199X-XX-XX"
    assert shown(review, "other")["suggested"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"name": " "},
        {"name": "x" * 101},
        {"name": "HOUSE"},
        {"dates": "someday"},
        {"dates": "2999"},
        {"dates": "1931", "kind": "person"},
        {"where": "Laval"},
    ],
)
def test_bad_input_is_explained(setup, change):
    _, _, review = setup
    make(review, "House")
    with pytest.raises(ReviewError):
        make(review, **{"name": "New", **change})
    assert len(review.lives) == 1


def test_life_events_can_be_changed_and_removed_when_unused(setup):
    db, _, review = setup
    house = make(review, "House", "1988/1994")
    review.decide({"action": "attach", "ids": ["plain"], "life": house})
    with pytest.raises(ReviewError, match="1 photo"):
        review.change_life({"id": house, "remove": True})
    make(review, "House", "1990/1994", id=house)
    assert shown(review, "plain")["suggested"] == "1990/1994"
    with pytest.raises(StaleError):
        make(review, "Late", revision=0)
    review.decide({"action": "clear", "ids": ["plain"]})
    review.change_life({"id": house, "remove": True})
    assert L.load_lives(db) == {}
    review.undo({})  # brings back a photo's link to something that is gone
    assert shown(review, "plain")["life"] == []


def test_older_indexes_gain_life_events_and_are_read_again(tmp_path):
    with closing(sqlite3.connect(tmp_path / INDEX_NAME)) as db:
        for step in range(7):
            db.executescript(UPGRADES[step])
        db.execute("INSERT INTO photo VALUES ('a', NULL)")
        db.execute("INSERT INTO file VALUES ('/a', 'a', 'old', NULL, NULL, 0)")
        db.execute(
            "INSERT INTO decision VALUES ('a', 'dated', '1994', NULL, NULL, NULL, NULL)"
        )
        db.execute("PRAGMA user_version = 7")
        db.commit()
    with closing(open_index(tmp_path)) as db:
        assert load_decisions(db) == {"a": Decision("dated", "1994", bulk=None)}
        assert db.execute("SELECT stamp FROM file").fetchone()[0] == ""
