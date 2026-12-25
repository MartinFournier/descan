import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from descan import timeline_events as E
from descan.timeline_evidence import Assessment, with_guess
from descan.timeline_index import open_index, thumbnail_path
from descan.timeline_plan import Decision
from descan.timeline_review import Review, ReviewError
from descan.timeline_scan import Observation, PhotoFile, store


def scene(seed):
    rng = np.random.default_rng(seed)
    image = np.full((320, 480, 3), 120, np.uint8)
    for _ in range(90):
        x, y = (int(v) for v in rng.integers(0, (460, 300)))
        w, h = (int(v) for v in rng.integers(8, 60, 2))
        colour = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.rectangle(image, (x, y), (x + w, y + h), colour, -1)
    return image


@pytest.fixture
def index(tmp_path, monkeypatch):
    db = open_index(tmp_path, create=True)
    original = scene(1)
    turn = cv2.getRotationMatrix2D((240, 160), 2, 1.04)
    pictures = {
        "a": original,
        "again": cv2.warpAffine(original, turn, (480, 320)),
        "other": scene(2),
    }
    for name, image in pictures.items():
        store(db, PhotoFile(Path(f"/photos/{name}.jpg"), "s", name))
        path = thumbnail_path(tmp_path, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), image)
    db.commit()
    # Stands in for the downloaded network: everything looks alike.
    monkeypatch.setattr(E, "embed", lambda image, model: np.ones(4, np.float32) / 2)
    yield db, tmp_path
    db.close()


def test_only_scenes_that_line_up_match(index):
    db, directory = index
    counts = E.find_events(db, directory, Path("model"))
    assert (counts["described"], counts["pairs"], counts["scenes"]) == (3, 3, 1)
    assert E.load_matches(db)["a"]["again"].same_picture
    again = E.find_events(db, directory, Path("model"))
    assert (again["described"], again["pairs"], again["scenes"]) == (0, 0, 1)


def test_review_borrows_dates_and_groups_events(index):
    db, directory = index
    E.find_events(db, directory, Path("model"))
    review = Review(db, directory, Path("/photos"))
    assert review.matching({"like": "a"})[:2] == ["a", "again"]
    review.decide({"action": "date", "ids": ["a"], "date": "1994-08"})
    assert review.assessments["again"].suggested == "1994-08-XX"
    assert review.assessments["other"].group == "undated"

    # Only the same place: the date is offered, not suggested.
    place = E.Match(likeness=0.8, points=60, share=0.1)
    copy = review.matches["again"]["a"]
    review.matches["again"]["a"] = place
    review._reassess()
    shown = review.listing({"like": "again"})["photos"][0]
    assert (shown["suggested"], shown["options"]) == (None, ["1994-08-XX"])
    review.matches["again"]["a"] = copy
    review._reassess()

    review.decide({"action": "event", "ids": ["a", "other"]})
    assert review.assessments["other"].suggested == "1994-08-XX"
    review.decide({"action": "event", "ids": ["a", "again"]})  # extends it
    assert len({d.event for d in review.decisions.values()}) == 1
    review.decide({"action": "split", "ids": ["other"]})
    assert review.assessments["other"].group == "undated"
    review.undo({})
    assert review.assessments["other"].group == "event"
    with pytest.raises(ReviewError, match="two photos"):
        review.decide({"action": "event", "ids": ["a"]})


def test_a_damaged_thumbnail_does_not_stop_the_rest(index):
    db, directory = index
    thumbnail_path(directory, "other").write_bytes(b"not a picture")
    counts = E.find_events(db, directory, Path("model"))
    assert (counts["described"], counts["scenes"]) == (2, 1)
    db.execute("DELETE FROM pair")
    thumbnail_path(directory, "again").write_bytes(b"not a picture")
    assert E.find_events(db, directory, Path("model"))["scenes"] == 0


UNDATED = Assessment("undated", None, [])
PLACE = E.Match(likeness=0.8, points=60, share=0.1)
COPY = E.Match(likeness=0.95, points=200, share=0.6)


def event(date=None, **details):
    return Decision("dated" if date else None, date, event="e", **details)


def in_event(*dates, own=UNDATED):
    """What an undecided photo is offered, in an event with these dates."""
    decisions = {str(i): event(day) for i, day in enumerate(dates)}
    assessments = dict.fromkeys(decisions, UNDATED)
    return E.event_dates(
        {**assessments, "own": own}, {**decisions, "own": event()}
    ).get("own")


@pytest.mark.parametrize(
    ("dates", "suggested"),
    [
        (["1994-XX-XX", "1994-08-28"], "1994-08-28"),
        (["1994-08-27", "1994-08-29"], "1994-08-27/1994-08-29"),
        (["1993-XX-XX", "1994-XX-XX"], "1993/1994"),  # not 1993-12-31
        (["1994-08-01", "1994-08-15"], "1994-08-01/1994-08-15"),
        (["1994-08-01", "1994-08-16"], None),
        (["1994-08-27", "1996-08-29"], None),
    ],
)
def test_event_dates_narrow_widen_or_conflict(dates, suggested):
    found = in_event(*dates)
    assert (found.group, found.suggested) == ("event", suggested)
    assert ("split" in found.reasons[0]) == (suggested is None)


def trusted(group, day, *options):
    own = [day] if day else list(options)
    return Assessment(group, day, [], list(options), trusted=True, own=own)


def offered(own, *dates):
    """What the photo shows once the event has been taken into account."""
    guess = in_event(*dates, own=own)
    return with_guess(own, guess) if guess else own


def test_event_never_overrides_the_photos_own_date():
    for group in ("camera", "sidecar", "stamp"):
        assert in_event("1994-08-28", own=trusted(group, "1994-08-28")) is None
        assert in_event("1994-08-28", own=trusted(group, "1994-09-05")) is None
        found = offered(trusted(group, "2004-01-01"), "1994-08-28")
        assert (found.group, found.suggested) == ("check", "2004-01-01")
        assert found.options == ["1994-08-28", "2004-01-01"]
        assert "2004-01-01" in found.reasons[0]
    apart = in_event("1994", "1999", own=trusted("camera", "2004-01-01"))
    assert apart is None


def test_event_and_a_doubtful_date():
    conflict = offered(Assessment("check", "2004-01-01", []), "1994-08-28")
    assert (conflict.group, conflict.suggested) == ("check", None)
    assert conflict.options == ["1994-08-28", "2004-01-01"]
    assert "2004-01-01" in conflict.reasons[0]
    # The 14 days are for good dates only.
    near = offered(Assessment("check", "1994-09-05", []), "1994-08-28")
    assert near.suggested is None
    # When both can be true, the narrower one says more.
    for own, day in (("1994-08-28", "1994"), ("1994", "1994-08-28")):
        assert offered(Assessment("check", own, []), day).suggested == "1994-08-28"
    overlap = offered(Assessment("check", "1993/1995", []), "1994/1996")
    assert overlap.suggested == "1994/1995"


def test_event_settles_an_ambiguous_stamp():
    stamp = trusted("stamp", None, "1994-03-04", "1994-04-03")
    settled = offered(stamp, "1994-04-03")
    assert (settled.group, settled.suggested) == ("stamp", "1994-04-03")
    assert offered(stamp, "1994").suggested is None  # both fit
    conflict = offered(stamp, "2004")
    assert (conflict.group, conflict.suggested) == ("check", None)
    assert "1994-03-04 or 1994-04-03" in conflict.reasons[0]


def test_event_and_a_corrected_clock():
    clock = Assessment("clock", "2009-05-10", [], ["2008-05-10"], trusted=True)
    assert in_event("2009-05-11", own=clock) is None
    doubt = offered(clock, "2008-05-10")
    assert (doubt.group, doubt.suggested) == ("check", None)
    assert doubt.options == ["2008-05-10", "2009-05-10"]


def test_the_photos_own_date_beats_a_clock_correction_the_event_rules_out():
    clock = Assessment("clock", "2009-05-10", [], trusted=True, own=["2008-05-10"])
    found = offered(clock, "2008-05-11")
    assert (found.group, found.suggested) == ("check", "2008-05-10")


def test_a_folder_name_does_not_blur_the_reading_an_event_settles():
    stamp = trusted("stamp", None, "1994-03-04", "1994-04-03")
    named = with_guess(stamp, Assessment("name", None, [], ["1994-XX-XX"]))
    assert offered(named, "1994-04-03").suggested == "1994-04-03"
    wrong = with_guess(stamp, Assessment("name", None, [], ["2004-XX-XX"]))
    assert offered(wrong, "2004").conflict is False
    assert offered(wrong, "2004").suggested is None


def test_event_dates_photos_left_for_later():
    decisions = {"a": event("1994"), "b": Decision("deferred", event="e")}
    found = E.event_dates(dict.fromkeys("ab", UNDATED), decisions)
    assert found["b"].suggested == "1994-XX-XX"


def test_borrowed_dates_are_not_proof():
    borrowed = {"a": event("1994-08-28", basis="event"), "c": event()}
    assert E.event_dates(dict.fromkeys("ac", UNDATED), borrowed) == {}


def in_scene(match, own=UNDATED, approved="1994-08-28", **details):
    return E.scene_dates(
        {"a": UNDATED, "c": own},
        {"a": Decision("dated", approved, **details)},
        {"c": {"a": match}},
        {"a": "a", "c": "c"},
    ).get("c")


def test_same_place_is_not_the_same_day():
    assert in_scene(COPY).suggested == "1994-08-28"
    found = in_scene(PLACE)
    assert (found.suggested, found.options) == (None, ["1994-08-28"])
    assert in_scene(COPY, basis="event") is None


@pytest.mark.parametrize(
    "match",
    [
        E.Match(E.COPY_LIKENESS - 0.01, 200, 0.6),
        E.Match(0.95, 200, E.COPY_SHARE - 0.01),
        E.Match(0.95, E.SAME_SCENE - 1, 0.6),
    ],
)
def test_same_picture_needs_likeness_share_and_points(match):
    assert COPY.same_picture
    assert not match.same_picture


def test_scene_never_overrides_the_photos_own_date():
    for group in ("camera", "sidecar", "stamp"):
        assert in_scene(COPY, trusted(group, "2004-01-01")) is None
    assert in_scene(COPY, trusted("check", "2004-01-01")) is None
    own = Assessment("check", "2004-01-01", [])
    differs = with_guess(own, in_scene(COPY, own))
    assert (differs.group, differs.suggested) == ("check", None)
    assert differs.options == ["1994-08-28", "2004-01-01"]
    fits = in_scene(COPY, Assessment("check", "1994-XX-XX", []))
    assert fits.suggested == "1994-08-28"
    narrower = in_scene(COPY, Assessment("check", "1994-08-28", []), "1994")
    assert narrower.suggested == "1994-08-28"


@pytest.mark.parametrize(
    ("copies", "suggested"),
    [
        ({"a": "1994", "b": "1994-08"}, "1994-08-XX"),
        ({"a": "1994", "b": "1996"}, None),
        ({"a": "1994", "place": "2003"}, "1994-XX-XX"),
    ],
)
def test_several_near_copies(copies, suggested):
    decisions = {key: Decision("dated", day) for key, day in copies.items()}
    found = E.scene_dates(
        dict.fromkeys([*copies, "c"], UNDATED),
        decisions,
        {"c": {key: PLACE if key == "place" else COPY for key in copies}},
        {key: key for key in copies},
    )["c"]
    assert found.suggested == suggested
    assert len(found.options) == 2


def test_a_hint_keeps_earlier_dates_and_guesses():
    own = Assessment("check", None, ["Dates disagree"], ["1990", "2004"])
    hint = Assessment("event", None, ["Same place"], ["1994-08-28"])
    found = with_guess(own, hint)
    assert (found.group, found.suggested) == ("event", None)
    assert found.options == ["1994-08-28", "1990", "2004"]
    assert found.reasons == ["Same place", "Dates disagree"]
    assert with_guess(trusted("stamp", None), hint).group == "stamp"
    assert with_guess(trusted("camera", "2009-05-10"), hint).trusted
    for group in ("check", "clock"):
        known = Assessment(group, "2009-05-10", ["Clock"], ["2008-05-10"])
        kept = with_guess(known, hint)
        assert (kept.group, kept.suggested) == (group, "2009-05-10")
        assert kept.options == ["1994-08-28", "2009-05-10", "2008-05-10"]


def test_event_scene_and_clock_together(index, monkeypatch):
    db, directory = index
    review = Review(db, directory, Path("/photos"))
    monkeypatch.setattr(
        "descan.timeline_review.clock_corrections",
        lambda *_: {"other": Assessment("clock", "2009-05-10", ["Clock"])},
    )
    review.matches = {"other": {"again": COPY}}
    review.decide({"action": "date", "ids": ["again"], "date": "1990"})
    assert review.assessments["other"].suggested == "2009-05-10"
    review.decide({"action": "date", "ids": ["a"], "date": "1994-08-28"})
    review.decide({"action": "event", "ids": ["a", "other"]})
    shown = review.assessments["other"]
    assert (shown.group, shown.suggested) == ("check", None)
    assert shown.options == ["1994-08-28", "2009-05-10", "1990-XX-XX"]
    picked = {"action": "date", "ids": ["other"], "offered": True}
    review.decide({**picked, "date": "1994-08-28"})
    assert review.decisions["other"].basis == "event"
    review.undo({})
    review.decide({"action": "date", "ids": ["a"], "date": "2009-05-11"})
    assert review.assessments["other"].suggested == "2009-05-10"


def test_bulk_accept_in_similar_leaves_photos_for_later(index):
    db, directory = index
    seen = [
        Observation("sidecar", "XMP:DateTimeOriginal", "capture", "x", "1994-08-28")
    ]
    store(db, PhotoFile(Path("/photos/a.jpg"), "s", "a", observations=seen))
    review = Review(db, directory, Path("/photos"))
    review.decide({"action": "deferred", "ids": ["a"]})
    request = {"action": "accept", "revision": 1}
    with pytest.raises(ReviewError, match="page by page"):
        review.decide({**request, "filter": {"like": "a", "state": "deferred"}})
    review.decide({**request, "filter": {"state": "deferred"}})
    assert review.decisions["a"].decided


def test_bulk_accept_leaves_guesses_alone(index):
    db, directory = index
    review = Review(db, directory, Path("/photos"))
    review.decide({"action": "date", "ids": ["a"], "date": "1994"})
    review.decide({"action": "event", "ids": ["a", "other"]})
    assert review.assessments["other"].suggested
    with pytest.raises(ReviewError, match="page by page"):
        review.decide({"action": "accept", "filter": {"group": "event"}, "revision": 2})


def test_helped_photos_are_counted_once_and_quickly():
    ids = [str(number) for number in range(20_000)]
    unknown = dict.fromkeys(ids, UNDATED)
    decisions = {key: Decision(event="e") for key in ids[:-1]}
    matches = {"0": {"1": PLACE, ids[-1]: PLACE}, "1": {"0": PLACE}, ids[-1]: {}}
    started = time.monotonic()
    helped = E.count_helped(unknown, decisions, matches)
    assert time.monotonic() - started < 3  # minutes if each looks at all others
    assert (helped["0"], helped["1"]) == (19_999, 19_998)
    assert ids[-1] not in helped


def test_photos_that_would_help_most_come_first(tmp_path):
    db = open_index(tmp_path, create=True)
    seen = Observation("image", "ExifIFD:DateTimeOriginal", "capture", "x", None)
    for name in "abcdefg":
        store(db, PhotoFile(Path(f"/photos/{name}.jpg"), "s", name))
    exact = [Observation("image", seen.tag, "capture", "2019-07-04", "2019-07-04")]
    camera = PhotoFile(Path("/photos/z.jpg"), "s", "z", has_exposure=True)
    camera.observations = exact
    store(db, camera)
    db.commit()
    review = Review(db, tmp_path, Path("/photos"))
    pairs = [("c", "d"), ("c", "e"), ("f", "z")]
    for first, second in pairs:
        for one, other in ((first, second), (second, first)):
            review.matches.setdefault(one, {})[other] = PLACE
    review._reassess()
    # Approving z would help f; z has a date, so f wouldn't help it.
    assert review.helped == {"c": 2, "d": 1, "e": 1, "z": 1}
    assert review.matching({})[:4] == ["c", "d", "e", "z"]
    assert review.matching({"sort": "date"}) == [*"abcdefg", "z"]

    review.decide({"action": "event", "ids": ["a", "b", "c"]})
    assert review.helped["c"] == 4 and review.helped["a"] == 2
    review.decide({"action": "date", "ids": ["c"], "date": "1994"})
    assert review.helped == {"z": 1}  # the others have something to go by now
    db.close()
