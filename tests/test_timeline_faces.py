from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pytest

from descan import timeline_faces as F
from descan.timeline import run_faces
from descan.timeline_evidence import Assessment
from descan.timeline_index import open_index, review_session
from descan.timeline_plan import ABSENT, Decision, load_decisions, save_decisions
from descan.timeline_review import Review, ReviewError
from descan.timeline_scan import PhotoFile, store

TODAY = date(2026, 12, 25)


def direction(degrees):
    """Unit vector; the likeness of two is the cosine of their angle."""
    turn = np.radians(degrees)
    vector = np.zeros(128, np.float32)
    vector[:2] = np.cos(turn), np.sin(turn)
    return vector


@pytest.fixture
def index(tmp_path, monkeypatch):
    # Angle of each face: "a", "b" and "c" are alike, the second face in "b" isn't.
    angles = {"a": [0], "b": [90, 20], "c": [30], "d": [100], "none": []}
    db = open_index(tmp_path / "index", create=True, shared=True)
    for name in angles:
        path = tmp_path / f"{name}.png"
        cv2.imwrite(str(path), np.full((8, 8, 3), len(name), np.uint8))
        store(db, PhotoFile(path, "s", name))
    store(db, PhotoFile(tmp_path / "missing.png", "s", "missing"))
    db.commit()
    found = iter(angles.values())
    monkeypatch.setattr(
        F,
        "ThreadPoolExecutor",
        lambda max_workers: Serial(),
    )
    monkeypatch.setattr(
        F,
        "find_faces",
        lambda image, model: [F.Face(direction(d), b"jpeg") for d in next(found)],
    )
    yield db, tmp_path
    db.close()


class Serial:
    """Reads photos in path order, so each gets its own faces."""

    def map(self, work, items):
        return map(work, items)

    def shutdown(self, cancel_futures):
        pass


def test_reading_resumes_and_reports_unreadable_photos(index):
    db, _ = index
    counts = F.read_faces(db, Path("model"))
    assert counts == {"read": 5, "unreadable": 1, "faces": 5, "photos": 4}
    assert F.read_faces(db, Path("model"))["read"] == 0
    assert F.face_picture(db, "b", 1) == b"jpeg"
    assert F.face_picture(db, "none", 0) is None


def test_review_follows_one_person(index):
    db, folder = index
    F.read_faces(db, Path("model"))
    review = Review(db, folder / "index", folder)
    maybe = {"person": "maybe", "state": "all"}
    assert review.matching(maybe) == []
    with pytest.raises(ReviewError, match="Open a photo"):
        review.decide({"action": "person", "ids": ["b"]})
    with pytest.raises(ReviewError):
        review.decide({"action": "person", "ids": ["a"], "face": 7})

    review.decide({"action": "person", "ids": ["a"], "face": 0})
    assert review.matching(maybe) == ["b", "c"]
    assert review.listing(maybe)["photos"][0]["proposed"] == 1
    review.decide({"action": "person", "ids": ["b"]})
    assert review.decisions["b"].person == 1
    review.decide({"action": "absent", "ids": ["c"]})
    assert review.matching(maybe) == []
    assert review.matching({"person": "yes", "state": "all"}) == ["a", "b"]
    assert review._state("a") == "open"
    review.undo({})
    assert review.matching(maybe) == ["c"]


def test_an_offered_range_is_shown_but_never_taken_in_bulk(index, monkeypatch):
    db, folder = index
    monkeypatch.setattr(F, "MIN_DATED", 1)
    F.read_faces(db, Path("model"))
    review = Review(db, folder / "index", folder)
    review.decide({"action": "person", "ids": ["a"], "face": 0})
    review.decide({"action": "person", "ids": ["b"], "face": 1})
    review.decide({"action": "date", "ids": ["a"], "date": "1990"})
    assert review.assessments["b"].group == "face"
    with pytest.raises(ReviewError):
        review.decide({"action": "accept", "ids": ["b"]})
    offered = review.assessments["b"].options[0]
    review.decide({"action": "date", "ids": ["b"], "date": offered, "offered": True})
    assert review.decisions["b"].basis == "face"


def test_a_photo_that_breaks_the_detector_is_reported(index, monkeypatch):
    db, _ = index

    def fail(*_):
        raise cv2.error("bad size")

    monkeypatch.setattr(F, "find_faces", fail)
    assert F.read_faces(db, Path("model"))["unreadable"] == 6


@pytest.mark.parametrize(("degrees", "kept"), [(25, 0), (27, None)])
def test_only_nearly_the_same_face_stays_confirmed(index, monkeypatch, degrees, kept):
    db, _ = index  # cos 25.8 degrees is SAME_FACE
    F.read_faces(db, Path("model"))
    save_decisions(db, {"a": Decision(person=0)})
    monkeypatch.setattr(F, "READER", F.READER + 1)
    again = [F.Face(direction(degrees), b"new")]
    monkeypatch.setattr(F, "find_faces", lambda *_: again)
    F.read_faces(db, Path("model"))
    assert load_decisions(db).get("a", Decision()).person == kept


def test_a_copy_is_read_when_the_first_is_gone(index):
    db, folder = index
    store(db, PhotoFile(folder / "zz.png", "s", "missing"))
    cv2.imwrite(str(folder / "zz.png"), np.zeros((8, 8, 3), np.uint8))
    db.execute("INSERT INTO face_reading SELECT id, 1 FROM photo WHERE id != 'missing'")
    assert F.read_faces(db, Path("model"))["read"] == 1


def test_faces_are_not_read_during_a_review(index, monkeypatch, tmp_path):
    db, folder = index
    monkeypatch.setattr("descan.models.require", lambda *_: (Path("model"),))
    with (
        review_session(folder / "index"),
        pytest.raises(ValueError, match="already open"),
    ):
        run_faces(folder / "index")
    assert run_faces(folder / "index") == 0


def test_faces_are_confirmed_one_page_at_a_time(index, monkeypatch):
    db, folder = index
    F.read_faces(db, Path("model"))
    review = Review(db, folder / "index", folder)
    review.decide({"action": "person", "ids": ["a"], "face": 0})
    monkeypatch.setattr("descan.timeline_review.PAGE_SIZE", 1)
    with pytest.raises(ReviewError, match="one page"):
        review.decide({"action": "person", "ids": ["b", "c"]})


def test_faces_are_numbered_from_the_largest(monkeypatch):
    class Detector:
        def setInputSize(self, size):
            pass

        def detect(self, image):
            sizes = (40, 90, 10, 60)  # one is too small
            return 1, np.array([[0, 0, size, size] for size in sizes], np.float32)

    class Recognizer:
        def alignCrop(self, image, box):
            return np.full((8, 8, 3), box[2], np.uint8)

        def feature(self, aligned):
            return np.array([[aligned[0, 0, 0], 1]], np.float32)

    monkeypatch.setattr(F, "_load_tools", lambda _: (Detector(), Recognizer()))
    found = F.find_faces(np.zeros((100, 100, 3), np.uint8), Path("model"))
    assert [round(f.vector[0] / f.vector[1]) for f in found] == [90, 60, 40]


def test_confirmed_faces_follow_a_new_reading(index, monkeypatch, caplog):
    db, _ = index
    F.read_faces(db, Path("model"))
    confirmed = {"a": Decision(person=0), "b": Decision(person=1)}
    save_decisions(db, {**confirmed, "c": Decision(person=ABSENT)})
    # The next version finds the faces of "b" in another order, and none in "a".
    found = iter([[], [20, 90], [30], [100], []])
    monkeypatch.setattr(F, "READER", F.READER + 1)
    monkeypatch.setattr(
        F,
        "find_faces",
        lambda image, model: [F.Face(direction(d), b"new") for d in next(found)],
    )
    F.read_faces(db, Path("model"))
    now = {key: value.person for key, value in load_decisions(db).items()}
    assert now == {"a": None, "b": 0, "c": ABSENT}
    assert "a.png: the face you confirmed" in caplog.text
    assert "b.png" not in caplog.text


def faces(**angles):
    return F.Faces(
        [(name, 0) for name in angles],
        np.stack([direction(angle) for angle in angles.values()]),
    )


def test_years_come_from_the_closest_approved_photos(monkeypatch):
    monkeypatch.setattr(F, "MIN_DATED", 3)
    known = faces(a=0, b=10, c=80, d=5, e=5)
    decisions = {
        "a": Decision("dated", "1990-05-01", person=0),
        "b": Decision("dated", "1992", person=0),
        "c": Decision("dated", "2015", person=0),
        "d": Decision(person=0),
        "e": Decision(person=ABSENT),
    }
    found = {key: Assessment("undated", None, []) for key in known.chosen(decisions)}
    result = F.face_suggestions(found, decisions, known, TODAY)
    assert list(result) == ["d"]
    assert result["d"].suggested is None
    assert result["d"].options == ["1987/1995"]

    for useless in (
        Decision("dated", "1950/2015", person=0),  # too wide to help
        Decision("dated", "1990/1993", basis="face", person=0),  # a guess itself
        Decision("dated", "2096", person=0),
    ):
        decisions["c"] = useless
        assert F.face_suggestions(found, decisions, known, TODAY) == {}


def follow(count, own=None, angle=0):
    """What a photo is offered with this many dated ones."""
    angles = {f"p{number}": number for number in range(count)}
    known = faces(**angles, own=angle)
    decisions = {key: Decision("dated", "1990", person=0) for key in angles}
    decisions["own"] = Decision(person=0)
    evidence = {"own": own or Assessment("undated", None, [])}
    return F.face_suggestions(evidence, decisions, known, TODAY)


def test_years_need_enough_dated_photos_and_no_better_date():
    assert follow(7) == {}
    assert follow(8)["own"].options == ["1987/1993"]
    assert follow(8, angle=90) == {}  # looks like none of them
    assert "own" in follow(8, Assessment("check", "2009-05-01", []))
    for group in ("camera", "sidecar", "stamp", "check"):
        good = Assessment(group, "2009-05-01", [], trusted=True)
        assert follow(8, good) == {}


def test_years_never_reach_past_today(monkeypatch):
    monkeypatch.setattr(F, "MIN_DATED", 3)
    known = faces(a=0, b=1, c=2, d=3)
    decisions = {key: Decision("dated", "2026", person=0) for key in "abc"}
    decisions["d"] = Decision(person=0)
    found = {"d": Assessment("undated", None, [])}
    result = F.face_suggestions(found, decisions, known, TODAY)
    assert result["d"].options == ["2023/2026"]
