from dataclasses import replace
from datetime import date

import cv2
import numpy as np
import pytest

from descan import models
from descan import timeline_ages as A
from descan.timeline_index import open_index
from descan.timeline_life import Life, save_lives
from descan.timeline_plan import Decision, save_decisions
from descan.timeline_review import Review
from descan.timeline_scan import PhotoFile, store

TODAY = date(2026, 12, 25)
CHILD = np.array([0.95, 0.05, 0, 0, 0, 0, 0], np.float32)


@pytest.mark.parametrize(
    ("groups", "ages"),
    [
        ([0.95, 0.05, 0, 0, 0, 0, 0], (0, 9)),
        ([0.05, 0.5, 0.42, 0.03, 0, 0, 0], (10, 29)),
        ([0.3, 0.4, 0.3, 0, 0, 0, 0], (0, 29)),
        ([0, 0, 0, 0, 0, 0.3, 0.7], (50, None)),
        ([1 / 7] * 7, (0, None)),
    ],
)
def test_ages_widen_until_they_are_likely(groups, ages):
    assert A.likely_ages(np.array(groups, np.float32)) == ages


@pytest.mark.parametrize(
    ("dates", "ages", "expected"),
    [
        ("1961-05-02/", (0, 9), "1961/1971"),  # nine until May 1, 1971
        ("1931/2004", (60, None), "1991/2004"),
        ("1931/1960", (20, 49), "1951/1960"),
        ("1931/1960", (60, None), None),  # nobody looks older than they got
        ("1931/", (60, None), "1991/2026"),
        ("1790/1850", (0, 9), None),  # before photography
        ("2020/", (0, 9), "2020/2026"),
        ("2020/", (10, 19), None),  # not that old yet
        ("/2004", (0, 9), None),
        (None, (0, 9), None),
    ],
)
def test_years_follow_from_birth_and_age(dates, ages, expected):
    known = {"a": A.Assessment("undated", None, [])}
    person = Life("p", "Gran", "person", dates, followed=True)
    found = A.age_dates(person, {"a": ages}, known, {}, TODAY)
    assert [x.options for x in found.values()] == ([[expected]] if expected else [])
    assert all(x.suggested is None for x in found.values())


@pytest.fixture
def index(tmp_path):
    db = open_index(tmp_path, create=True)
    for name in "abc":
        store(db, PhotoFile(tmp_path / f"{name}.jpg", "s", name))
        vector = np.ones(128, np.float16).tobytes()
        db.execute("INSERT INTO face VALUES (?, 0, ?, ?, NULL)", (name, vector, b"p"))
    db.commit()
    save_decisions(db, {"a": Decision(person=0), "b": Decision(person=-1)})
    yield db, tmp_path
    db.close()


def test_only_the_followed_persons_faces_are_read_and_once(index, monkeypatch):
    db, folder = index
    read = []
    monkeypatch.setattr(A, "age_groups", lambda picture: read.append(1) or CHILD)
    gran = Life("g", "Gran", "person", "1931/2004")
    save_lives(db, {"g": gran})
    Review(db, folder, folder)
    assert not read  # nobody is followed
    save_lives(db, {"g": replace(gran, followed=True)})
    review = Review(db, folder, folder)
    found = review.assessments["a"]
    assert (found.group, found.suggested, found.options) == (
        "face",
        None,
        ["1931/1941"],
    )
    assert {review.assessments[key].group for key in "bc"} == {"undated"}
    Review(db, folder, folder)
    assert len(read) == 1
    offer = {"action": "date", "ids": ["a"], "date": "1931/1941", "offered": True}
    review.decide(offer)
    assert review.decisions["a"].basis == "face"


def test_ages_read_before_a_stop_are_kept(index, monkeypatch):
    db, _ = index
    calls = []

    def stop(picture):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return CHILD

    monkeypatch.setattr(A, "age_groups", stop)
    with pytest.raises(KeyboardInterrupt):
        A.read_ages(db, {"a": 0, "b": 0})
    assert A.read_ages(db, {"a": 0}) == {"a": (0, 9)}
    assert len(calls) == 2


def test_review_works_without_the_model(index, monkeypatch, caplog):
    db, folder = index

    def missing(model):
        raise models.ModelMissing("missing")

    monkeypatch.setattr(A, "model_path", missing)
    picture = cv2.imencode(".jpg", np.zeros((112, 112, 3), np.uint8))[1].tobytes()
    db.execute("UPDATE face SET picture = ?", (picture,))
    save_lives(db, {"g": Life("g", "Gran", "person", "1931/2004", followed=True)})
    review = Review(db, folder, folder)
    # What they lived through still limits it.
    assert review.assessments["a"].group == "life"
    assert "descan-fetch-models faces" in caplog.text


def test_the_real_model_reads_a_picture():
    try:
        models.model_path(models.AGES)
    except models.ModelMissing:
        pytest.skip("needs descan-fetch-models faces")
    face = np.random.default_rng(1).integers(0, 255, (112, 112, 3), np.uint8)
    groups = A.age_groups(cv2.imencode(".jpg", face)[1].tobytes())
    assert groups.shape == (7,) and abs(groups.sum() - 1) < 1e-3
