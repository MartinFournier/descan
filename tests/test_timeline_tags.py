import json
from datetime import date
from pathlib import Path

import pytest

from descan import timeline_plan as P
from descan import timeline_tags as T
from descan.rename_photos import split_applied_prefix, tie_key
from descan.timeline_index import open_index
from descan.timeline_life import Life
from descan.timeline_review import Review, ReviewError
from descan.timeline_scan import PhotoFile, store

ROOT = Path("/photos")
TODAY = date(2026, 1, 1)


@pytest.mark.parametrize(
    ("text", "tag"),
    [
        ("House in Laval", "House-in-Laval"),
        ("Noël & Pâques", "Noël-Pâques"),
        ("../a/b\\c:d", "a-b-c-d"),
        ("x_seq012__y", "x-seq012-y"),
        ("l'été", "l'été"),
        ("' - . /", ""),
        (
            "one two three four five six seven eight nine",
            "one-two-three-four-five-six-seven-eight",
        ),
        ("a" * 60, "a" * 40),
    ],
)
def test_tags_are_safe_in_file_names(text, tag):
    assert P.clean_tag(text) == tag
    assert P.clean_tag(tag) == tag
    if tag:
        name = f"1994-08-XX__{tag}_seq012__beach"
        assert split_applied_prefix(name) == ("1994-08-XX", "beach")


@pytest.mark.parametrize(
    ("folder", "tag"),
    [
        ("Noël 1994", "Noël"),
        ("été 89", "été"),
        ("1994-08 Laval", "Laval"),
        ("Laval, 28 août 1994", "Laval"),
        ("Vacances du 15 au 20 juillet 1994", "Vacances"),
        ("Juillet 1994 à Laval", "Laval"),
        ("'94 Chalet", "Chalet"),
        ("Années 80", None),
        ("1994/08", None),
        ("août", None),
        ("Noël/1994", "Noël"),
        ("Laval/100CANON", "Laval"),
        ("Laval/Scans 2", "Laval"),
        ("Grade 3", "Grade-3"),
        ("", None),
    ],
)
def test_folders_give_their_name_without_the_date(folder, tag):
    assert next((tag for tag, _ in T.folder_tags(folder)), None) == tag


def test_the_shortest_life_event_comes_first_and_folders_last():
    house = Life("h", "House in Laval", "event", "1988/1996")
    trip = Life("t", "Trip", "event", "1994-07")
    undated = Life("u", "A place", "event")

    def suggest(lives, event=None):
        return T.suggest_tag(lives, event, ["Noël 1994"], TODAY, set())

    assert suggest([undated, house, trip], "Named").tag == "Trip"
    assert suggest([undated, house]).tag == "House-in-Laval"
    assert suggest([undated]).tag == "A-place"
    assert suggest([], "Named").tag == "Named"
    offer = suggest([])
    assert (offer.tag, offer.sure) == ("Noël", False)
    assert "may be wrong" in offer.why


def test_people_are_only_suggested_on_request():
    gran = Life("g", "Jeanne Tremblay", "person", "1931/2004")
    party = Life("p", "Jeanne's 60th", "event")
    folders = ["Fête de JEANNE 1994"]
    names = T.words(gran.name)
    assert T.suggest_tag([gran, party], "For-Jeanne", folders, TODAY, names) is None
    assert T.suggest_tag([gran], None, folders, TODAY, None).tag == "Jeanne-Tremblay"
    assert T.suggest_tag([], None, folders, TODAY, None).tag == "Fête-de-JEANNE"


def test_order_of_an_earlier_run_survives_new_tags():
    names = [
        "1994-08-28__Zoo_seq999__b.jpg",
        "1994-08-28__Beach_seq1000__a.jpg",
        "1994-08-28__Person_p1001__c.jpg",
    ]
    assert sorted(set(names), key=lambda name: tie_key(Path(name))) == names


@pytest.fixture
def review(tmp_path):
    db = open_index(tmp_path, create=True)
    for name in ("Noel 1994/a", "Noel 1994/b", "Noel 1994/c", "d", "e"):
        store(db, PhotoFile(ROOT / f"{name}.jpg", "s", name[-1]))
    db.commit()
    yield Review(db, tmp_path, ROOT)
    db.close()


def tag_of(review, photo_id):
    return review.decisions.get(photo_id, P.Decision()).tag


def test_a_tag_named_once_is_suggested_for_the_whole_event(review):
    review.decide({"action": "event", "ids": ["a", "d", "e"]})
    assert review._describe("d")["tagOffer"] is None
    review.decide({"action": "tag", "ids": ["d"], "tag": "Chalet 1994!"})
    assert tag_of(review, "d") == "Chalet-1994"
    assert review._describe("e")["tagOffer"]["tag"] == "Chalet-1994"
    assert set(review.matching({"tagged": "maybe"})) == set("abce")
    assert review.matching({"tag": "Chalet-1994"}) == ["d"]
    assert review.listing({})["tags"] == ["Chalet-1994"]

    # Folder names have to be seen first.
    request = {"action": "accepttag", "filter": {}, "revision": review.revision}
    assert review.decide(request)["changed"] == 2
    assert [tag_of(review, key) for key in "abe"] == [
        "Chalet-1994",
        None,
        "Chalet-1994",
    ]
    with pytest.raises(ReviewError, match="page by page"):
        review.decide({**request, "revision": review.revision})
    review.decide({"action": "accepttag", "ids": ["a", "b"]})
    assert (tag_of(review, "a"), tag_of(review, "b")) == ("Chalet-1994", "Noel")

    review.undo({})
    assert tag_of(review, "b") is None
    review.decide({"action": "untag", "ids": ["d"]})
    assert tag_of(review, "d") is None


def test_a_tag_is_not_a_decision_on_the_date(review):
    review.decide({"action": "tag", "ids": ["d"], "tag": "Chalet"})
    assert "d" in review.matching({})
    review.decide({"action": "date", "ids": ["d"], "date": "1994"})
    assert review.decisions["d"] == P.Decision("dated", "1994-XX-XX", tag="Chalet")
    assert P.load_decisions(review.db) == review.decisions
    for wrong in ("", "///", None):
        with pytest.raises(ReviewError):
            review.decide({"action": "tag", "ids": ["d"], "tag": wrong or ""})


def test_described_people_hold_back_folder_names(tmp_path):
    db = open_index(tmp_path, create=True)
    store(db, PhotoFile(ROOT / "Fête de Jeanne" / "a.jpg", "s", "a"))
    person = {"kind": "person", "name": "Jeanne", "dates": "", "where": ""}
    for on, expected in ((False, None), (True, "Fête-de-Jeanne")):
        review = Review(db, tmp_path, ROOT, on)
        if not on:
            assert review._describe("a")["tagOffer"]["tag"] == "Fête-de-Jeanne"
            review.change_life(person)
        assert (review._describe("a")["tagOffer"] or {}).get("tag") == expected
    db.close()


def test_plans_carry_tags(tmp_path):
    path = tmp_path / "plan.json"
    decisions = {"a": P.Decision(tag="Noël"), "b": P.Decision("unknown", tag="Zoo")}
    assert P.write_plan(path, decisions, {}) == 2
    assert P.read_plan(path)[0] == decisions
    for wrong in ("a/b", "..", "a_seq1__b", "House in Laval", "a" * 41):
        entry = {"id": "a", "tag": wrong}
        path.write_text(json.dumps({"version": 1, "photos": [entry]}))
        with pytest.raises(ValueError, match="can't be used"):
            P.read_plan(path)
