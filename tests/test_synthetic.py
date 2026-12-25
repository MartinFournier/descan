"""What review may get wrong on collections whose true dates are known."""

from collections import Counter

import pytest
from synthetic import (
    HIDDEN,
    ROOT,
    Reviewer,
    approved,
    invent,
    is_right,
    make_index,
    offers,
)

from descan.timeline_review import Review

SEEDS = range(3)


@pytest.fixture(params=SEEDS)
def collection(request, tmp_path):
    made = invent(request.param)
    db = make_index(made, tmp_path)
    yield made, Reviewer(made, Review(db, tmp_path, ROOT))
    db.close()


def test_the_same_collection_gets_the_same_offers(tmp_path):
    found = []
    for name in ("first", "second"):
        made = invent()
        db = make_index(made, tmp_path / name)
        reviewer = Reviewer(made, Review(db, tmp_path / name, ROOT))
        reviewer.approve_in_bulk()
        reviewer.date_the_first(5)
        found.append((made.truth, reviewer.review.assessments))
        db.close()
    assert found[0] == found[1]


def test_bulk_approval_is_only_wrong_where_nothing_shows_it(collection):
    made, reviewer = collection
    chosen = list(made.truth)[:5]
    reviewer.date(chosen)
    by_hand = {key: reviewer.review.decisions[key] for key in chosen}
    reviewer.approve_in_bulk()
    found = approved(made, reviewer.review)
    assert len(found[True]) > len(made.truth) / 3
    assert {made.truth[key].fault for key in found[False]} <= HIDDEN
    assert by_hand.items() <= reviewer.review.decisions.items()


def test_suggestions_are_rarely_wrong_and_weak_clues_never_suggest(collection):
    made, reviewer = collection
    reviewer.approve_in_bulk()
    reviewer.date_the_first(40)
    found = offers(made, reviewer.review)
    for group in ("name", "batch"):
        assert not any(found[group][x] for x in found[group] if "suggested" in x)
    event = found["event"]
    assert event["suggested right"] > 50
    assert event["suggested wrong"] <= event["suggested right"] * 0.1


def slow_photos(made):
    slow = [key for key, truth in made.truth.items() if truth.fault == "clock"]
    return sorted(slow, key=lambda key: made.truth[key].day)


def fix_ends(made, review, slow):
    for key in (slow[0], slow[-1]):
        day = made.truth[key].day.isoformat()
        review.decide({"action": "date", "ids": [key], "date": day})


def check_clock(made, review, slow):
    groups = Counter(review.assessments[key].group for key in slow[1:-1])
    assert groups == {"clock": len(slow) - 2}
    assert all(
        is_right(review.assessments[key].suggested, made.truth[key])
        for key in slow[1:-1]
    )


def test_a_wrong_clock_is_corrected_if_found_before_bulk_approval(collection):
    made, reviewer = collection
    slow = slow_photos(made)
    fix_ends(made, reviewer.review, slow)
    check_clock(made, reviewer.review, slow)
    reviewer.approve_in_bulk()
    faults = {made.truth[k].fault for k in approved(made, reviewer.review)[False]}
    assert "clock" not in faults


def test_a_wrong_clock_found_later_needs_the_camera_put_off(collection):
    made, reviewer = collection
    review, slow = reviewer.review, slow_photos(made)
    reviewer.approve_in_bulk()
    camera = {"camera": "Camera 0", "state": "all"}
    fix_ends(made, review, slow)
    # Nothing is offered, as every photo has a date. This is a gap, not a wish.
    assert all(review.assessments[key].group != "clock" for key in slow)
    later = {"action": "deferred", "filter": camera, "revision": review.revision}
    review.decide(later)
    fix_ends(made, review, slow)
    check_clock(made, review, slow)
