import http.client
import json
import re
import sqlite3
import threading
import time
from contextlib import closing
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
import pytest

from descan import timeline_plan as P
from descan.timeline import run_export, run_review
from descan.timeline_index import (
    INDEX_NAME,
    SCHEMA,
    adopt_index,
    default_index_directory,
    open_index,
    review_session,
)
from descan.timeline_review import Review, ReviewError, make_server
from descan.timeline_scan import Observation, PhotoFile, file_stamp, store

ROOT = Path("/photos")


def add(db, name, day=None, **details):
    seen = [Observation("image", "ExifIFD:DateTimeOriginal", "capture", day, day)]
    store(
        db,
        PhotoFile(
            ROOT / f"{name}.jpg", "s", name, observations=seen if day else [], **details
        ),
    )


@pytest.fixture
def setup(tmp_path):
    db = open_index(tmp_path, create=True, shared=True)
    add(db, "cam1", "2019-07-04", camera="Canon", has_exposure=True)
    add(db, "cam2", "2019-07-05", camera="Canon", has_exposure=True)
    add(db, "scan1")
    add(db, "scan2")
    db.commit()
    yield db, tmp_path, Review(db, tmp_path, ROOT)
    db.close()


def test_batch_accept_by_camera_leaves_the_rest_open(setup):
    db, directory, review = setup
    chosen = {"camera": "Canon", "state": "open"}
    review.decide({"action": "accept", "filter": chosen, "revision": 0})
    assert P.load_decisions(db) == {
        "cam1": P.Decision("dated", "2019-07-04", bulk=True),
        "cam2": P.Decision("dated", "2019-07-05", bulk=True),
    }
    assert review.matching({}) == ["scan1", "scan2"]
    with pytest.raises(ReviewError, match="changed"):
        review.decide({"action": "clear", "filter": {}, "revision": 0})


def test_bulk_accept_leaves_decided_and_doubtful_photos_alone(setup):
    db, directory, _ = setup
    add(db, "doubtful", "2009-05-01")
    add(db, "later", "2019-07-06", has_exposure=True)
    add(db, "placed", "2019-07-07", has_exposure=True)
    review = Review(db, directory, ROOT)
    review.decide({"action": "date", "ids": ["cam1"], "date": "2018"})
    review.decide({"action": "deferred", "ids": ["later"]})
    review.decide({"action": "place", "ids": ["placed"], "after": "cam1"})
    everything = {"state": "all"}
    review.decide({"action": "accept", "filter": everything, "revision": 3})
    assert {key: value.date for key, value in review.decisions.items()} == {
        "cam1": "2018-XX-XX",
        "cam2": "2019-07-05",
        "later": None,
        "placed": None,
    }
    doubtful = {"action": "accept", "filter": {"group": "check"}}
    with pytest.raises(ReviewError, match="page by page"):
        review.decide({**doubtful, "revision": review.revision})
    review.decide({"action": "accept", "ids": ["doubtful", "cam1"]})
    assert review.decisions["doubtful"].date == "2009-05-01"
    assert review.decisions["cam1"].date == "2018-XX-XX"


def test_a_group_is_decided_at_once_with_exceptions(tmp_path):
    db = open_index(tmp_path, create=True)
    for name in ("top", "Noel/a", "Noel/b", "Noel/c", "Noel/more/d"):
        add(db, name)
    db.commit()
    review = Review(db, tmp_path, ROOT)
    assert review.matching({"folder": "Noel"}) == ["Noel/a", "Noel/b", "Noel/c"]
    assert review._describe("top")["folder"] == ""
    review.decide({"action": "event", "ids": ["Noel/a", "top"]})
    event = review.decisions["top"].event
    assert set(review.matching({"event": event})) == {"Noel/a", "top"}

    change = {"action": "date", "date": "1994", "revision": review.revision}
    change |= {"filter": {"folder": "Noel"}, "except": ["Noel/b", "elsewhere"]}
    assert review.decide(change)["changed"] == 2
    assert {key for key, d in review.decisions.items() if d.date} == {
        "Noel/a",
        "Noel/c",
    }
    everyone = {"filter": {"folder": "Noel"}, "except": ["Noel/b"]}
    with pytest.raises(ReviewError, match="at least one"):
        review.decide({**change, **everyone, "revision": review.revision})
    db.close()


def test_folders_show_photos_whose_first_copy_is_elsewhere(tmp_path):
    db = open_index(tmp_path, create=True)
    for folder in ("Album", "Noel"):
        store(db, PhotoFile(ROOT / folder / "a.jpg", "s", "a"))
    review = Review(db, tmp_path, ROOT)
    assert review.matching({"folder": "Noel"}) == ["a"]
    assert review.matching({"folder": "Album"}) == ["a"]
    db.close()


def test_accept_covers_at_most_one_page(setup, monkeypatch):
    monkeypatch.setattr("descan.timeline_review.PAGE_SIZE", 1)
    _, _, review = setup
    with pytest.raises(ReviewError, match="one page"):
        review.decide({"action": "accept", "ids": ["cam1", "cam2"]})


def test_stale_page_changes_nothing(setup):
    _, _, review = setup
    seen = review.listing({})["revision"]
    review.decide({"action": "unknown", "ids": ["scan1"], "revision": seen})
    before = dict(review.decisions)
    for request in (
        {"action": "date", "ids": ["scan1"], "date": "1994", "revision": seen},
        {"action": "accept", "filter": {}, "revision": seen},
        {"action": "accept", "filter": {}},
    ):
        with pytest.raises(ReviewError, match="changed"):
            review.decide(request)
    with pytest.raises(ReviewError, match="changed"):
        review.undo({"revision": seen})
    assert review.decisions == before


def test_undo_goes_back_one_change_at_a_time(setup):
    db, _, review = setup
    for year in ("1991", "1992", "1993"):
        review.decide({"action": "date", "ids": ["scan1"], "date": year})
    seen = []
    for _ in range(3):
        review.undo({})
        seen.append(P.load_decisions(db).get("scan1", P.Decision()).date)
    assert seen == ["1992-XX-XX", "1991-XX-XX", None]
    with pytest.raises(ReviewError, match="Nothing"):
        review.undo({})


def test_failed_save_leaves_the_review_unchanged(setup, monkeypatch):
    _, _, review = setup
    monkeypatch.setattr("descan.timeline_review.save_decisions", fail)
    with pytest.raises(sqlite3.OperationalError):
        review.decide({"action": "unknown", "ids": ["scan1"]})
    assert (review.decisions, review.history, review.revision) == ({}, [], 0)


def test_failed_undo_can_be_tried_again(setup, monkeypatch):
    _, _, review = setup
    review.decide({"action": "unknown", "ids": ["scan1"]})
    with monkeypatch.context() as patched:
        patched.setattr("descan.timeline_review.save_decisions", fail)
        with pytest.raises(sqlite3.OperationalError):
            review.undo({})
    assert review.decisions["scan1"].status == "unknown"
    review.undo({})
    assert review.decisions["scan1"] == P.Decision()


def test_view_refuses_a_file_that_took_the_place_of_another(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    first, second = photos / "a.jpg", photos / "b.jpg"
    for path, shade in ((first, 20), (second, 200)):
        cv2.imwrite(str(path), np.full((40, 40, 3), shade, np.uint8))
    with closing(open_index(tmp_path / "index", create=True)) as db:
        for path in (first, second):
            sidecar = path.with_suffix(".xmp")
            sidecar.touch()
            stamp = file_stamp(path, sidecar)
            store(db, PhotoFile(path, stamp, path.stem))
            sidecar.write_text("edited since")
        review = Review(db, tmp_path / "index", photos)
    assert review.large("a") != review.large("b")
    first.rename(photos / "c.jpg")
    second.rename(first)
    for photo_id in ("a", "b"):
        with pytest.raises(FileNotFoundError):
            review.large(photo_id)


@pytest.mark.parametrize("typed", ["2994", "1094-08", "1994/2994", "1094/1994"])
def test_impossible_dates_are_refused(setup, typed):
    _, _, review = setup
    with pytest.raises(ReviewError, match="No photo"):
        review.decide({"action": "date", "ids": ["scan1"], "date": typed})
    this_year = str(date.today().year)
    review.decide({"action": "date", "ids": ["scan1"], "date": this_year})


def test_review_command_holds_the_lock(setup, monkeypatch):
    _, directory, _ = setup

    def serve(server):
        with pytest.raises(ValueError, match="already open"), review_session(directory):
            pass
        raise KeyboardInterrupt

    monkeypatch.setattr("http.server.ThreadingHTTPServer.serve_forever", serve)
    assert run_review(ROOT, directory, 0, False) == 0
    with review_session(directory):
        pass


def test_moved_folder_never_replaces_decisions(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    old, new = tmp_path / "old", tmp_path / "new"
    for folder in (old, new):
        db = open_index(default_index_directory(folder), create=True)
        db.close()
    db = open_index(default_index_directory(new))
    add(db, "a")
    P.save_decisions(db, {"a": P.Decision("unknown")})
    with pytest.raises(ValueError, match="with decisions"):
        adopt_index(old, new)
    P.save_decisions(db, {"a": P.Decision()})
    db.close()
    adopt_index(old, new)
    assert not default_index_directory(old).exists()


def test_only_one_review_at_a_time(tmp_path):
    with (
        review_session(tmp_path),
        pytest.raises(ValueError, match="already open"),
        review_session(tmp_path),
    ):
        pass
    with review_session(tmp_path):
        pass


def test_search_finds_accents_however_they_are_stored(setup):
    db, directory, _ = setup
    add(db, "e\u0301te\u0301")
    assert len(Review(db, directory, ROOT).matching({"q": "\u00c9T\u00c9"})) == 1


def test_export_without_decisions_keeps_the_old_plan(setup):
    db, directory, review = setup
    plan = directory / "plan.json"
    plan.write_text("earlier")
    review.decide({"action": "deferred", "ids": ["scan1"]})
    with pytest.raises(ValueError, match="no decisions"):
        run_export(ROOT, directory, None)
    assert plan.read_text() == "earlier"
    review.decide({"action": "unknown", "ids": ["scan1"]})
    assert run_export(ROOT, directory, None) == 0
    assert P.read_plan(plan)[0] == {"scan1": P.Decision("unknown")}


def test_export_never_replaces_other_files(setup, tmp_path):
    _, directory, review = setup
    review.decide({"action": "unknown", "ids": ["scan1"]})
    photos = tmp_path / "photos"
    photos.mkdir()
    with pytest.raises(ValueError, match="inside the photo folder"):
        run_export(photos, directory, photos / "plan.json")
    for content in (b"\xff\xd8\xff", b"{}", b"[" * 200_000):
        (tmp_path / "other").write_bytes(content)
        with pytest.raises(ValueError, match="isn't a plan"):
            run_export(photos, directory, tmp_path / "other")
        assert (tmp_path / "other").read_bytes() == content
    for _ in range(2):  # a plan may be written again
        assert run_export(photos, directory, tmp_path / "mine.json") == 0


def test_ranges_undo_and_reopen(setup):
    db, directory, review = setup
    review.decide({"action": "date", "ids": ["scan1", "scan2"], "date": "1993/1996"})
    review.decide({"action": "unknown", "ids": ["scan1"]})
    review.undo({})
    reopened = Review(db, directory, ROOT)
    assert reopened.decisions["scan1"] == P.Decision("dated", "1993/1996")
    with pytest.raises(ReviewError, match="1994"):
        review.decide({"action": "date", "ids": ["scan1"], "date": "summer"})


def test_placement_keeps_date_and_rejects_loops(setup):
    _, _, review = setup
    review.decide({"action": "date", "ids": ["scan1"], "date": "1994"})
    review.decide({"action": "place", "ids": ["scan1"], "after": "cam1"})
    assert review.decisions["scan1"] == P.Decision("dated", "1994-XX-XX", "cam1")
    with pytest.raises(ReviewError, match="itself"):
        review.decide({"action": "place", "ids": ["cam1"], "after": "scan1"})


def test_decisions_survive_rescan_and_missing_files(setup):
    db, directory, review = setup
    review.decide({"action": "date", "ids": ["scan1"], "date": "1994"})
    db.execute("DELETE FROM file WHERE photo_id = 'scan1'")
    db.commit()
    add(db, "scan1")
    assert Review(db, directory, ROOT).decisions["scan1"].date == "1994-XX-XX"


def test_place_orders_followers_after_their_anchor():
    after = {"a": "c", "b": "a", "x": "missing"}
    assert P.place("abcdx", after) == ["c", "a", "b", "d", "x"]


def test_plan_is_deterministic_and_round_trips(tmp_path):
    decisions = {
        "b": P.Decision("unknown", None, "a"),
        "a": P.Decision("dated", "1993/1996"),
        "later": P.Decision("deferred"),
    }
    first, second = tmp_path / "1.json", tmp_path / "2.json"
    assert P.write_plan(first, decisions, {"a": "été.jpg"}) == 2
    P.write_plan(second, dict(reversed(decisions.items())), {"a": "été.jpg"})
    assert first.read_bytes() == second.read_bytes()
    plan, names = P.read_plan(first)
    assert plan == {"a": decisions["a"], "b": decisions["b"]}
    assert names == {"a": "été.jpg"}


@pytest.mark.parametrize(
    "photos",
    [
        [{"id": "a", "status": "dated", "date": "1994-13"}],
        [{"id": "a", "status": "unknown"}, {"id": "a", "status": "unknown"}],
        [{"id": "a", "after": "b"}, {"id": "b", "after": "a"}],
        [{"status": "unknown"}],
        [{"id": "a", "after": ["b"]}],
        [{"id": "a", "after": 5}],
        [{"id": "a", "staus": "unknown"}],
        [{"id": "a", "status": "unknown", "Date": "1994"}],
        ["a"],
        [{"id": "a", "file": "a.jpg"}],
        [{"id": "a", "status": "dated", "date": "2994"}],
        [{"id": "a", "status": "dated", "date": "1994/2994"}],
        {},
        "",
    ],
)
def test_bad_plans_are_refused(tmp_path, photos):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"version": 1, "photos": photos}))
    with pytest.raises(ValueError):
        P.read_plan(path)


@pytest.mark.parametrize(
    "content",
    [
        '{"version": 1, "photos": [{"id": "a", "status": "unknown", "id": "b"}]}',
        '{"version": 1, "photos": [], "photos": []}',
        '{"version": 1, "photos": [], "extra": 1}',
        '{"version": 2, "photos": []}',
        '{"version": 1, "photos": ' + "[" * 200_000,
        "[]",
    ],
)
def test_malformed_plan_files_are_refused(tmp_path, content):
    path = tmp_path / "plan.json"
    path.write_text(content)
    with pytest.raises(ValueError):
        P.read_plan(path)


def test_version_1_index_is_upgraded(tmp_path):
    db = sqlite3.connect(tmp_path / INDEX_NAME)
    db.executescript(f"{SCHEMA} PRAGMA user_version = 1;")
    db.close()
    db = open_index(tmp_path)
    assert P.load_decisions(db) == {}
    P.save_decisions(db, {"a": P.Decision("dated", "1994-08-28", event="e")})
    assert P.load_decisions(db)["a"].event == "e"
    db.close()


def fail(*_):
    raise sqlite3.OperationalError("disk full")


def test_changes_are_made_one_at_a_time(setup, monkeypatch):
    _, _, review = setup
    busy = threading.Lock()
    overlaps = []

    def slow(*_):
        overlaps.append(not busy.acquire(blocking=False))
        time.sleep(0.05)
        if not overlaps[-1]:
            busy.release()

    monkeypatch.setattr("descan.timeline_review.save_decisions", slow)
    workers = [
        threading.Thread(
            target=review.decide, args=[{"action": "unknown", "ids": [photo]}]
        )
        for photo in ("scan1", "scan2", "cam1")
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert overlaps == [False] * 3


def test_server_needs_the_secret_and_a_local_host(setup, monkeypatch):
    db, _, review = setup
    server, address = make_server(review)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    parts = urlsplit(address)
    policies: list[str] = []

    def ask(method, path, body=None, **headers):
        connection = http.client.HTTPConnection(parts.netloc, timeout=5)
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        policies.append(response.headers["Content-Security-Policy"])
        result = response.status, response.read()
        connection.close()
        return result

    try:
        assert server.server_address[0] == "127.0.0.1"
        status, html = ask("GET", parts.path)
        nonces = set(re.findall(r'nonce="([^"]+)"', html.decode()))
        assert status == 200
        assert len(nonces) == 1
        assert f"script-src 'nonce-{nonces.pop()}'" in policies[-1]
        assert ask("GET", "/")[0] == 404
        assert ask("GET", "/wrong/api/photos")[0] == 404
        photos = f"{parts.path}api/photos"
        assert ask("GET", photos, Host="evil.example")[0] == 404
        assert json.loads(ask("GET", photos)[1])["total"] == 4
        assert ask("GET", f"{parts.path}thumb/..%2F..%2Findex.sqlite")[0] == 404

        body = json.dumps({"action": "unknown", "ids": ["scan1"]})
        decide = f"{parts.path}api/decide"
        assert ask("POST", decide, body, **{"Content-Type": "text/plain"})[0] == 400
        assert P.load_decisions(db) == {}
        json_type = {"Content-Type": "application/json"}
        assert ask("POST", decide, "[" * 200_000, **json_type)[0] == 400
        assert ask("POST", decide, body, **json_type)[0] == 200
        assert P.load_decisions(db)["scan1"].status == "unknown"
        assert ask("GET", photos)[0] == 200
        assert "default-src 'none'" in policies[-1]
        # A failed save is reported, not swallowed.
        with monkeypatch.context() as patched:
            patched.setattr("descan.timeline_review.save_decisions", fail)
            status, answer = ask("POST", decide, body.replace("1", "2"), **json_type)
        assert (status, "disk full" in answer.decode()) == (500, True)
        stale = json.dumps({"action": "clear", "ids": ["scan1"], "revision": 0})
        status, answer = ask("POST", decide, stale, **json_type)
        assert (status, json.loads(answer)["stale"]) == (409, True)
    finally:
        server.shutdown()
        server.server_close()


def test_printed_dates_offer_options_and_limit_batches(setup, monkeypatch):
    db, directory, _ = setup
    rows = [("scan1", '["1994-03-04", "1994-04-03"]'), ("scan2", '["1994-08-28"]')]
    for photo_id, dates in rows:
        db.execute("INSERT INTO stamp VALUES (?, 1, 'text', 0.9, ?)", (photo_id, dates))
    review = Review(db, directory, ROOT)
    shown = {photo["id"]: photo for photo in review.listing({})["photos"]}
    assert shown["scan1"]["options"] == ["1994-03-04", "1994-04-03"]
    assert shown["scan1"]["suggested"] is None
    assert shown["scan2"]["suggested"] == "1994-08-28"
    monkeypatch.setattr("descan.timeline_review.PAGE_SIZE", 1)
    chosen = {"group": "stamp"}
    with pytest.raises(ReviewError, match="page by page"):
        review.decide({"action": "accept", "filter": chosen, "revision": 0})


def test_inferred_stamp_requires_explicit_choice_and_choice_is_evidence(setup):
    db, directory, _ = setup
    db.execute(
        "INSERT INTO stamp VALUES (?, ?, ?, ?, ?)",
        (
            "scan1",
            2,
            "02 4 2",
            0.9,
            '["2002-04-02"]',
        ),
    )
    review = Review(db, directory, ROOT)
    shown = {photo["id"]: photo for photo in review.listing({})["photos"]}
    assert shown["scan1"]["options"] == ["2002-04-02"]
    assert shown["scan1"]["suggested"] is None
    with pytest.raises(ReviewError, match="no usable suggestion"):
        review.decide({"action": "accept", "ids": ["scan1"], "revision": 0})
    review.decide(
        {
            "action": "date",
            "ids": ["scan1"],
            "date": "2002-04-02",
            "offered": True,
            "revision": 0,
        }
    )
    chosen = P.load_decisions(db)["scan1"]
    assert (chosen.date, chosen.basis) == ("2002-04-02", None)
