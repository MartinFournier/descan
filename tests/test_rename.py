import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

from descan import rename_photos as R
from descan.identity import read_photo_ids
from descan.imageio import find_input_files
from descan.timeline_plan import Decision, write_plan

needs_exiftool = pytest.mark.skipif(
    shutil.which("exiftool") is None, reason="needs exiftool"
)


def make_photo(path, *tags):
    path.write_bytes(cv2.imencode(".jpg", np.zeros((16, 16, 3), np.uint8))[1].tobytes())
    if tags:
        subprocess.run(
            ["exiftool", "-q", "-overwrite_original", *tags, str(path)], check=True
        )


def run_rename(monkeypatch, folder, *args):
    monkeypatch.setattr(sys, "argv", ["descan-rename", str(folder), "--apply", *args])
    assert R.main() == 0
    return sorted(path.name for path in folder.iterdir())


def test_clean_original_basic():
    assert R.clean_original("3x_beach_p02") == "beach"
    assert R.clean_original("house_p03_p01") == "house"  # repeated crop suffix
    assert R.clean_original("oldie_x6_2") == "oldie"  # xN marker + trailing index
    assert R.clean_original("voilier2") == "voilier"  # glued trailing number


def test_clean_original_keeps_years_and_leading_numbers():
    assert R.clean_original("noel_2001_p04") == "noel_2001"  # 4-digit year kept
    assert R.clean_original("80ans_3") == "80ans"  # leading number kept


def test_clean_original_strip_tokens():
    assert R.clean_original("nick_3x_beach_p02", ("nick",)) == "beach"
    assert R.clean_original("a_nick_b", ("nick",)) == "a_b"


def test_clean_original_empty_falls_back():
    assert R.clean_original("3x_p01") == "photo"


def test_split_applied_prefix_roundtrip():
    date, base = R.split_applied_prefix("2012-01-01__Person_seq084__beach")
    assert date == "2012-01-01"
    assert base == "beach"


def test_split_applied_prefix_none_when_not_applied():
    date, base = R.split_applied_prefix("nick_beach_p01")
    assert date is None
    assert base == "nick_beach_p01"


def test_target_sidecar_forms(tmp_path):
    image = tmp_path / "old.png"
    new_image = tmp_path / "new.png"
    full = tmp_path / "old.png.xmp"  # darktable default
    base = tmp_path / "old.xmp"
    assert R.target_sidecar(full, image, new_image).name == "new.png.xmp"
    assert R.target_sidecar(base, image, new_image).name == "new.xmp"


def test_parse_metadata_date_keeps_precision():
    assert R.parse_metadata_date("1994:08:28 10:00:00-05:00") == "1994-08-28"
    assert R.parse_metadata_date("1994:08") == "1994-08-XX"
    assert R.parse_metadata_date(1994) == "1994-XX-XX"  # exiftool emits a number
    assert R.parse_metadata_date("1994:00:00") == "1994-XX-XX"


def test_parse_metadata_date_rejects_invalid():
    for value in (None, "", "0000:00:00 00:00:00", "1994:13:01", "19940828"):
        assert R.parse_metadata_date(value) is None


def test_split_applied_prefix_partial_and_placeholder_dates():
    split = R.split_applied_prefix
    assert split("1994-XX-XX__Person_seq1000__beach") == ("1994-XX-XX", "beach")
    assert split("0000-00-00__Person_p001__beach") == (None, "beach")
    assert split("XXXX-XX-XX__Person_seq001__beach") == (None, "beach")


@needs_exiftool
def test_rename_partial_dates_sort_after_exact(tmp_path, monkeypatch):
    make_photo(tmp_path / "exact.jpg", "-DateTimeOriginal=1994:12:31 10:00:00")
    make_photo(tmp_path / "année.jpg", "-XMP-photoshop:DateCreated=1994")
    make_photo(tmp_path / "none.jpg")
    expected = [
        "1994-12-31__Person_seq001__exact.jpg",
        "1994-XX-XX__Person_seq002__année.jpg",
        "XXXX-XX-XX__Person_seq003__none.jpg",
    ]
    assert run_rename(monkeypatch, tmp_path) == expected
    assert run_rename(monkeypatch, tmp_path) == expected  # idempotent


def test_rename_fallback_replaces_legacy_placeholder(tmp_path, monkeypatch):
    make_photo(tmp_path / "0000-00-00__Person_p001__beach.jpg")
    names = run_rename(monkeypatch, tmp_path, "--fallback-date", "1994-XX-XX")
    assert names == ["1994-XX-XX__Person_seq001__beach.jpg"]


def test_rename_reports_filename_only_date(tmp_path, monkeypatch, caplog):
    caplog.set_level("INFO")
    make_photo(tmp_path / "1994-01-01__Person_seq001__beach.jpg")
    names = run_rename(monkeypatch, tmp_path)
    assert names == ["1994-01-01__Person_seq001__beach.jpg"]
    assert "1/1 image(s) had no capture date; kept the unverified" in caplog.text


def test_rename_converts_legacy_index_and_keeps_order(tmp_path, monkeypatch):
    make_photo(tmp_path / "XXXX-XX-XX__Person_p999__a.jpg")
    make_photo(tmp_path / "XXXX-XX-XX__Person_seq1000__b.jpg")
    assert run_rename(monkeypatch, tmp_path, "--start", "999") == [
        "XXXX-XX-XX__Person_seq0999__a.jpg",
        "XXXX-XX-XX__Person_seq1000__b.jpg",
    ]


def test_clean_original_leaves_nothing_for_the_next_run():
    assert R.clean_original("beach_1_3x") == "beach"


def test_fallback_date_must_exist(tmp_path, monkeypatch):
    make_photo(tmp_path / "a.jpg")
    for wrong in ("1994-13-45", "1994-13-XX", "0000-00-00", "94-01-01"):
        monkeypatch.setattr(sys, "argv", ["x", str(tmp_path), "--fallback-date", wrong])
        assert R.main() == 2
    for right in ("1994-02-28", "1994-02-XX", "1994-XX-XX", "199X-XX-XX"):
        assert R.is_filename_date(right)


def test_a_new_name_replaces_the_old_prefix(tmp_path, monkeypatch):
    make_photo(tmp_path / "beach.jpg")
    make_photo(tmp_path / "line\nbreak.jpg")
    monkeypatch.setattr(R, "read_dates", lambda *_: {})
    first = run_rename(monkeypatch, tmp_path)
    assert run_rename(monkeypatch, tmp_path) == first
    renamed = run_rename(monkeypatch, tmp_path, "--name", "Gran")
    assert renamed == [name.replace("Person", "Gran") for name in first]


def test_rename_includes_heic(tmp_path, monkeypatch):
    (tmp_path / "IMG_0001.HEIC").write_bytes(b"")
    assert find_input_files(tmp_path, False) == []  # split/trim/crop can't decode it
    assert run_rename(monkeypatch, tmp_path) == [
        "XXXX-XX-XX__Person_seq001__IMG_0001.heic"
    ]


@needs_exiftool
def test_timeline_plan_dates_order_and_reruns(tmp_path, monkeypatch, caplog):
    caplog.set_level("INFO")
    photos = tmp_path / "photos"
    photos.mkdir()
    paths = {}
    for shade, name in enumerate(["cam", "early", "late", "placed", "wrong"]):
        paths[name] = photos / f"{name}.png"
        image = np.full((16, 16, 3), shade * 40, np.uint8)
        paths[name].write_bytes(cv2.imencode(".png", image)[1].tobytes())
    for name in ("cam", "wrong"):
        subprocess.run(
            ["exiftool", "-q", "-overwrite_original"]
            + ["-DateTimeOriginal=2009:05:01 10:00:00", str(paths[name])],
            check=True,
        )
    found = read_photo_ids(list(paths.values()))
    ids = {name: found[path] for name, path in paths.items()}
    plan = tmp_path / "plan.json"
    write_plan(
        plan,
        {
            ids["late"]: Decision("dated", "1997/1998"),
            ids["early"]: Decision("dated", "1993/1996"),
            ids["placed"]: Decision(after=ids["early"]),
            ids["wrong"]: Decision("unknown"),
            ids["cam"]: Decision(after="data:elsewhere"),
            "data:elsewhere": Decision("unknown"),
        },
        {"data:elsewhere": "old/gone.png"},
    )
    expected = [
        "199X-XX-XX__Person_seq001__early.png",
        "199X-XX-XX__Person_seq003__late.png",
        "2009-05-01__Person_seq004__cam.png",
        "XXXX-XX-XX__Person_seq002__placed.png",
        "XXXX-XX-XX__Person_seq005__wrong.png",
    ]
    assert run_rename(monkeypatch, photos, "--timeline", str(plan)) == expected
    assert run_rename(monkeypatch, photos, "--timeline", str(plan)) == expected
    assert "5 of 6 plan decision(s) match" in caplog.text
    assert "not here: old/gone.png" in caplog.text
    assert "cam.png can't be placed" in caplog.text

    # A decision that is dropped later leaves its date in the name: say so.
    write_plan(plan, {ids["wrong"]: Decision("unknown")}, {})
    caplog.clear()
    run_rename(monkeypatch, photos, "--timeline", str(plan))
    assert "  199X-XX-XX__Person_seq001__early.png" in caplog.messages


@needs_exiftool
def test_approved_tags_replace_the_name(tmp_path, monkeypatch):
    photos = tmp_path / "photos"
    photos.mkdir()
    paths = [photos / f"{name}.png" for name in ("a", "b", "c")]
    for shade, path in enumerate(paths):
        image = np.full((16, 16, 3), shade * 40, np.uint8)
        path.write_bytes(cv2.imencode(".png", image)[1].tobytes())
    (photos / "a.png.xmp").write_text("<x/>")
    found = read_photo_ids(paths)
    a, b, _ = (found[path] for path in paths)
    plan = tmp_path / "plan.json"

    def rename(tags):
        write_plan(plan, {key: Decision(tag=tag) for key, tag in tags.items()}, {})
        return run_rename(monkeypatch, photos, "--timeline", str(plan))

    first = rename({a: "Zoo", b: "Été-à-Laval"})
    assert first == sorted(
        [
            "XXXX-XX-XX__Zoo_seq001__a.png",
            "XXXX-XX-XX__Zoo_seq001__a.png.xmp",
            "XXXX-XX-XX__Été-à-Laval_seq002__b.png",
            "XXXX-XX-XX__Person_seq003__c.png",
        ]
    )
    assert rename({a: "Zoo", b: "Été-à-Laval"}) == first
    # A new tag replaces the old one, and none brings back the name.
    assert rename({a: "Farm"}) == [
        "XXXX-XX-XX__Farm_seq001__a.png",
        "XXXX-XX-XX__Farm_seq001__a.png.xmp",
        "XXXX-XX-XX__Person_seq002__b.png",
        "XXXX-XX-XX__Person_seq003__c.png",
    ]


def test_photos_with_a_doubted_date_are_left_alone(tmp_path, monkeypatch, caplog):
    photos = tmp_path / "photos"
    photos.mkdir()
    paths = {}
    for shade, name in enumerate(["doubted", "next", "other"]):
        paths[name] = photos / f"{name}.png"
        image = np.full((16, 16, 3), shade * 40, np.uint8)
        paths[name].write_bytes(cv2.imencode(".png", image)[1].tobytes())
        subprocess.run(
            ["exiftool", "-q", "-overwrite_original"]
            + ["-DateTimeOriginal=2008:05:10 10:00:00", str(paths[name])],
            check=True,
        )
    (photos / "doubted.png.xmp").write_text("edits")
    found = read_photo_ids(list(paths.values()))
    ids = {name: found[path] for name, path in paths.items()}
    plan = tmp_path / "plan.json"
    decisions = {
        ids["doubted"]: Decision("doubted", tag="Trip"),
        ids["next"]: Decision(after=ids["doubted"]),
    }
    write_plan(plan, decisions, {})
    assert run_rename(monkeypatch, photos, "--timeline", str(plan)) == [
        "2008-05-10__Person_seq001__next.png",
        "2008-05-10__Person_seq002__other.png",
        "doubted.png",
        "doubted.png.xmp",
    ]
    assert "skip doubted.png (its date is in doubt" in caplog.text
    assert "next.png can't be placed: the photo it follows is skipped" in caplog.text
    assert "not here" not in caplog.text
    # Once chosen, it takes its place.
    write_plan(plan, {**decisions, ids["doubted"]: Decision("dated", "2009-05-10")}, {})
    after = run_rename(monkeypatch, photos, "--timeline", str(plan))
    assert "2009-05-10__Person_seq002__doubted.png.xmp" in after


def test_unusable_plan_renames_nothing(tmp_path, monkeypatch):
    make_photo(tmp_path / "a.jpg")
    plan = tmp_path / "plan.json"
    plan.write_text("{}")
    monkeypatch.setattr(
        sys, "argv", ["x", str(tmp_path), "--apply", "--timeline", str(plan)]
    )
    assert R.main() == 2
    assert (tmp_path / "a.jpg").exists()
