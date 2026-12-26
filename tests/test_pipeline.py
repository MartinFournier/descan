"""Every command in turn, on invented scans whose dates are known."""

import hashlib
import json
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest

from descan import cli
from descan.imageio import read_image
from descan.models import ModelMissing, require
from descan.orient import rotate_right_angle
from descan.timeline_index import open_index
from descan.timeline_review import Review

SHORT, LONG = 480, 720
# Print: date on it, quarter turns it was laid down with, and its true date.
PRINTS = {
    "beach": ("95  7 14", 0, "1995-07-14"),
    "party": ("AUG 28 '94", 3, "1994-08-28"),
    "garden": ("92 12 25", 2, "1992-12-25"),
    "lake": (None, 1, "1993-06-XX"),
    "house": (None, 0, "1993/1996"),
    "dog": ("89 10 21", 1, "1989-10-21"),
    "snow": (None, 0, None),
    "train": (None, 2, "1991-XX-XX"),
}
CAMERA = {"walk": "2008-05-10", "cake": "2009-02-03"}


def picture(name):
    """A landscape photo, the right way up."""
    seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    blocks = rng.integers(30, 150, (5, 8, 3), np.uint8)
    image = cv2.resize(blocks, (LONG, SHORT), interpolation=cv2.INTER_CUBIC)
    image = np.clip(image + rng.normal(0, 6, image.shape), 0, 255).astype(np.uint8)
    text = PRINTS[name][0] if name in PRINTS else None
    if text:
        at = (LONG - 260, SHORT - 45)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(image, text, at, font, 1, (60, 150, 255), 3, cv2.LINE_AA)
    return image


def lay(path, names):
    """A scan of four prints with pale borders, well apart."""
    scan = np.full((1860, 1870, 3), 246, np.uint8)
    for name, corner in zip(
        names, ((60, 60), (60, 980), (1060, 60), (1060, 980)), strict=True
    ):
        x, y = corner
        photo = rotate_right_angle(picture(name), PRINTS[name][1])
        print_ = cv2.copyMakeBorder(
            photo, *[12] * 4, cv2.BORDER_CONSTANT, value=[236] * 3
        )
        height, width = print_.shape[:2]
        scan[y : y + height, x : x + width] = print_
    path.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(path), scan)


def recognise(path):
    """Which print a crop shows, whole, and the turns it still needs."""
    crop = read_image(path)
    for name in PRINTS:
        whole = picture(name)
        for turns in range(4):
            turned = rotate_right_angle(crop, turns)
            match = cv2.matchTemplate(turned, whole[200:232, 300:332], cv2.TM_SQDIFF)
            x, y = cv2.minMaxLoc(match)[2]
            x, y = x - 300, y - 200
            if min(x, y) >= 0 and np.array_equal(
                turned[y : y + SHORT, x : x + LONG], whole
            ):
                return name, turns
    raise AssertionError(f"{path.name} isn't one whole photo")


def dates_in(folder):
    """What the sidecars say, by picture."""
    paths = sorted(folder.glob("*.xmp"))
    command = ["exiftool", "-json", "-XMP-exif:DateTimeOriginal", *map(str, paths)]
    found = json.loads(subprocess.run(command, capture_output=True).stdout)
    return {
        item["SourceFile"].rpartition("/")[2][: -len(".xmp")]: str(
            item["DateTimeOriginal"]
        )
        for item in found
    }


@pytest.fixture
def descan(monkeypatch):
    def run(command, *args):
        monkeypatch.setattr(sys, "argv", ["descan", *map(str, (command, *args))])
        return cli.main()

    return run


def press(monkeypatch, keys):
    pressed = iter(keys)
    monkeypatch.setattr(cv2, "waitKey", lambda ms: -1 if ms else ord(next(pressed)))
    for name in ("namedWindow", "imshow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *_: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *_: 1)


@pytest.mark.skipif(not shutil.which("exiftool"), reason="needs exiftool")
def test_from_scans_to_dated_photos_and_back(tmp_path, monkeypatch, descan, caplog):
    try:
        require("stamps")
    except ModelMissing as error:
        pytest.skip(str(error))
    caplog.set_level("INFO")
    scans, photos, index = (tmp_path / name for name in ("scans", "photos", "index"))
    names = list(PRINTS)
    lay(scans / "roll1.png", names[:4])
    lay(scans / "roll2.png", names[4:])
    originals = {path: path.read_bytes() for path in scans.iterdir()}

    # Split, then turn what the printed dates don't.
    assert descan("split", scans, photos) == 0
    crops = sorted(photos.iterdir())
    shown = dict(recognise(path) for path in crops)
    assert shown == {name: -turns % 4 for name, (_, turns, _) in PRINTS.items()}
    keys = "".join(
        str(number) * turns
        for number, path in enumerate(crops, start=1)
        for name, turns in [recognise(path)]
        if not PRINTS[name][0]
    )
    press(monkeypatch, keys + "\r")
    assert descan("turn", photos) == 0
    assert all(recognise(path)[1] == 0 for path in crops)

    for name, day in CAMERA.items():
        path = photos / f"{name}.jpg"
        cv2.imwrite(str(path), picture(name))
        stamp = f"-DateTimeOriginal={day.replace('-', ':')} 10:00:00"
        exif = ["-Model=Canon", "-ExposureTime=1/60", stamp]
        subprocess.run(
            ["exiftool", "-q", "-overwrite_original", *exif, str(path)], check=True
        )

    def pixels():
        return sorted(
            hashlib.sha256(path.read_bytes()).hexdigest()
            for path in photos.iterdir()
            if path.suffix != ".xmp"
        )

    before = pixels()

    def timeline(command, *args):
        return descan("timeline", command, photos, *args, "--index", index)

    # Find dates, then decide as a person would.
    assert timeline("scan") == 0
    assert timeline("link", scans) == 0
    assert timeline("stamps") == 0
    db = open_index(index)
    assert db.execute("SELECT COUNT(DISTINCT photo_id) FROM link").fetchone()[0] == 8
    review = Review(db, index, photos)
    of = {
        recognise(photos / name)[0]: key
        for key, name in review.names.items()
        if name.endswith(".png")
    }
    everything = {"action": "accept", "filter": {}, "revision": review.revision}
    assert review.decide(everything)["changed"] == len(CAMERA)
    for name, (text, _, day) in PRINTS.items():
        found = review.assessments[of[name]]
        if text:
            assert day in [found.suggested, *found.options], name
        if day:
            review.decide({"action": "date", "ids": [of[name]], "date": day})
        else:
            review.decide({"action": "unknown", "ids": [of[name]]})
    review.decide({"action": "tag", "ids": [of["beach"]], "tag": "Percé"})
    review.decide({"action": "place", "ids": [of["snow"]], "after": of["dog"]})
    db.close()

    # Names follow the decisions.
    assert timeline("export") == 0
    rename = ["rename", photos, "--timeline", index / "plan.json", "--apply"]
    assert descan(*rename) == 0
    renamed = sorted(path.name for path in photos.iterdir())
    named = {recognise(path)[0]: path.name for path in photos.glob("*.png")}
    dates = {name: text.partition("__")[0] for name, text in named.items()}
    assert dates == {
        "beach": "1995-07-14",
        "party": "1994-08-28",
        "garden": "1992-12-25",
        "lake": "1993-06-XX",
        "house": "199X-XX-XX",
        "dog": "1989-10-21",
        "snow": "XXXX-XX-XX",
        "train": "1991-XX-XX",
    }
    assert "__Percé_seq" in named["beach"]
    order = {name: text.partition("_seq")[2][:3] for name, text in named.items()}
    assert int(order["snow"]) == int(order["dog"]) + 1
    for day in CAMERA.values():
        assert sum(name.startswith(day) for name in renamed) == 1

    # Sidecars get the dates they can hold, and give them back.
    assert timeline("scan") == 0
    assert timeline("write", "--apply") == 0
    written = {named[name]: day for name, (_, _, day) in PRINTS.items()}
    assert dates_in(photos) == {
        file: day.replace("-XX", "").replace("-", ":")
        for file, day in written.items()
        if day and "/" not in day
    }
    caplog.clear()
    assert timeline("scan") == 0
    assert timeline("write", "--apply") == 0
    assert "0 sidecar(s) written" in caplog.text
    assert descan(*rename) == 0
    assert timeline("write", "--undo", "--apply") == 0
    assert sorted(path.name for path in photos.iterdir()) == renamed

    # Neither the pictures nor the scans ever changed.
    assert pixels() == before
    assert {path: path.read_bytes() for path in scans.iterdir()} == originals
