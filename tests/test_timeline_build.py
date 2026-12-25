import shutil
import socket
import sys

import cv2
import numpy as np
import pytest

from descan import models, timeline
from descan.timeline_index import review_session

STEPS = ("scan", "link", "stamps", "events", "faces", "review")


@pytest.fixture
def build(tmp_path, monkeypatch):
    """Run ``build`` with stand-in steps; returns its status and the steps run."""
    photos, scans = tmp_path / "photos", tmp_path / "scans"
    photos.mkdir()
    scans.mkdir()
    ran = []

    def run(*args, **statuses):
        ran.clear()
        for name in STEPS:

            def step(*_, name=name):
                ran.append(name)
                return statuses.get(name, 0)

            monkeypatch.setattr(timeline, f"run_{name}", step)
        index = tmp_path / "index"
        command = ["descan-timeline", "build", photos, "--index", index, *args]
        monkeypatch.setattr(sys, "argv", list(map(str, command)))
        return timeline.main(), list(ran)

    monkeypatch.setattr(models, "require", lambda command: [])
    return run


def test_build_runs_every_step_then_opens_the_review(build, tmp_path):
    assert build("--scans", tmp_path / "scans") == (0, list(STEPS))
    assert build() == (0, [step for step in STEPS if step != "link"])


def test_build_stops_at_a_step_that_fails_or_is_interrupted(build):
    assert build(stamps=130) == (130, ["scan", "stamps"])
    assert build(scan=2) == (2, ["scan"])


def test_build_checks_everything_before_it_starts(build, tmp_path, monkeypatch, caplog):
    assert build("--scans", tmp_path / "typo") == (2, [])
    (tmp_path / "index").mkdir()
    with review_session(tmp_path / "index"):
        assert build() == (2, [])
    assert "already open" in caplog.text
    with socket.create_server(("127.0.0.1", 0)) as taken:
        port = taken.getsockname()[1]
        assert build("--port", port) == (2, [])
    assert f"Can't use --port {port}" in caplog.text
    assert build("--port", 99999) == (2, [])
    inside = tmp_path / "photos" / "index"
    inside.mkdir()
    assert build("--index", inside) == (2, [])
    assert not list(inside.iterdir())

    def missing(command):
        raise models.ModelMissing(f"m.onnx is missing. Run this once: x {command}")

    monkeypatch.setattr(models, "require", missing)
    assert build() == (2, [])
    assert "m.onnx is missing. Run this once: descan-fetch-models\n" in caplog.text


def _models_fetched():
    try:
        return all(models.require(command) for command in models.MODELS)
    except models.ModelMissing:
        return False


@pytest.mark.skipif(
    not shutil.which("exiftool") or not _models_fetched(),
    reason="needs exiftool and descan-fetch-models",
)
@pytest.mark.parametrize("count", [0, 2])
def test_build_with_the_real_steps(tmp_path, monkeypatch, caplog, count):
    caplog.set_level("INFO")
    photos, scans = tmp_path / "photos", tmp_path / "scans"
    photos.mkdir()
    scans.mkdir()
    noise = np.random.default_rng(1).integers(0, 255, (400, 700, 3), np.uint8)
    cv2.imwrite(str(scans / "scan.png"), noise)
    for number in range(count):
        crop = noise[20:320, 20 + 330 * number : 320 + 330 * number]
        cv2.imwrite(str(photos / f"{number}.png"), crop)

    def serve(server):
        raise KeyboardInterrupt

    monkeypatch.setattr("http.server.ThreadingHTTPServer.serve_forever", serve)
    command = ["descan-timeline", "build", photos, "--scans", scans, "--no-open"]
    command += ["--index", tmp_path / "index"]
    monkeypatch.setattr(sys, "argv", list(map(str, command)))
    assert timeline.main() == 0
    assert f"{count} crop(s) newly linked" in caplog.text
    caplog.clear()
    assert timeline.main() == 0
    assert "0 crop(s) newly linked" in caplog.text
    assert "0 read" in caplog.text and "0 new photo(s)" in caplog.text
