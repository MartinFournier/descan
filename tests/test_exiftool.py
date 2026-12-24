import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from descan import exiftool as X

pytestmark = pytest.mark.skipif(
    shutil.which("exiftool") is None, reason="needs exiftool"
)
TAG = "DateTimeOriginal"


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "victim.jpg"
    path.write_bytes(cv2.imencode(".jpg", np.zeros((16, 16, 3), np.uint8))[1].tobytes())
    subprocess.run(
        ["exiftool", "-q", "-overwrite_original", f"-{TAG}=1994:08:28 10:00:00"]
        + [str(path)],
        check=True,
    )
    return path


def test_no_file_name_can_act_as_an_option(photo):
    data = photo.read_bytes()
    odd = [
        os.fsencode(photo.parent / name)
        for name in ("x\n-all=\n-overwrite_original\ny.jpg", "-all=.jpg", " a.jpg ")
        + (
            "#c.jpg",
            "e\u0301.jpg",
            "%d.jpg",
            "r\r.jpg",
            "u\uffff.jpg",
            "v\U0010ffff.jpg",
        )
    ] + [os.fsencode(photo.parent) + b"/ann\xe9e.jpg"]
    for name in odd:
        shutil.copy(photo, name)
    paths = [photo, *(Path(os.fsdecode(name)) for name in odd)]
    found = X.read_metadata(paths, f"-{TAG}")
    assert [found[path][TAG] for path in paths] == ["1994:08:28 10:00:00"] * len(paths)
    assert all(path.read_bytes() == data for path in paths)


def test_unreadable_files_have_an_empty_record(photo):
    empty = photo.with_name("empty.jpg")
    empty.touch()
    gone = photo.with_name("gone.jpg")
    found = X.read_metadata([photo, empty, gone], f"-{TAG}")
    assert found.keys() == {photo, empty}
    assert TAG not in found[empty]


def test_failure_is_not_mistaken_for_missing_metadata(photo, monkeypatch, tmp_path):
    fake = tmp_path / "bin" / "exiftool"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(fake.parent))
    with pytest.raises(X.ExiftoolError, match="no answer"):
        X.read_metadata([photo], f"-{TAG}")
    fake.unlink()
    with pytest.raises(X.ExiftoolError, match="not found"):
        X.read_metadata([photo], f"-{TAG}")
