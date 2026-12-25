import re
from datetime import date
from pathlib import Path

import pytest

from descan.timeline_evidence import Assessment, Evidence, Photo, assess
from descan.timeline_index import open_index
from descan.timeline_report import card, write_report
from descan.timeline_scan import Observation, PhotoFile, store

TODAY = date(2026, 12, 1)
EXIF = "ExifIFD:DateTimeOriginal"


def claim(value, source="image", tag=EXIF, kind="capture"):
    return Evidence(source, tag, kind, f"{value} 10:00:00", value)


def judge(*evidence, **details):
    return assess(
        Photo("x", [Path("/x.jpg")], evidence=list(evidence), **details), TODAY
    )


def test_camera_date_is_trusted_only_with_camera_settings():
    assert judge(claim("2019-07-04"), has_exposure=True).group == "camera"
    result = judge(claim("2009-05-01"))
    assert (result.group, result.suggested) == ("check", "2009-05-01")


def test_conflicts_and_scanners_need_checking():
    conflict = judge(
        claim("2009-05-01"), claim("1994-08-28", "sidecar"), has_exposure=True
    )
    assert conflict.group == "check"
    assert "1994-08-28 (sidecar), 2009-05-01 (image)" in conflict.reasons[0]
    scanner = judge(claim("2009-05-01"), camera="EPSON Perfection V600")
    assert "scan date" in scanner.reasons[0]


def test_partial_date_agrees_with_exact_and_exact_wins():
    result = judge(
        claim("1994-XX-XX"), claim("1994-08-28", "sidecar"), has_exposure=True
    )
    assert (result.group, result.suggested) == ("camera", "1994-08-28")


def test_sidecar_only_and_undated():
    assert judge(claim("1994-08-28", "sidecar")).group == "sidecar"
    own_name = Evidence("filename", "descan", "derived", "1994-01-01", "1994-01-01")
    disk = Evidence("image", "System:FileModifyDate", "filesystem", "x", "2026-01-01")
    assert judge(own_name, disk).group == "undated"


def test_digitized_date_alone_is_doubtful():
    created = claim("2015-03-02", "sidecar", "XMP-xmp:CreateDate", "digitized")
    result = judge(created)
    assert (result.group, result.suggested) == ("check", "2015-03-02")
    assert "scan date" in result.reasons[0]


def test_filename_that_contradicts_the_camera_is_flagged():
    named = Evidence("filename", "name", "filename", "1994-08-28", "1994-08-28")
    result = judge(claim("2019-07-04"), named, has_exposure=True)
    assert (result.group, result.suggested) == ("check", "2019-07-04")
    assert "1994-08-28" in result.reasons[0]
    agrees = Evidence("filename", "name", "filename", "2019-07", "2019-07-XX")
    assert judge(claim("2019-07-04"), agrees, has_exposure=True).group == "camera"


def test_reset_clock_and_future_dates():
    reset = Evidence("image", EXIF, "capture", "2000:01:01 00:03:00", "2000-01-01")
    assert "clock" in judge(reset, has_exposure=True).reasons[0]
    assert "future" in judge(claim("2031-01-01"), has_exposure=True).reasons[0]


@pytest.fixture
def index(tmp_path):
    db = open_index(tmp_path, create=True)
    yield tmp_path, db
    db.close()


def test_report_escapes_pages_and_drops_stale_files(index, monkeypatch):
    directory, db = index
    monkeypatch.setattr("descan.timeline_report.PAGE_SIZE", 2)
    for number in range(3):
        path = Path(f"/photos/<b>{number}.jpg")
        date_claim = Observation("image", EXIF, "capture", "1994 <i>", "1994-XX-XX")
        store(
            db,
            PhotoFile(
                path,
                "s",
                f"data:{number}",
                camera="<u>Scanner",
                observations=[date_claim],
            ),
        )
    first = write_report(db, directory, Path("/photos"), TODAY)
    report = first.parent
    assert (report / "check-2.html").exists()
    text = (report / "check-1.html").read_text()
    assert "&lt;b&gt;0.jpg" in text
    assert not re.search("<b>0.jpg|<u>|<i>", text)
    assert "&lt;u&gt;Scanner" in text
    assert "1994 &lt;i&gt;" in text

    db.execute("DELETE FROM file")
    write_report(db, directory, Path("/photos"), TODAY)
    assert not (report / "check-2.html").exists()


def test_reasons_are_escaped(tmp_path):
    photo = Photo("x", [Path("/x.jpg")])
    html = card(photo, Assessment("check", None, ["<s>"]), tmp_path, tmp_path)
    assert "&lt;s&gt;" in html
    assert "<s>" not in html


def test_gps_time_is_not_the_capture_date():
    gps = claim("2019-07-05", tag="Composite:GPSDateTime")
    assert judge(claim("2019-07-04"), gps, has_exposure=True).group == "camera"
    assert judge(gps).group == "undated"
