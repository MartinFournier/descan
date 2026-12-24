"""Judge the date evidence in the index. Suggests; never decides."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from descan.dates import DateRange, parse_date

# Review groups, most trustworthy first.
GROUPS = {
    "camera": "Camera dates",
    "sidecar": "Dates only in the sidecar",
    "check": "Dates to check",
    "undated": "No date",
}
SCANNER = re.compile(
    r"scan|perfection|expression \d|opticfilm|coolscan|v[5-8]\d\d photo", re.IGNORECASE
)


@dataclass
class Evidence:
    source: str
    tag: str
    kind: str
    raw: str
    date: str | None


@dataclass
class Photo:
    id: str
    paths: list[Path]
    camera: str | None = None
    software: str | None = None
    has_exposure: bool = False
    evidence: list[Evidence] = field(default_factory=list)
    scan: Path | None = None  # the scan it was cut from
    scan_date: str | None = None


@dataclass
class Assessment:
    group: str
    suggested: str | None  # a date as in descan.dates, or None
    reasons: list[str]


def load_photos(db: sqlite3.Connection) -> list[Photo]:
    """Photos in path order; exact copies share one entry and its evidence."""
    photos: dict[str, Photo] = {}
    owner: dict[str, Photo] = {}
    for row in db.execute("SELECT * FROM file ORDER BY path"):
        photo = photos.setdefault(row["photo_id"], Photo(row["photo_id"], []))
        photo.paths.append(Path(row["path"]))
        photo.camera = photo.camera or row["camera"]
        photo.software = photo.software or row["software"]
        photo.has_exposure = photo.has_exposure or bool(row["has_exposure"])
        owner[row["path"]] = photo
    for row in db.execute("SELECT * FROM observation ORDER BY path, source, tag"):
        item = Evidence(*(row[key] for key in ("source", "tag", "kind", "raw", "date")))
        # A copy repeating the same value is the same claim, not a second vote.
        if item not in owner[row["path"]].evidence:
            owner[row["path"]].evidence.append(item)
    for row in db.execute("SELECT photo_id, scan, scan_date FROM link"):
        if row["photo_id"] in photos:
            photos[row["photo_id"]].scan = Path(row["scan"])
            photos[row["photo_id"]].scan_date = row["scan_date"]
    return list(photos.values())


def _span(item: Evidence) -> DateRange | None:
    return parse_date(item.date) if item.date else None


def assess(photo: Photo, today: date) -> Assessment:
    # GPS time is UTC, so it can fall a day away; it isn't used as the date.
    claims = [
        e
        for e in photo.evidence
        if e.kind == "capture" and _span(e) and not e.tag.endswith(":GPSDateTime")
    ]
    if not claims:
        claims = [e for e in photo.evidence if e.kind == "digitized" and _span(e)]
    if not claims:
        named = [e.date for e in photo.evidence if e.kind == "filename"]
        if named:
            return Assessment("check", named[0], ["Date found only in the filename"])
        return Assessment("undated", None, [])

    reasons = []
    if all(e.kind == "digitized" for e in claims):
        reasons.append("Only the date it was digitized: may be the scan date")
    spans = [span for e in claims if (span := _span(e))]
    if any(not a.overlaps(b) for a in spans for b in spans):
        reasons.append(
            "Conflicting dates: "
            + ", ".join(sorted({f"{e.date} ({e.source})" for e in claims}))
        )
    # Prefer the most precise claim; sources are already in a stable order.
    best = min(claims, key=lambda e: (e.date or "").count("X"))
    best_span = _span(best)
    assert best_span is not None

    for item in photo.evidence:
        span = _span(item) if item.kind == "filename" else None
        if span and not span.overlaps(best_span):
            reasons.append(f"The filename says {item.date}")
    if best_span.earliest > today:
        reasons.append("Date is in the future")
    if re.match(r"\d{4}[:-]01[:-]01[ T]00:0", best.raw) and photo.has_exposure:
        reasons.append("Midnight on January 1: the camera clock may have been reset")
    scanner = SCANNER.search(f"{photo.camera or ''} {photo.software or ''}")
    if scanner:
        reasons.append("Written by a scanner: probably the scan date")
    elif photo.scan_date and photo.scan_date == best.date:
        reasons.append("Same date as the scan file: probably the scan date")

    if not reasons and not photo.has_exposure:
        if all(e.source == "sidecar" for e in claims):
            return Assessment("sidecar", best.date, ["Not in the image itself"])
        reasons.append("No camera settings recorded: may be a scan or edit date")
    return Assessment("check" if reasons else "camera", best.date, reasons)
