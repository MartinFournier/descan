"""Judge the date evidence in the index. Suggests; never decides."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from descan.dates import DateRange, parse_date
from descan.stamps import year_is_inferred, year_is_sure
from descan.timeline_index import known_scans

# Review groups, most trustworthy first.
GROUPS = {
    "camera": "Camera dates",
    "sidecar": "Dates only in the sidecar",
    "stamp": "Dates printed on the photo",
    "event": "Same event or scene",
    "life": "Narrowed by a life event",
    "face": "Dated by a face",
    "clock": "Camera clock corrections",
    "batch": "Same print size, scanned together",
    "name": "Dated by a file or folder name",
    "check": "Dates to check",
    "undated": "No date",
}
# Groups whose dates come from other photos or from names. They prove nothing.
GUESSES = ("event", "clock", "face", "batch", "name")
CLAIMS = ("capture", "digitized", "filename")  # kinds that can date a photo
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
    device: str | None = None  # which one of that model, if it says
    software: str | None = None
    has_exposure: bool = False
    evidence: list[Evidence] = field(default_factory=list)
    scan: Path | None = None  # the scan it was cut from, if that is certain
    scan_date: str | None = None
    # Otherwise the scans it fits. Their dates may warn, but must settle nothing.
    maybe_scans: list[Path] = field(default_factory=list)
    maybe_scan_dates: list[str] = field(default_factory=list)
    stamp: str | None = None  # date text read off the print
    stamp_dates: list[str] = field(default_factory=list)  # what it could mean


@dataclass
class Assessment:
    group: str
    suggested: str | None  # a date as in descan.dates, or None
    reasons: list[str]
    options: list[str] = field(default_factory=list)  # to choose between
    trusted: bool = False  # the photo's own date is good; never borrow another
    conflict: bool = False  # a guess that contradicts the photo
    own: list[str] = field(default_factory=list)  # trusted dates it carries itself


def load_photos(db: sqlite3.Connection) -> list[Photo]:
    """Photos in path order; exact copies share one entry and its evidence."""
    photos: dict[str, Photo] = {}
    owner: dict[str, Photo] = {}
    devices: dict[str, set[str]] = defaultdict(set)
    for row in db.execute("SELECT * FROM file ORDER BY path"):
        photo = photos.setdefault(row["photo_id"], Photo(row["photo_id"], []))
        photo.paths.append(Path(row["path"]))
        photo.camera = photo.camera or row["camera"]
        photo.software = photo.software or row["software"]
        photo.has_exposure = photo.has_exposure or bool(row["has_exposure"])
        if row["device"]:
            devices[photo.id].add(row["device"])
        owner[row["path"]] = photo
    for photo_id, found in devices.items():
        photos[photo_id].device = found.pop() if len(found) == 1 else None
    for row in db.execute("SELECT * FROM observation ORDER BY path, source, tag"):
        item = Evidence(*(row[key] for key in ("source", "tag", "kind", "raw", "date")))
        # A copy repeating the same value is the same claim, not a second vote.
        if item not in owner[row["path"]].evidence:
            owner[row["path"]].evidence.append(item)
    known = known_scans(db)
    for row in db.execute("SELECT photo_id, scan, scan_date FROM link ORDER BY scan"):
        if not (crop := photos.get(row["photo_id"])):
            continue
        if known.get(crop.id) == row["scan"]:
            crop.scan, crop.scan_date = Path(row["scan"]), row["scan_date"]
            continue
        crop.maybe_scans.append(Path(row["scan"]))
        if row["scan_date"]:
            crop.maybe_scan_dates.append(row["scan_date"])
    for row in db.execute("SELECT * FROM stamp WHERE text IS NOT NULL"):
        if row["photo_id"] in photos:
            photos[row["photo_id"]].stamp = row["text"]
            photos[row["photo_id"]].stamp_dates = json.loads(row["dates"])
    return list(photos.values())


def _span(item: Evidence) -> DateRange | None:
    return parse_date(item.date) if item.date else None


def _is_date(item: Evidence) -> bool:
    # GPS time is UTC, so it can fall a day away; it isn't used as the date.
    return _span(item) is not None and not item.tag.endswith(":GPSDateTime")


def _claims(photo: Photo) -> list[Evidence]:
    """What the metadata says about when the photo was taken."""
    dated = [e for e in photo.evidence if _is_date(e)]
    claims = [e for e in dated if e.kind == "capture"]
    return claims or [e for e in dated if e.kind == "digitized"]


def recorded_date(photo: Photo) -> date | None:
    """The day the camera itself wrote, if it is a single exact one."""
    days = {span for e in _claims(photo) if e.source == "image" and (span := _span(e))}
    if len(days) != 1:
        return None
    first, last = days.pop()
    return first if first == last else None


def with_guess(known: Assessment, guess: Assessment) -> Assessment:
    """
    Add what other photos say. Every date stays on offer.

    A guess with a date takes over. One without a date is only a hint, unless it
    contradicts the photo: then nothing but the photo's own good date is suggested.
    """
    days = [guess.suggested, *guess.options, known.suggested, *known.options]
    group, suggested = known.group, known.suggested
    if guess.suggested:
        group, suggested = guess.group, guess.suggested
    elif guess.conflict:
        own = known.trusted and known.group not in GUESSES
        group, suggested = "check", known.suggested if own else None
    elif not known.suggested and not known.trusted:
        group = guess.group
    return Assessment(
        group,
        suggested,
        [*guess.reasons, *known.reasons],
        list(dict.fromkeys(day for day in days if day)),
        trusted=known.trusted,
        own=known.own,
    )


def _scan_doubt(photo: Photo, day: str | None) -> list[str]:
    if day not in photo.maybe_scan_dates:
        return []
    count = len(photo.maybe_scans)
    return [f"May be a scan date: that of one of {count} scan(s) this may be cut from"]


def assess(photo: Photo, today: date) -> Assessment:
    """Weigh the metadata, then what is printed on the photo, if anything."""
    metadata = _assess_metadata(photo, today)
    doubt = _scan_doubt(photo, metadata.suggested)
    if not photo.stamp_dates:
        if not (doubt and metadata.trusted):
            return metadata
        # For the reviewer: neither good enough to approve in bulk, nor known bad.
        return Assessment(
            "check", metadata.suggested, [*metadata.reasons, *doubt], trusted=True
        )

    def agree(days: list[str], items: list[Evidence]) -> list[str]:
        spans = [parse_date(day) for day in days]
        recorded = [_span(item) for item in items]
        return [
            day
            for day, span in zip(days, spans, strict=True)
            if span and any(other and span.overlaps(other) for other in recorded)
        ]

    claims = [e for e in photo.evidence if e.kind in CLAIMS and _is_date(e)]
    fitting = agree(photo.stamp_dates, claims)
    # A date that may be a scan's can't tell which reading is right.
    agreeing = agree(
        photo.stamp_dates, [e for e in claims if not _scan_doubt(photo, e.date)]
    )
    if year_is_inferred(photo.stamp or ""):
        if metadata.trusted and not doubt and agreeing:
            # The metadata is independently usable. Do not add the stamp to it.
            return metadata
        # A clipped date can look like a stamp with a missing apostrophe. Keep the
        # possible interpretation for the reviewer, not as evidence from the photo.
        return Assessment(
            "check" if metadata.trusted else "stamp",
            metadata.suggested if metadata.trusted else None,
            [
                *metadata.reasons,
                f"Printed on the photo: {photo.stamp} (the year may be clipped)",
                *doubt,
            ],
            photo.stamp_dates,
            trusted=metadata.trusted,
            own=metadata.own,
        )

    printed = f"Printed on the photo: {photo.stamp}"
    if metadata.trusted:
        one = len(photo.stamp_dates) == 1 and year_is_sure(photo.stamp or "")
        if agreeing or (fitting and one):
            return metadata
        differs = "check the reading" if fitting else "which differs"
        return Assessment(
            "check",
            metadata.suggested,
            [*metadata.reasons, f"{printed}, {differs}", *doubt],
            photo.stamp_dates,
            trusted=True,
            own=[*metadata.own, *photo.stamp_dates],
        )
    # Agreement with any doubtful file date settles an ambiguous stamp.
    options = agreeing or photo.stamp_dates
    reasons = [f"{printed} (check the reading)"]
    settled = len(options) == 1
    if not agreeing and not year_is_sure(photo.stamp or ""):
        settled = False
        reasons.append("The number could be a day instead of a year")
    reasons += dict.fromkeys(
        f"The {'filename' if e.kind == 'filename' else e.source} says {e.date}"
        for e in claims
        if not agree(options, [e])
    )
    return Assessment(
        "stamp",
        options[0] if settled else None,
        reasons,
        photo.stamp_dates,
        trusted=True,
        own=photo.stamp_dates,
    )


def _assess_metadata(photo: Photo, today: date) -> Assessment:
    claims = _claims(photo)
    if not claims:
        named = [e.date for e in photo.evidence if e.kind == "filename" and e.date]
        if named:
            reason = "Date found only in the filename, which may be wrong"
            return Assessment("name", None, [reason], [named[0]])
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
            return _good("sidecar", best.date, ["Not in the image itself"])
        reasons.append("No camera settings recorded: may be a scan or edit date")
    if reasons:
        return Assessment("check", best.date, reasons)
    return _good("camera", best.date, [])


def _good(group: str, day: str | None, reasons: list[str]) -> Assessment:
    return Assessment(group, day, reasons, trusted=True, own=[day] if day else [])
