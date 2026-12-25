"""
People, places and life events the reviewer describes: ``Gran, 1931/2004``.

A photo added to one can't be from outside its dates. Unlike a guess, that is
something a person said, so an approved date that rests on it counts as proof.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import astuple, dataclass, replace
from datetime import date

from descan.dates import (
    FIRST_PHOTOGRAPH,
    DateRange,
    format_range,
    is_plausible,
    parse_date,
)
from descan.timeline_evidence import GUESSES, Assessment, Photo

MAX_YEARS = 15  # longer spans, such as a lifetime, only rule dates out
NEAR_KM = 1.0
EARTH_KM = 6371.0
Point = tuple[float, float]  # latitude and longitude, in degrees


@dataclass(frozen=True)
class Life:
    id: str
    name: str
    kind: str  # event or person
    dates: str | None = None  # from birth to death, for a person
    latitude: float | None = None
    longitude: float | None = None
    followed: bool = False  # the person whose faces are confirmed

    @property
    def point(self) -> Point | None:
        if self.latitude is None or self.longitude is None:
            return None
        return self.latitude, self.longitude

    def span(self, today: date) -> DateRange | None:
        """Its dates, as far as there can be photos of them."""
        span = parse_limits(self.dates, today) if self.dates else None
        possible = DateRange(FIRST_PHOTOGRAPH, date(today.year, 12, 31))
        return span.common(possible) if span else None


def parse_limits(text: str, today: date) -> DateRange | None:
    """A date or range as elsewhere, or one with an open end: ``2010/``, ``/2004``."""
    first, slash, last = text.strip().partition("/")
    if slash and first and not last:
        start = parse_date(first)
        if not start or start.earliest > today:
            return None
        return DateRange(start.earliest, max(today, start.latest))
    if slash and last and not first:
        end = parse_date(last)
        if not end or end.latest < FIRST_PHOTOGRAPH:
            return None
        return DateRange(FIRST_PHOTOGRAPH, end.latest)
    return parse_date(text)


def parse_point(text: str) -> Point | None:
    """``45.5017, -73.5673``, as maps show it."""
    match = re.fullmatch(
        r"\s*(-?\d{1,2}(?:\.\d+)?)\s*,\s*(-?\d{1,3}(?:\.\d+)?)\s*", text
    )
    if not match:
        return None
    latitude, longitude = float(match[1]), float(match[2])
    if abs(latitude) > 90 or abs(longitude) > 180:
        return None
    return latitude, longitude


def make_life(request: Mapping[str, object], key: str, today: date) -> Life:
    """Check what was typed; the message of a ValueError is shown."""
    typed = {name: request.get(name, "") for name in ("name", "kind", "dates", "where")}
    values = {
        key: " ".join(v.split()) for key, v in typed.items() if isinstance(v, str)
    }
    if len(values) < len(typed) or values["kind"] not in ("event", "person"):
        raise TypeError("wrong kind of value")
    person = values["kind"] == "person"
    if not values["name"] or len(values["name"]) > 100:
        raise ValueError("Give it a name, up to 100 characters.")
    dates = values["dates"].replace(" ", "")
    if dates:
        span = parse_limits(dates, today)
        if not span or not is_plausible_life(span, person, today):
            raise ValueError("Use dates like 1994-07, 1988/1996, or 2010/ if ongoing.")
        if person and "/" not in dates:
            raise ValueError("Write birth/death: 1931/2004, 1931/ or /2004.")
    point = parse_point(values["where"])
    if values["where"] and not point:
        raise ValueError("Use coordinates like 45.5017, -73.5673.")
    return Life(
        key,
        values["name"],
        values["kind"],
        dates or None,
        point[0] if point else None,
        point[1] if point else None,
        followed=person and request.get("followed") is True,
    )


def is_plausible_life(span: DateRange, person: bool, today: date) -> bool:
    """People may be born before photography."""
    if person:
        return span.earliest <= today and span.latest >= FIRST_PHOTOGRAPH
    return is_plausible(span, today)


def load_lives(db: sqlite3.Connection) -> dict[str, Life]:
    return {
        row["id"]: replace(Life(*row), followed=bool(row["followed"]))
        for row in db.execute("SELECT * FROM life ORDER BY name, id")
    }


def save_lives(db: sqlite3.Connection, lives: Mapping[str, Life]) -> None:
    """Replace them all, atomically."""
    with db:
        db.execute("DELETE FROM life")
        db.executemany(
            "INSERT INTO life VALUES (?, ?, ?, ?, ?, ?, ?)",
            map(astuple, lives.values()),
        )


@dataclass(frozen=True)
class Limit:
    """When a photo can be from; ``span`` is None if its lives exclude each other."""

    span: DateRange | None
    names: str


def find_limit(lives: Iterable[Life], today: date) -> Limit | None:
    dated = [(life.name, span) for life in lives if (span := life.span(today))]
    if not dated:
        return None
    names = " and ".join(name for name, _ in dated)
    common: DateRange | None = dated[0][1]
    for _, span in dated:
        common = common.common(span) if common else None
    return Limit(common, names)


def clip(days: Iterable[str], span: DateRange) -> list[str]:
    """Only the possible part of each date; impossible ones stay, to be seen."""
    clipped = []
    for day in days:
        own = parse_date(day)
        common = own.common(span) if own else None
        clipped.append(day if common in (None, own) else format_range(common))
    return list(dict.fromkeys(clipped))


def narrow(known: Assessment, limit: Limit) -> Assessment:
    """What is left of a photo's dates within its limit."""
    if not limit.span:
        reason = f"The dates of {limit.names} don't overlap"
        return replace(known, group="check", reasons=[reason, *known.reasons])
    span, text = limit.span, format_range(limit.span)
    options = clip(known.options, span)
    reason = f"Within {limit.names}: {text}"
    own = parse_date(known.suggested or "")
    common = own.common(span) if own else None

    def result(group: str, day: str | None, why: str, *more: str) -> Assessment:
        days = [day, *more, *options]
        return replace(
            known,
            group="check" if known.group == "check" else group,
            suggested=day,
            reasons=[why, *known.reasons],
            options=list(dict.fromkeys(d for d in days if d)),
        )

    if common and common == own:
        return replace(known, options=options)
    if common:
        return result("life", format_range(common), reason, str(known.suggested))
    # The photo's own dates; names are on offer too, but settle nothing.
    fits = [
        d
        for d in clip(known.own, span)
        if (day := parse_date(d)) and day.overlaps(span)
    ]
    if own and len(fits) == 1:
        why = f"{reason}, which fits its own date, not {known.suggested}"
        return result("check", fits[0], why, str(known.suggested))
    if own and (known.trusted or known.group in GUESSES):
        keep = known.suggested if known.group not in GUESSES else None
        why = f"{reason}, but this one says {known.suggested}"
        return result("check", keep, why, text, str(known.suggested))
    if known.trusted:
        if len(fits) == 1:
            return result(known.group, fits[0], reason)
        if fits:
            return result(known.group, None, reason)
        return result("check", None, f"{reason}, but none of its dates fit", text)
    if own:
        reason += f", so not {known.suggested}"
        options.append(str(known.suggested))
    if span.latest.year - span.earliest.year > MAX_YEARS:
        group = "life" if known.group == "undated" else known.group
        return result(group, None, reason)
    return result("life", text, reason)


def location(photo: Photo) -> Point | None:
    """Where the file says it was taken. A sidecar may hold a correction."""
    found = {e.source: e.raw for e in photo.evidence if e.kind == "gps"}
    return parse_point(found.get("sidecar") or found.get("image") or "")


def is_near(first: Point, second: Point) -> bool:
    (lat1, lon1), (lat2, lon2) = (tuple(map(math.radians, p)) for p in (first, second))
    half = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_KM * math.asin(min(1.0, math.sqrt(half))) <= NEAR_KM
