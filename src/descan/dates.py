"""Dates of known precision; ``X`` marks unknown digits (EDTF, ISO 8601-2)."""

from __future__ import annotations

import calendar
import re
from datetime import date
from typing import NamedTuple

PLACEHOLDER_DATE = "XXXX-XX-XX"
LEGACY_PLACEHOLDER_DATE = "0000-00-00"  # written by descan <= 0.1.0
# An exact date, or one with its trailing digits unknown.
FILENAME_DATE = re.compile(
    r"\d{4}-\d{2}-\d{2}|\d{4}-\d{2}-XX|\d{4}-XX-XX|\d{3}X-XX-XX|XXXX-XX-XX"
)

FIRST_PHOTOGRAPH = date(1826, 1, 1)


class DateRange(NamedTuple):
    """Inclusive bounds on when a photo was taken."""

    earliest: date
    latest: date

    def overlaps(self, other: DateRange) -> bool:
        return self.earliest <= other.latest and other.earliest <= self.latest

    def common(self, other: DateRange) -> DateRange | None:
        """The days in both."""
        if not self.overlaps(other):
            return None
        return DateRange(
            max(self.earliest, other.earliest), min(self.latest, other.latest)
        )


def parse_date(text: str) -> DateRange | None:
    """
    Read ``1994-08-28``, ``1994-08``, ``1994``, ``199X``, their X-padded forms,
    or a range ``1993/1996``. Returns None when invalid.
    """
    first, slash, last = text.strip().upper().partition("/")
    if slash:
        start, end = parse_date(first), parse_date(last)
        if not start or not end or start.earliest > end.latest:
            return None
        return DateRange(start.earliest, end.latest)

    match = re.fullmatch(r"(\d{3}[\dX])(?:-(\d{2}|XX)(?:-(\d{2}|XX))?)?", first)
    if not match:
        return None
    year, month, day = match.groups(default="XX")
    if (year[3] == "X" and month != "XX") or (month == "XX" and day != "XX"):
        return None
    try:
        if year[3] == "X":
            decade = int(year[:3]) * 10
            return DateRange(date(decade, 1, 1), date(decade + 9, 12, 31))
        y = int(year)
        if month == "XX":
            return DateRange(date(y, 1, 1), date(y, 12, 31))
        m = int(month)
        if day == "XX":
            return DateRange(date(y, m, 1), date(y, m, calendar.monthrange(y, m)[1]))
        exact = date(y, m, int(day))
        return DateRange(exact, exact)
    except ValueError:
        return None


def is_plausible(span: DateRange, today: date) -> bool:
    """Whether a photo can be from then. "This decade" may end in the future."""
    return (
        FIRST_PHOTOGRAPH <= span.earliest <= today
        and span.latest.year // 10 <= today.year // 10
    )


def filename_date(span: DateRange) -> str:
    """Narrowest filename date covering the span; never narrower than it."""
    first, last = span
    if first == last:
        return first.isoformat()
    if (first.year, first.month) == (last.year, last.month):
        return f"{first:%Y-%m}-XX"
    if first.year == last.year:
        return f"{first.year:04d}-XX-XX"
    if first.year // 10 == last.year // 10:
        return f"{first.year // 10:03d}X-XX-XX"
    return PLACEHOLDER_DATE


def format_range(span: DateRange) -> str:
    """Lossless text for a span: ``1994-08-XX`` when exact, else a range."""
    short = filename_date(span)
    if parse_date(short) == span:
        return short
    first, last = span
    if (first.month, first.day, last.month, last.day) == (1, 1, 12, 31):
        return f"{first.year:04d}/{last.year:04d}"
    months = f"{first:%Y-%m}/{last:%Y-%m}"
    return months if parse_date(months) == span else f"{first}/{last}"


def parse_metadata_date(value: object) -> str | None:
    """
    Convert a raw EXIF/XMP date to a filename date, keeping its precision.

    ``1994:08:28 10:00:00`` -> ``1994-08-28``; ``1994`` -> ``1994-XX-XX``.
    """
    match = re.fullmatch(
        r"(\d{4})(?:[:-](\d{2})(?:[:-](\d{2}))?)?(?:[ TZ].*)?", str(value).strip()
    )
    if not match:
        return None
    year, month, day = (part or "00" for part in match.groups())
    month = "XX" if month == "00" else month
    day = "XX" if day == "00" or month == "XX" else day
    text = f"{year}-{month}-{day}"
    return text if parse_date(text) else None
