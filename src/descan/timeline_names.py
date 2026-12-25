"""
Dates people wrote in file and folder names: ``Noël 1994``, ``été 89``.

Such names are often wrong or about something else, so they are only ever offered.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from datetime import date
from functools import lru_cache
from pathlib import Path

from descan.dates import DateRange, format_range, is_plausible, parse_date
from descan.rename_photos import split_applied_prefix
from descan.timeline_evidence import Assessment, Photo

MAX_YEARS = 15  # "1950-2010" says too little
Months = tuple[int, int]
WINTER = (12, 3)  # the only span that crosses a new year

# French and English, without accents. Seasons are generous, and northern.
WORDS: dict[str, Months] = {
    word: months
    for words, months in {
        "janvier janv january jan": (1, 1),
        "fevrier fevr fev february feb valentin valentine valentines": (2, 2),
        "mars march mar": (3, 3),
        "avril avr april apr": (4, 4),
        "mai may": (5, 5),
        "juin june jun": (6, 6),
        "juillet juil july jul": (7, 7),
        "aout august aug": (8, 8),
        "septembre sept september sep": (9, 9),
        "octobre october oct halloween": (10, 10),
        "novembre november nov": (11, 11),
        "decembre december dec noel christmas xmas": (12, 12),
        "paques easter": (3, 4),
        "printemps spring": (3, 6),
        "ete summer": (6, 9),
        "automne autumn fall": (9, 12),
        "hiver winter": WINTER,
    }.items()
    for word in words.split()
}
WORD = rf"(?<![a-z])(?:{'|'.join(sorted(WORDS, key=len, reverse=True))})(?![a-z])"
MONTH = rf"(?:{'|'.join(w for w, (a, b) in WORDS.items() if a == b)})"
TO = r"(?:-|au|a|to|et|and|&|/|,)"  # "du 1 au 15 juillet"
YEAR = r"(?<!\d)(1[89]\d\d|20\d\d)(?!\d)"
# années 80, 80s, the '80s, 1980's, but not "clip 30s"
DECADES = (
    r"annees (?P<a>(?:19|20)?\d0)(?: ?(?:-|/|et|a) ?(?P<b>(?:19|20)?\d0))?(?!\d)",
    r"(?<!\d)(?P<a>1[89]\d0|20\d0)'?s(?![a-z])",
    r"(?<!\d)(?:(?P<b>[2-9]0)'?s? ?- ?)?(?P<a>[7-9]0|(?<=')[2-6]0|(?<=the )[2-6]0)"
    r"'?s(?![a-z])",
)
# DSC_1994.JPG is the camera's 1994th picture.
COUNTER = re.compile(
    r"(?<![a-z])(?:dsc[a-z]?|dscn|img|imgp|mvc|pict?|p|cimg|sany|gopr|photo|scan|image"
    r"|mg|mvi|hpim|csc|imag|kif|img_e|(?:sam|mvi)(?=_)|numeris[a-z]*|scanned)"
    r"(?: (?:en|le|in|on) )?[ _-]*(?:\d{8}[ _-]\d+|\(?\d+\)?(?: \(\d+\))?)"
    r"|^\d{3}_\d{4}$"
    r"|\d{3,5} ?x ?\d{3,5}"
    r"|\d+ ?(?:dpi|ppp|px|iso|pi2|m2)(?![a-z])"
)
# "avant 1960" and "vers 1950" don't say how far.
VAGUE = re.compile(
    r"(?<![a-z])(?:avant|apres|vers|environ|depuis|before|after|around|about|circa"
    r"|since|until)"
    rf" (?:l'|les? |the )?(?:annees? )?(?:\d{{1,2}} )?(?:{WORD} )?'?\d"
)
# "June 80th birthday", "Tante May 90 ans", "Noël 50 photos"
NOT_COUNTED = (
    r"(?![\da-z%])(?! ?(?:ans?|annees?|years?|yrs?|th|e|eme|photos?|images?|pictures?"
    r"|pics?|poses|pages?|personnes|people|invites|guests|jours|days|km|kg|cm|min)"
    r"(?![a-z]))"
)


def plain(text: str) -> str:
    """Without case or accents."""
    split = unicodedata.normalize("NFKD", text.replace("’", "'"))
    kept = "".join(c for c in split if not unicodedata.combining(c))
    return kept.casefold()


def _century(digits: str, today: date) -> int:
    year = int(digits)
    return 2000 + year if year <= today.year % 100 else 1900 + year


def _years(text: str, today: date) -> tuple[int, int] | None:
    starts = [
        int(start) if len(start) == 4 else 1900 + int(start)
        for pattern in DECADES
        for found in re.finditer(pattern, text)
        for start in found.groupdict().values()
        if start
    ]
    if starts:
        return min(starts), max(starts) + 9
    years = [int(year) for year in re.findall(YEAR, text)]
    if years:
        # 1993-96, but 1993-08 is a month
        for last in re.findall(rf"{YEAR} ?- ?(\d\d)(?![\d-])", text):
            if int(last[1]) > 12:
                years.append(int(last[0][:2] + last[1]))
            elif last[1] == "00":  # 1999-00
                years.append((int(last[0]) // 100 + 1) * 100)
        return min(years), max(years)
    if found := re.search(r"(?<!\d)'(\d\d)(?!\d)", text):
        year = _century(found[1], today)
        return year, year
    # Without an apostrophe it may be a day or a count, unless it's too large.
    pattern = rf"{WORD} ?(3[2-9]|[4-9]\d)(?: ?- ?(\d\d))?{NOT_COUNTED}"
    if found := re.search(pattern, text):
        year = _century(found[1], today)
        return year, _century(found[2], today) if found[2] else year
    return None


def _months(text: str) -> Months | None:
    found = [WORDS[word] for word in re.findall(WORD, text)]
    if not found:
        return None
    if WINTER in found or {(1, 1), (12, 12)} <= set(found):
        return WINTER
    return min(first for first, _ in found), max(last for _, last in found)


def _numeric(text: str) -> DateRange | None:
    """``1994-08`` or ``1994-08-28``; from the first to the last if there are more."""
    spans = []
    whole = True
    for found in re.finditer(
        rf"{YEAR}(?:([-. ])(\d\d)\2(\d\d)|[-.](\d\d))(?!\d)", text
    ):
        span = None
        if found[4]:
            span = parse_date(f"{found[1]}-{found[3]}-{found[4]}")
        if not span:
            whole = False
            span = parse_date(f"{found[1]}-{found[3] or found[5]}")
        if span:
            spans.append(span)
    if not spans:
        return None
    # "Noël 1994-03" is rather the third picture.
    months = _months(text)
    if months and not whole:
        first, last = months
        allowed = {*range(first, 13), *range(1, last + 1)}
        if first <= last:
            allowed = set(range(first, last + 1))
        if any(not {s.earliest.month, s.latest.month} <= allowed for s in spans):
            return None
    return DateRange(min(s.earliest for s in spans), max(s.latest for s in spans))


def _written(text: str) -> DateRange | None:
    """``28 août 1994`` or ``August 28, 1994``, if it is the only day named."""
    named = {WORDS[word] for word in re.findall(WORD, text)}
    if len({months for months in named if months[0] == months[1]}) > 1:
        return None
    for pattern in (
        rf"(?<!\d)(?P<d>\d{{1,2}})(?:er|st|nd|rd|th)? ?(?P<m>{MONTH}),? {YEAR}",
        rf"(?<![a-z])(?P<m>{MONTH}) (?P<d>\d{{1,2}})(?:st|nd|rd|th)?,? {YEAR}",
    ):
        if found := re.search(pattern, text):
            if re.search(rf"\d(?:er|st|nd|rd|th)? ?{TO} ?$", text[: found.start()]):
                continue
            year, month = found[found.re.groups], WORDS[found["m"]][0]
            if span := parse_date(f"{year}-{month:02}-{int(found['d']):02}"):
                return span
    return None


def _exact(text: str) -> DateRange | None:
    """The day or month spelled out, unless the name goes on to another."""
    span = _numeric(text) or _written(text)
    if not span or re.search(r"\d ?(?:au|a|to|et|and|&) ?\d{1,2}(?!\d)", text):
        return None
    years = [int(year) for year in re.findall(YEAR, text)]
    inside = min(years) >= span.earliest.year and max(years) <= span.latest.year
    return span if inside else None


def _span(years: tuple[int, int], months: Months | None) -> DateRange:
    first, last = years
    if months == WINTER and last == first + 1:
        return DateRange(date(first, 12, 1), date(last, 3, 31))
    if months == WINTER:  # "winter 94" can start in 1993 or end in 1995
        return DateRange(date(first - 1, 12, 1), date(last + 1, 3, 31))
    if months and first == last:
        start = parse_date(f"{first}-{months[0]:02}")
        end = parse_date(f"{first}-{months[1]:02}")
        if start and end:
            return DateRange(start.earliest, end.latest)
    return DateRange(date(first, 1, 1), date(last, 12, 31))


@lru_cache(maxsize=4096)
def read_names(names: tuple[str, ...], today: date) -> tuple[DateRange, str] | None:
    """
    The date in the first name that has a year, and that name.

    Names go from the file up through its folders. A month may come from a name
    before it: ``1994/Noël/beach.jpg``.
    """
    months: Months | None = None
    source = ""
    for name in names:
        text = COUNTER.sub(" ", plain(name)).replace("_", " ")
        if VAGUE.search(text):
            continue
        exact = _exact(text)
        if exact and exact.latest.year - exact.earliest.year > MAX_YEARS:
            continue
        if exact and is_plausible(exact, today):
            return exact, name
        if found := _months(text):
            source = source or name
            months = months or found
        years = _years(text, today)
        if years and years[1] - years[0] <= MAX_YEARS:
            span = _span(years, months)
            if is_plausible(span, today):
                shown = f"{name}/{source}" if months and source != name else name
                return span, shown
    return None


def name_dates(
    photos: Mapping[str, Photo],
    assessments: Mapping[str, Assessment],
    root: Path,
    today: date,
) -> dict[str, Assessment]:
    """
    What the names of a photo, of its folders, or else of its scan say.

    Left out where the photo's own good date already fits.
    """
    results = {}
    for photo_id, photo in photos.items():
        found = None
        for path in photo.paths:
            folders: tuple[str, ...] = ()
            if path.is_relative_to(root):
                folders = tuple(
                    p.name for p in path.relative_to(root).parents if p.name
                )
            stem = split_applied_prefix(path.stem)[1]
            found = found or read_names((stem, *folders), today)
        if not found and photo.scan:
            found = read_names((photo.scan.stem, photo.scan.parent.name), today)
        if not found:
            continue
        span, name = found
        known = assessments[photo_id]
        own = parse_date(known.suggested or "")
        if not (known.trusted and own and own.overlaps(span)):
            reason = f"Named “{name}”, which may be wrong"
            results[photo_id] = Assessment("name", None, [reason], [format_range(span)])
    return results
