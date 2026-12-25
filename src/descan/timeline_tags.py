"""
Suggest a tag for file names: ``1994-08-XX__House-in-Laval_seq012__beach.jpg``.

A photo's life event comes first, then the tag of its confirmed event, then its
folders, which are often wrong. Only a tag someone approved reaches a file name.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

from descan.timeline_life import Life
from descan.timeline_names import WORDS, plain
from descan.timeline_plan import clean_tag, safe_name

FEASTS = set(
    re.findall(r"\w+", "valentin valentine valentines halloween noel christmas xmas")
)
MONTHS = {word for word, (a, b) in WORDS.items() if a == b} - FEASTS
YEAR = re.compile(r"(?:1[89]|20)[\dx]{2}|'\d\d|\d\d(?:\d\d)?'?s|(?:1[89]|20)\d{6}")
DAY = re.compile(r"\d{1,2}(?:er|st|nd|rd|th)?|xx")
LEADING = {"a", "au", "aux", "at", "en", "et", "and", "in"}
JOINING = LEADING | set(re.findall(r"\w+", "d de des du from l la le les of the to"))
# Folders that say how files got there, not what they show.
GENERIC = JOINING | set(
    re.findall(
        r"\w+",
        "album albums autre autres backup batch camera crop crops dcim divers dossier "
        "export exports folder heic image images img import jpeg jpg lot misc new "
        "nouveau nouvelle numerisation numerisations numerise numerisees original "
        "originals originaux other out output photo photos pics picture pictures png "
        "raw sans sauvegarde scan scanned scans sort split tif tiff titre trier "
        "untitled",
    )
)
CAMERA_FOLDER = re.compile(r"\d{3}[A-Z_][A-Z0-9_]{2,}")  # 100CANON, 101_PANA


@dataclass(frozen=True)
class TagOffer:
    tag: str
    why: str
    sure: bool  # False if it comes from a name nobody checked


def words(text: str) -> set[str]:
    """The words by which a name is recognised in another."""
    found = re.findall(r"[^\W\d_]{2,}", plain(text))
    return set(found) - JOINING


def _undated(name: str) -> str:
    """What a name says besides a date: ``Noël 1994`` gives ``Noël``."""
    parts = safe_name(name).split("-")
    texts = [plain(part) for part in parts]
    dated = [bool(YEAR.fullmatch(text)) for text in texts]
    for i in range(1, len(texts)):
        before, text = texts[i - 1], texts[i]
        if before in ("annee", "annees") and text.isdecimal():
            dated[i - 1] = dated[i] = True
        elif re.fullmatch(r"\d\d", text) and int(text) > 31 and before in WORDS:
            dated[i] = True  # été 89
        elif (before in MONTHS and DAY.fullmatch(text)) or (
            text in MONTHS and DAY.fullmatch(before)
        ):
            dated[i - 1] = dated[i] = True
    changed = True
    while changed:
        changed = False
        for i, text in enumerate(texts):
            after = dated[i + 1 : i + 2] == [True]
            beside = after or (i > 0 and dated[i - 1])
            if not dated[i] and (
                (beside and (text in MONTHS or DAY.fullmatch(text)))
                or (after and text in JOINING)
            ):
                dated[i] = changed = True
    left = [i for i, is_date in enumerate(dated) if not is_date]
    while left and texts[left[0]] in LEADING:
        left.pop(0)
    says = [
        texts[i]
        for i in left
        if re.search(r"[^\W\d_]{2}", texts[i])
        and texts[i] not in GENERIC
        and texts[i] not in MONTHS
    ]
    return "-".join(parts[i] for i in left) if says else ""


@lru_cache(maxsize=4096)
def folder_tags(folder: str) -> tuple[tuple[str, str], ...]:
    """Tags from a path of folders, the nearest first, each with its folder."""
    return tuple(
        (tag, name)
        for name in reversed(folder.split("/"))
        if not CAMERA_FOLDER.fullmatch(name) and (tag := clean_tag(_undated(name)))
    )


def suggest_tag(
    lives: Iterable[Life],
    event_tag: str | None,
    folders: Iterable[str],
    today: date,
    names: set[str] | None,
) -> TagOffer | None:
    """
    The best tag for a photo.

    ``names`` holds the words of people's names: nothing with one of them is
    suggested. None allows them, and people as tags.
    """
    lives = list(lives)

    def length(life: Life) -> tuple[bool, int, str]:
        span = life.span(today)
        days = (span.latest - span.earliest).days if span else 0
        return span is None, days, life.name

    found = [
        TagOffer(clean_tag(life.name), f"Life event “{life.name}”", True)
        for life in sorted((x for x in lives if x.kind == "event"), key=length)
    ]
    if event_tag:
        found.append(TagOffer(event_tag, "Tag of others in the same event", True))
    if names is None:
        found += [
            TagOffer(clean_tag(life.name), f"Shows {life.name}", True)
            for life in sorted(lives, key=lambda life: life.name)
            if life.kind == "person"
        ]
    found += [
        TagOffer(tag, f"Folder “{name}”, which may be wrong", False)
        for folder in folders
        for tag, name in folder_tags(folder)
    ]
    return next(
        (x for x in found if x.tag and not (names and names & words(x.tag))), None
    )
