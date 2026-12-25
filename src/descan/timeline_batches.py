"""
Prints that were probably developed and kept together.

Same-size prints on scans that follow each other are a batch. That says little by
itself, so a date is only offered between dated prints that agree.
"""

from __future__ import annotations

import re
import sqlite3
from bisect import bisect_left, bisect_right
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path

from descan.dates import DateRange, format_range
from descan.timeline_events import approved_date
from descan.timeline_evidence import Assessment
from descan.timeline_index import known_scans
from descan.timeline_plan import Decision

SAME_SIZE = 0.03  # crops of one print size differ by a few pixels
MAX_DAYS = 366  # between the dated prints on either side


@dataclass
class Batch:
    size: tuple[int, int]  # in pixels, short side first
    pages: dict[str, int] = field(default_factory=dict)  # photo -> place of its scan
    last: int = 0

    def fits(self, size: tuple[int, int]) -> bool:
        return all(
            abs(own - other) <= SAME_SIZE * own
            for own, other in zip(self.size, size, strict=True)
        )


def _natural(path: Path) -> list[tuple[bool, int, str]]:
    """``scan2`` before ``scan10``."""
    parts = re.split(r"([0-9]+)", path.name.casefold())
    return [(p.isdecimal(), int(p) if p.isdecimal() else 0, p) for p in parts]


def _follows(before: Path, after: Path) -> bool:
    """``scan10`` doesn't follow ``scan2``: other scans were between them."""
    names = [re.fullmatch(r"(.*?)(\d+)(\D*)", path.stem) for path in (before, after)]
    if not (names[0] and names[1]):
        return True
    (start, first, end), (other_start, last, other_end) = (
        n.groups() for n in names if n
    )
    if (start, end) != (other_start, other_end) or max(len(first), len(last)) > 5:
        return True  # another series, or times of day, which always jump
    return int(last) - int(first) <= 1


def load_batches(db: sqlite3.Connection) -> list[Batch]:
    folders: dict[Path, dict[Path, list[sqlite3.Row]]] = defaultdict(dict)
    known = known_scans(db)
    for row in db.execute(
        "SELECT photo_id, scan, width, height FROM link "
        "WHERE photo_id IN (SELECT photo_id FROM file) ORDER BY scan, y, x"
    ):
        if known.get(row["photo_id"]) != row["scan"]:
            continue
        scan = Path(row["scan"])
        folders[scan.parent].setdefault(scan, []).append(row)
    batches: list[Batch] = []
    for scans in folders.values():
        open_batches: list[Batch] = []
        place = 0
        previous: Path | None = None
        for scan in sorted(scans, key=_natural):
            place += 1 if previous is None or _follows(previous, scan) else 2
            previous = scan
            open_batches = [b for b in open_batches if b.last >= place - 1]
            for row in scans[scan]:
                short, long = sorted((row["width"], row["height"]))
                size = (short, long)
                batch = next((b for b in open_batches if b.fits(size)), None)
                if batch is None:
                    batch = Batch(size)
                    open_batches.append(batch)
                    batches.append(batch)
                batch.pages[row["photo_id"]] = batch.last = place
    return [batch for batch in batches if len(batch.pages) > 1]


def batch_dates(
    batches: list[Batch],
    assessments: Mapping[str, Assessment],
    decisions: Mapping[str, Decision],
) -> dict[str, Assessment]:
    """Dates between those of the nearest dated prints on either side."""
    results = {}
    for batch in batches:
        dated: dict[int, list[DateRange]] = defaultdict(list)
        for photo_id, place in batch.pages.items():
            if span := approved_date(decisions, photo_id):
                dated[place].append(span)
        places = sorted(dated)  # a batch can hold thousands, so look these up
        for photo_id, place in batch.pages.items():
            known = assessments.get(photo_id)
            if (
                known is None
                or known.trusted
                or decisions.get(photo_id, Decision()).decided
            ):
                continue
            first, last = bisect_left(places, place), bisect_right(places, place)
            here = first < last  # one on the same scan
            if not here and not 0 < first < len(places):
                continue
            around = places[max(0, first - 1) : last + 1]
            near = [span for other in around for span in dated[other]]
            earliest = min(span.earliest for span in near)
            latest = max(span.latest for span in near)
            if len(near) < 2 or latest - earliest > timedelta(days=MAX_DAYS):
                continue
            results[photo_id] = Assessment(
                "batch",
                None,
                [f"Scanned among {len(near)} dated prints of the same size"],
                [format_range(DateRange(earliest, latest))],
            )
    return results
