"""
An invented collection whose true dates are known, to check what review offers.

    python tests/synthetic.py [SEED]

It starts from an index, as if ``scan``, ``link``, ``stamps`` and ``events`` had run:
it tests the rules that weigh dates, not the reading of stamps or the matching of
pictures. How often each fault occurs is made up, so only compare its numbers with
each other, before and after a change. They say nothing of a real collection.
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from descan.dates import parse_date
from descan.stamps import parse_stamp
from descan.timeline_events import EVENT_DAYS
from descan.timeline_index import open_index
from descan.timeline_review import PAGE_SIZE, Review
from descan.timeline_scan import Observation, PhotoFile, filename_observation, store

ROOT = Path("/photos")
SCANNED = date(2009, 5, 2)  # the scans were made from then on
SIZES = [(900, 1300), (1050, 1500), (1200, 1800)]
CAPTURE = "ExifIFD:DateTimeOriginal"
# Faults that look exactly like good dates, so bulk approval can't avoid them.
HIDDEN = {"clock", "sidecar has the scan date"}


@dataclass
class Truth:
    day: date
    event: int
    fault: str = ""


@dataclass
class Collection:
    truth: dict[str, Truth] = field(default_factory=dict)
    photos: list[PhotoFile] = field(default_factory=list)
    links: list[tuple] = field(default_factory=list)
    stamps: list[tuple] = field(default_factory=list)
    pairs: list[tuple] = field(default_factory=list)


def _seen(source: str, day: date, tag: str = CAPTURE, kind: str = "capture"):
    return Observation(source, tag, kind, f"{day:%Y:%m:%d} 10:00:00", day.isoformat())


def _print(rng: random.Random, photo: PhotoFile, truth: Truth, scanned: date) -> str:
    """Give a scanned print its evidence; returns its stamp, if any."""
    day, chance = truth.day, rng.random()
    if chance < 0.15:
        photo.software = "EPSON Scan"
        photo.observations.append(_seen("image", scanned))
        truth.fault = "scanner date"
    elif chance < 0.25:
        photo.observations.append(_seen("image", scanned))
        truth.fault = "scan date"
    elif chance < 0.35:
        photo.observations.append(_seen("sidecar", day))
    elif chance < 0.38:
        photo.observations.append(_seen("sidecar", scanned))
        truth.fault = "sidecar has the scan date"
    chance = rng.random()
    if chance < 0.15:
        return f"'{day:%y} {day.month} {day.day}"
    if chance < 0.2:
        return f"{day.day} {day.month} '{day:%y}"
    if chance < 0.22:
        truth.fault = truth.fault or "stamp misread"
        return f"'{(day.year + 3) % 100:02} {day.month} {day.day}"
    return ""


def _digital(
    rng: random.Random, photo: PhotoFile, truth: Truth, camera: int, slow: bool
) -> None:
    photo.camera, photo.has_exposure = f"Camera {camera}", True
    if camera < 3:  # the others write no serial number
        photo.device = f"Camera {camera} no. 70{camera}5531"
    recorded = truth.day
    if slow:
        recorded -= timedelta(days=400)
        truth.fault = "clock"
    elif rng.random() < 0.03:
        photo.observations.append(
            Observation(
                "image", CAPTURE, "capture", "2000:01:01 00:01:00", "2000-01-01"
            )
        )
        truth.fault = "clock reset"
        return
    elif rng.random() < 0.05:
        photo.has_exposure, photo.device = False, None
        recorded += timedelta(days=rng.randint(30, 900))
        truth.fault = "edited copy"
    photo.observations.append(_seen("image", recorded))


def invent(seed: int = 0, events: int = 120) -> Collection:
    rng = random.Random(seed)
    made = Collection()
    members: dict[int, list[str]] = defaultdict(list)
    places: dict[int, list[int]] = defaultdict(list)
    crops: list[tuple[str, tuple[int, int]]] = []
    days = sorted(
        date(1980, 1, 1) + timedelta(rng.randrange(15500)) for _ in range(events)
    )
    # One camera ran 400 days late for a while.
    slow_from, slow_to = date(2010, 1, 1), date(2013, 1, 1)
    for event, start in enumerate(days):
        printed = start.year < 2004
        year = (
            start.year if rng.random() > 0.15 else start.year + rng.choice([-2, 1, 5])
        )
        folder = rng.choice(
            [f"{year}", f"Noël {year}", "misc", f"trip {event}", "misc"]
        )
        size, camera = rng.choice(SIZES), rng.randrange(5)
        places[rng.randrange(events // 3)].append(event)
        for number in range(rng.randint(2, 12)):
            key = f"e{event:03}n{number:02}"
            truth = Truth(start + timedelta(rng.randrange(3)), event)
            name = "IMG" if printed or rng.random() < 0.8 else f"{truth.day:%Y%m%d}"
            photo = PhotoFile(ROOT / folder / f"{name}_{key}.jpg", "s", key)
            made.truth[key] = truth
            made.photos.append(photo)
            members[event].append(key)
            if printed:
                crops.append((key, size))
            else:
                slow = camera == 0 and slow_from <= truth.day <= slow_to
                _digital(rng, photo, truth, camera, slow)
            if seen := filename_observation(photo.path):
                photo.observations.append(seen)

    # Four prints to a scan, mostly in order: some were put back in the wrong place.
    for _ in range(len(crops) // 20):
        crops.insert(rng.randrange(len(crops)), crops.pop(rng.randrange(len(crops))))
    photos = {photo.photo_id: photo for photo in made.photos}
    for place, (key, (width, height)) in enumerate(crops):
        scan, scanned = place // 4, SCANNED + timedelta(place // 80)
        stamp = _print(rng, photos[key], made.truth[key], scanned)
        # The scan file doesn't always have its date.
        day = scanned.isoformat() if rng.random() < 0.7 else None
        size = (width + rng.randint(-9, 9), height + rng.randint(-9, 9))
        made.links.append(
            (key, f"/scans/scan{scan:04}.png", day, 0, place, *size, 0, "d")
        )
        if stamp:
            dates = json.dumps(parse_stamp(stamp, date.today()))
            made.stamps.append((key, 1, stamp, 0.9, dates))

    def pair(first: str, second: str, copy: bool) -> None:
        look = (0.9, 120, 0.5) if copy else (0.7, 40, 0.1)
        made.pairs.append((*sorted((first, second)), *look))

    for keys in members.values():
        for index, first in enumerate(keys):
            for second in keys[index + 1 :]:
                if rng.random() < 0.3:
                    pair(first, second, rng.random() < 0.2)
    for shared in places.values():  # the same place on other days
        for before, after in zip(shared, shared[1:], strict=False):
            if rng.random() < 0.3:
                one, other = rng.choice(members[before]), rng.choice(members[after])
                pair(one, other, rng.random() < 0.05)
    return made


def make_index(made: Collection, directory: Path):
    db = open_index(directory, create=True, shared=True)
    with db:
        for photo in made.photos:
            store(db, photo)
        for table, rows in (
            ("link", made.links),
            ("stamp", made.stamps),
            ("pair", made.pairs),
        ):
            for row in rows:
                marks = ", ".join("?" * len(row))
                db.execute(f"INSERT INTO {table} VALUES ({marks})", row)
    return db


class Reviewer:
    """Someone who approves in bulk, then dates some photos they are sure of."""

    def __init__(self, made: Collection, review: Review) -> None:
        self.truth, self.review = made.truth, review
        self.actions = 0

    def _do(self, **request) -> None:
        self.review.decide(request)
        self.actions += 1

    def approve_in_bulk(self) -> None:
        everything = {"state": "all"}
        self._do(action="accept", filter=everything, revision=self.review.revision)

    def accept_corrections(self) -> None:
        """Those of camera clocks, page by page."""
        while found := self.review.matching({"group": "clock"}):
            self._do(action="accept", ids=found[:PAGE_SIZE])

    def date(self, keys: list[str], exactly: bool = False) -> None:
        for key in keys:
            day = self.truth[key].day.isoformat()
            self._do(action="date", ids=[key], date=day if exactly else day[:7])

    def date_the_first(self, count: int) -> None:
        """The month of the photo listed first, then the event it belongs to."""
        for _ in range(count):
            key = self.review.matching({})[0]
            self.date([key])
            same = [
                other
                for other in self.review.similar(key)[:PAGE_SIZE]
                if self.truth[other].event == self.truth[key].event
            ]
            if len(same) > 1:
                self._do(action="event", ids=same)


def is_right(text: str | None, truth: Truth) -> bool:
    span = parse_date(text or "")
    return bool(span and span.earliest <= truth.day <= span.latest)


def is_near(text: str | None, truth: Truth) -> bool:
    """Off by less than the days one event may last."""
    span, few = parse_date(text or ""), timedelta(days=EVENT_DAYS)
    return bool(span and span.earliest - few <= truth.day <= span.latest + few)


def approved(made: Collection, review: Review) -> dict[bool, list[str]]:
    """Photos with an approved date, by whether it is right."""
    found: dict[bool, list[str]] = {True: [], False: []}
    for key, decision in review.decisions.items():
        if decision.date:
            found[is_right(decision.date, made.truth[key])].append(key)
    return found


def offers(made: Collection, review: Review) -> dict[str, Counter[str]]:
    """What each source says of the photos still to decide."""
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for key, truth in made.truth.items():
        if review._has_date(key):
            continue
        shown = review.assessments[key]
        row = table[shown.group]
        row["photos"] += 1
        if shown.suggested:
            if is_right(shown.suggested, truth):
                row["suggested right"] += 1
            else:
                near = is_near(shown.suggested, truth)
                row["days off" if near else "suggested wrong"] += 1
        elif shown.options:
            right = any(is_right(option, truth) for option in shown.options)
            row["offered right" if right else "offered wrong"] += 1
        else:
            row["nothing"] += 1
    return table


COLUMNS = (
    "photos",
    "suggested right",
    "days off",
    "suggested wrong",
    "offered right",
    "offered wrong",
    "nothing",
)


def report(title: str, made: Collection, reviewer: Reviewer) -> None:
    review = reviewer.review
    found = approved(made, review)
    faults = Counter(made.truth[key].fault or "none" for key in found[False])
    print(f"\n{title}: {reviewer.actions} action(s)")
    print(f"  approved: {len(found[True])} right, {len(found[False])} wrong", end="")
    print(f" {dict(faults)}" if faults else "")
    if review.doubted:
        wrong = len(review.doubted.intersection(found[False]))
        print(
            f"  back to review: {len(review.doubted)} approved, {wrong} of them wrong"
        )
    print("  " + "still open".ljust(12) + "".join(c.rjust(17) for c in COLUMNS))
    for group, row in sorted(offers(made, review).items()):
        cells = "".join(str(row[column] or "-").rjust(17) for column in COLUMNS)
        print("  " + group.ljust(12) + cells)


def main() -> None:
    made = invent(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    print(f"{len(made.truth)} invented photos")
    with tempfile.TemporaryDirectory() as folder:
        db = make_index(made, Path(folder))
        reviewer = Reviewer(made, Review(db, Path(folder), ROOT))
        report("Before any decision", made, reviewer)
        reviewer.approve_in_bulk()
        report("Good camera and sidecar dates approved together", made, reviewer)
        for count in (10, 30):
            reviewer.date_the_first(count)
            report(f"{count} more dated by hand, with their events", made, reviewer)
        slow = [key for key, truth in made.truth.items() if truth.fault == "clock"]
        slow.sort(key=lambda key: made.truth[key].day)
        for key in slow[:1] + slow[-1:]:
            reviewer.date([key], exactly=True)
        report("The slow camera's first and last photo dated", made, reviewer)
        reviewer.accept_corrections()
        report("Its corrections accepted", made, reviewer)
        db.close()


if __name__ == "__main__":
    main()
