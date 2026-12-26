"""
``descan timeline write``: save approved dates in ``.xmp`` sidecars.

The only timeline code that writes beside photos, and never in a photo. What each
sidecar held is added to the index before each write and never removed from it, so
``--undo`` can go back write by write and ``--originals`` can export all of it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import sqlite3
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import suppress
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from descan.dates import format_range, parse_date, parse_metadata_date
from descan.exiftool import ExiftoolError, edit_sidecars, read_metadata
from descan.safe_rename import (
    RenameError,
    current_sidecar,
    find_sidecars,
    main_sidecars,
    rename_new,
)
from descan.timeline_clock import hold_doubted
from descan.timeline_evidence import Photo, load_photos
from descan.timeline_index import Written, first_photos, written_values
from descan.timeline_life import Point, load_lives, location, parse_point
from descan.timeline_plan import Decision, load_decisions
from descan.timeline_scan import (
    OPTIONS,
    gps_observation,
    is_unchanged,
    metadata_observations,
)

DATE_TAGS = ("XMP-exif:DateTimeOriginal", "XMP-photoshop:DateCreated")
PLACE_TAGS = ("XMP-exif:GPSLatitude", "XMP-exif:GPSLongitude")
TIME = re.compile(r" \d\d:\d\d(:\d\d(\.\d+)?)?(Z|[+-]\d\d:\d\d)?$")
BATCH = 100


@dataclass(frozen=True)
class Claim:
    """What makes a sidecar this photo's, as it was when the work was planned."""

    photo_id: str
    image: Path
    stamp: str  # of the file that was indexed under that id
    sidecar: Path | None  # None when there is none yet
    shared: bool = False  # another file may own it too

    def check(self) -> None:
        """Raise if any of it changed since. Nothing may be written then."""
        self.require_exclusive()
        if not is_unchanged(self.image, self.stamp):
            raise OSError(
                f"{self.image.name} changed, moved or is gone; run scan, then try again"
            )
        if current_sidecar(self.image) != (self.sidecar, self.shared):
            raise OSError(
                f"which sidecar belongs to {self.image.name} changed; try again"
            )
        if self.sidecar and self.sidecar.is_symlink():
            raise OSError("it is a link now")

    def require_exclusive(self) -> None:
        """A sidecar with more than one possible owner is left alone."""
        if self.shared:
            raise OSError("the sidecar may also belong to another photo")


@dataclass(frozen=True)
class Change:
    claim: Claim
    sidecar: Path
    original: bytes | None  # None when there is no sidecar yet
    date: str | None
    place: Point | None
    time: str = ""
    own: str = "[]"  # as the index keeps it
    restart: bool = False  # edit ``source``, or nothing, instead of the original
    source: bytes | None = None

    @property
    def tags(self) -> dict[str, str]:
        tags: dict[str, str] = {}
        if self.date:
            value = self.date.replace("-XX", "").replace("-", ":") + self.time
            tags |= dict.fromkeys(DATE_TAGS, value)
        if self.place:
            degrees = (f"{value:.6f}" for value in self.place)
            tags |= dict(zip(PLACE_TAGS, degrees, strict=True))
        return tags

    def __str__(self) -> str:
        what = [self.date, "{}, {}".format(*self.place) if self.place else None]
        new = " (new sidecar)" if self.original is None else ""
        return f"{self.sidecar}: {'; '.join(filter(None, what))}{new}"


def writable_date(text: str) -> str | None:
    """A day, month or year. XMP has no way to say a decade or a range."""
    span = parse_date(text)
    short = format_range(span) if span else ""
    return short if "/" not in short and not short[:4].endswith("X") else None


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _time(photo: Photo, day: str, record: dict, ours: Written) -> str:
    """The time of day to go with a corrected day, as the sidecar or camera has it."""
    if "X" in day or not photo.has_exposure:
        return ""
    inside = [e.raw for e in photo.evidence if _is_capture(e.kind, e.tag, e.source)]
    beside = [
        str(value)
        for tag in DATE_TAGS
        if (value := record.get(tag)) is not None
        # darktable adds midnight to a day written without a time.
        and not (
            " 00:00" in str(value) and ours.has(tag, parse_metadata_date(value) or "")
        )
    ]
    for values in (beside, inside):
        times = {found[0] for value in values if (found := TIME.search(value))}
        if times:
            return times.pop() if len(times) == 1 else ""
    return ""


def _own(photo: Photo, record: dict, ours: Written) -> str:
    """
    What the photo's sidecars say themselves, to tell it from what is written.

    ``record`` is what this one says now; the rest is from the last scan.
    """
    now = [
        *metadata_observations(record, "sidecar"),
        gps_observation(record, "sidecar"),
    ]
    own = {
        f"{o.tag}={o.date or o.raw}"
        for o in now
        if o and o.kind != "filesystem" and not ours.has(o.tag, o.date or o.raw)
    }
    own |= {
        f"{e.tag}={e.date or e.raw}"
        for e in photo.evidence
        if e.source == "sidecar" and e.kind != "derived"
    }
    return json.dumps(sorted(own))


def _is_capture(kind: str, tag: str, source: str) -> bool:
    return kind == "capture" and source == "image" and "GPS" not in tag


def _place_of(decision: Decision, points: dict[str, Point]) -> Point | None:
    found = {points[key] for key in decision.life if key in points}
    return found.pop() if len(found) == 1 else None


def _points(db: sqlite3.Connection) -> dict[str, Point]:
    return {
        key: life.point
        for key, life in load_lives(db).items()
        if life.kind == "event" and life.point
    }


def plan_changes(
    db: sqlite3.Connection, places: bool
) -> tuple[list[Change], Counter[str]]:
    """What to write, and how many files are left out for each reason."""
    photos = {photo.id: photo for photo in load_photos(db)}
    decisions = hold_doubted(photos, load_decisions(db), date.today())
    points = _points(db) if places else {}
    written = written_values(db)
    stamps = dict(db.execute("SELECT path, stamp FROM file"))
    skipped: Counter[str] = Counter()
    wanted: list[tuple[Photo, Path, str | None, Point | None]] = []
    for photo in photos.values():
        decision = decisions.get(photo.id, Decision())
        day = writable_date(decision.date) if decision.date else None
        place = None if location(photo) else _place_of(decision, points)
        for path in photo.paths:
            if decision.date and not day:
                skipped["dates that are a range or a decade, which XMP can't hold"] += 1
            if not (day or place):
                continue
            if is_unchanged(path, stamps[str(path)]):
                wanted.append((photo, path, day, place))
            else:
                skipped["photos missing or changed since the last scan"] += 1

    found = find_sidecars([path for _, path, _, _ in wanted])
    mine = main_sidecars([path for _, path, _, _ in wanted])
    existing = [sidecar for sidecar in mine.values() if sidecar]
    records = read_metadata(existing, *OPTIONS) if existing else {}
    changes = []
    for photo, path, day, place in wanted:
        sidecar = mine[path]
        if path in found.shared:
            skipped["photos whose sidecar may be another file's"] += 1
            continue
        if sidecar and sidecar.is_symlink():
            skipped["sidecars that are links"] += 1
            continue
        record = records.get(sidecar, {}) if sidecar else {}
        says = {parse_metadata_date(record[tag]) for tag in DATE_TAGS if tag in record}
        says = says or {
            e.date for e in photo.evidence if _is_capture(e.kind, e.tag, e.source)
        }
        if says == {day}:
            day = None
        if gps_observation(record, "sidecar"):
            place = None
        if not (day or place):
            skipped["files that already say so"] += 1
            continue
        target = sidecar or path.with_name(f"{path.name}.xmp")
        if not sidecar and os.path.lexists(target):
            skipped["photos with something else where the sidecar goes"] += 1
            continue
        if not os.access(path.parent, os.W_OK | os.X_OK):
            skipped["photos in folders that can't be written to"] += 1
            continue
        try:
            original = sidecar.read_bytes() if sidecar else None
        except OSError:
            skipped["sidecars that can't be read"] += 1
            continue
        ours = written.get(photo.id, Written())
        hour = _time(photo, day, record, ours) if day else ""
        own = _own(photo, record, ours)
        claim = Claim(photo.id, path, stamps[str(path)], sidecar)
        changes.append(Change(claim, target, original, day, place, hour, own))
    return changes, skipped


def _replace(
    path: Path, data: bytes, expected: bytes | None, check: Callable[[], None]
) -> None:
    """
    Put the data there in one step, unless the file isn't what was expected.

    ``check`` runs last: it raises if the sidecar isn't the photo's any more.
    """
    temporary = path.with_name(f".descan_{secrets.token_hex(4)}.tmp")
    try:
        with temporary.open("xb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        # Files made in the same instant get one time, which must tell them apart.
        now = time.time_ns()
        os.utime(temporary, ns=(now, now))
        if expected is None:
            check()
            try:
                os.link(temporary, path)  # never replaces a file
            except FileExistsError:
                raise
            except OSError:  # no hard links there, as on many USB drives
                try:
                    rename_new(temporary, path)
                except RenameError as error:
                    raise OSError("this drive can't do it safely") from error
            return
        shutil.copymode(path, temporary)
        check()
        if path.read_bytes() != expected:
            raise OSError("it changed in the meantime")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _batches(changes: list[Change]) -> Iterator[list[Change]]:
    for start in range(0, len(changes), BATCH):
        yield changes[start : start + BATCH]


def write_changes(
    db: sqlite3.Connection, changes: list[Change], apply: bool
) -> tuple[int, int]:
    """
    Write the sidecars, or only check that they can be.

    Returns how many were or would be written, and how many are left alone.
    """
    written = 0
    for batch in _batches(changes):
        edited = edit_sidecars(
            [(c.source if c.restart else c.original, c.tags) for c in batch]
        )
        for change, data in zip(batch, edited, strict=True):
            if isinstance(data, ExiftoolError):
                logging.warning("%s: left alone (%s)", change.sidecar, data)
                continue
            if apply:
                try:
                    _write(db, change, data)
                except OSError as error:
                    logging.warning("%s: left alone (%s)", change.sidecar, error)
                    continue
            logging.info("%s", change)
            written += 1
    return written, len(changes) - written


def _stamp(path: Path) -> int | None:
    with suppress(OSError):
        return path.stat().st_mtime_ns
    return None


def _write(db: sqlite3.Connection, change: Change, data: bytes) -> None:
    place = "{:.6f}, {:.6f}".format(*change.place) if change.place else None
    path, digest = change.sidecar, _digest(data)
    row = (
        change.claim.photo_id,
        str(path),
        digest,
        change.date,
        place,
        change.original,
    )
    was = _stamp(path) if change.original is not None else None
    with db:  # first, so that nothing is written that can't be undone
        number = db.execute(
            "INSERT INTO sidecar "
            "(photo_id, path, digest, date, place, original, own, was) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (*row, change.own, was),
        ).lastrowid
    try:
        _replace(path, data, change.original, change.claim.check)
    except BaseException:
        landed = False
        with suppress(OSError):
            landed = path.read_bytes() == data
        if not landed:
            with db:
                db.execute("DELETE FROM sidecar WHERE id = ?", (number,))
        raise
    with db:
        db.execute("UPDATE sidecar SET stamp = ? WHERE id = ?", (_stamp(path), number))


def _state(data: bytes | None) -> str | None:
    """A digest, or None when there is no file."""
    return None if data is None else _digest(data)


def _maker(
    rows: Iterable[sqlite3.Row], name: str, digest: str, stamp: int | None
) -> sqlite3.Row | None:
    """
    The write that left this content there, if one did.

    Raises LookupError when copies of the photo make that uncertain.
    """
    found = [row for row in rows if row["digest"] == digest]
    found = (
        [row for row in found if stamp is not None and row["stamp"] == stamp]
        or [row for row in found if not row["undone"]]
        or found
    )
    newest = {row["path"]: row for row in found}  # oldest first
    if len({row["original"] for row in newest.values()}) > 1:
        raise LookupError("copies of this photo held different things")
    if not newest:
        return None
    return newest.get(name) or max(newest.values(), key=lambda row: row["id"])


def _trace(
    rows: list[sqlite3.Row], path: Path, held: bytes, stamp: int | None
) -> list[sqlite3.Row]:
    """The writes of a photo that led to what its sidecar holds, newest first."""
    steps: list[sqlite3.Row] = []
    name, digest = str(path), _digest(held)
    while step := _maker(rows, name, digest, stamp):
        steps.append(step)
        if step["original"] is None:
            break
        name, digest, stamp = step["path"], _digest(step["original"]), step["was"]
        rows = [row for row in rows if row["id"] < step["id"]]
    return steps


def _put_back(path: Path, original: bytes | None, held: bytes, claim: Claim) -> None:
    if original is not None:
        _replace(path, original, held, claim.check)
        return
    claim.check()
    if path.read_bytes() == held:
        path.unlink()
    else:
        raise OSError("it changed in the meantime")


def _check_place(path: Path) -> None:
    """Raise if the file can't be replaced, so that a listing says so too."""
    if path.is_symlink():
        raise OSError("it is a link now")
    if not os.access(path.parent, os.W_OK | os.X_OK):
        raise OSError("its folder can't be written to")


class _Files:
    """
    Where the photos that have rows in the journal are now, and their sidecars.

    Pictures that replaced one another beside the same sidecar go under one id.
    """

    def __init__(self, db: sqlite3.Connection) -> None:
        first = first_photos(db)
        self.rows: dict[str, list[sqlite3.Row]] = defaultdict(list)
        for row in db.execute("SELECT * FROM sidecar ORDER BY id"):
            self.rows[first.get(row["photo_id"], row["photo_id"])].append(row)
        self.images: dict[str, list[tuple[Path, str]]] = defaultdict(list)
        # In the index, but missing or not as they were.
        self.changed: dict[str, list[tuple[Path, str]]] = defaultdict(list)
        self.owner: dict[str, str] = {}  # of the names a sidecar can have
        stamps: dict[Path, str] = {}
        for file in db.execute("SELECT photo_id, path, stamp FROM file ORDER BY path"):
            path, photo_id = Path(file["path"]), file["photo_id"]
            stamps[path] = file["stamp"]
            key = first.get(photo_id, photo_id)
            self.owner[f"{path}.xmp"] = self.owner[str(path.with_suffix(".xmp"))] = key
            if key in self.rows:
                same = is_unchanged(path, file["stamp"])
                (self.images if same else self.changed)[key].append((path, photo_id))
        everything = [path for found in self.images.values() for path, _ in found]
        self.sidecars = main_sidecars(everything)
        shared = find_sidecars(everything).shared
        # By photo and sidecar: checked again before each change.
        self.claims = {
            (key, sidecar): Claim(photo_id, path, stamps[path], sidecar, path in shared)
            for key, found in self.images.items()
            for path, photo_id in found
            if (sidecar := self.sidecars[path])
        }

    def of(self, key: str) -> dict[Path | None, str]:
        """Each sidecar, and the photo it is beside; None for photos without one."""
        return {self.sidecars[path]: photo_id for path, photo_id in self.images[key]}

    def is_complete(self, key: str) -> bool:
        return bool(self.images[key]) and not self.changed[key]


def _is_undone(
    row: sqlite3.Row,
    rows: list[sqlite3.Row],
    files: _Files,
    key: str,
    states: dict[Path | None, str | None],
) -> bool:
    """
    Whether nothing is left of a write: its sidecar holds something from before it.

    That is so after an undo that was interrupted, or that someone else did.
    """
    before = {_state(row["original"])}
    for older in reversed(rows):
        if older["id"] < row["id"] and older["digest"] in before:
            before.add(_state(older["original"]))
    path = Path(row["path"])
    if path in states:
        return states[path] in before
    if files.owner.get(row["path"], key) == key and os.path.lexists(path):
        return False  # still there, without its photo
    known = {None, *(row["digest"] for row in rows)}
    known |= {_state(row["original"]) for row in rows}
    held = set(states.values())
    return bool(held & before) and held <= known


def undo(db: sqlite3.Connection, apply: bool) -> tuple[int, int]:
    """
    Put back each photo's sidecar as it was before the first write.

    One edited since its last write is left alone; one edited between two writes goes
    back to that edit. Returns the numbers put back and not.
    """
    files = _Files(db)
    done = failed = 0
    handled: dict[Path, str | None] = {}
    for key, rows in files.rows.items():
        waiting = {row["id"]: row for row in rows if not row["undone"]}
        if not waiting:
            continue
        states: dict[Path | None, str | None] = {}  # what each sidecar holds after this
        stuck = False
        for path in files.of(key):
            if path is None or path in handled:
                states[path] = handled[path] if path else None
                continue
            try:
                held, stamp = path.read_bytes(), _stamp(path)
                states[path] = _digest(held)
                steps = _trace(rows, path, held, stamp)
                if not steps:
                    continue
                claim = files.claims[key, path]
                claim.require_exclusive()
                _check_place(path)
                original = steps[-1]["original"]
                if apply:
                    _put_back(path, original, held, claim)
            except (OSError, LookupError) as error:
                logging.warning("%s: left alone (%s)", path, error)
                stuck = True
                failed += 1
                continue
            verb = "removed" if original is None else "as it was before"
            logging.info("%s: %s", path, verb)
            done += 1
            states[path] = handled[path] = _state(original)
            for step in steps:
                waiting.pop(step["id"], None)
        left = list(waiting.values())
        if files.is_complete(key):
            left = [r for r in left if not _is_undone(r, rows, files, key, states)]
            problem = "edited, moved or deleted since; --originals has what it held"
            orphans = [
                row
                for row in left
                if Path(row["path"]) not in states
                and files.owner.get(row["path"], key) == key
                and os.path.lexists(row["path"])
            ]
            if orphans:
                left = [row for row in left if row not in orphans] + orphans
                problem = (
                    "its photo has another name now; give the sidecar that name, "
                    "run scan, then try again"
                )
        else:
            problem = "its photo moved, changed or is gone; run scan, then try again"
        if left and not stuck:
            logging.warning("%s: not undone (%s)", left[-1]["path"], problem)
            failed += 1
        if apply:
            kept = {row["id"] for row in left}
            with db:
                db.executemany(
                    "UPDATE sidecar SET undone = 1 WHERE id = ?",
                    [(row["id"],) for row in rows if row["id"] not in kept],
                )
    return done, failed


def _written_dates(record: dict, ours: Written) -> set[str]:
    return {
        day
        for tag in DATE_TAGS
        if (day := parse_metadata_date(record.get(tag))) and ours.has(tag, day)
    }


def _read_contents(contents: list[bytes | None]) -> list[dict]:
    """What sidecars with these contents would say."""
    with tempfile.TemporaryDirectory() as folder:
        paths = [Path(folder, f"{number}.xmp") for number in range(len(contents))]
        for path, data in zip(paths, contents, strict=True):
            if data is not None:
                path.write_bytes(data)
        there = [path for path in paths if path.exists()]
        records = read_metadata(there, *OPTIONS) if there else {}
        return [records.get(path, {}) for path in paths]


def withdraw(db: sqlite3.Connection, apply: bool) -> tuple[int, int]:
    """
    Take out written dates that the decisions no longer give.

    Only from sidecars that are exactly as they were written; others are listed.
    One that is only in doubt stays until someone chooses.
    """
    files = _Files(db)
    decisions, written = load_decisions(db), written_values(db)

    def gives_date(photo_id: str) -> bool:
        day = decisions.get(photo_id, Decision()).date
        return bool(day and writable_date(day))

    done = failed = 0
    held_by: dict[Path, tuple[str, str]] = {}
    for key, rows in files.rows.items():
        if not any(row["date"] and not row["undone"] for row in rows):
            continue
        for path, photo_id in files.changed[key]:
            if not gives_date(photo_id):
                logging.warning(
                    "%s: its sidecar may still have a date you no longer give, but the "
                    "photo changed or is gone; run scan, then try again",
                    path,
                )
                failed += 1
        for sidecar, photo_id in files.of(key).items():
            if sidecar and not sidecar.is_symlink() and not gives_date(photo_id):
                held_by.setdefault(sidecar, (key, photo_id))
    records = read_metadata(list(held_by), *OPTIONS) if held_by else {}
    found: list[tuple[Path, str, str, bytes, list[sqlite3.Row]]] = []
    for path, (key, photo_id) in held_by.items():
        says = _written_dates(records.get(path, {}), written[key])
        if not says:
            continue
        what = ", ".join(sorted(says))
        try:
            held, stamp = path.read_bytes(), _stamp(path)
            steps = _trace(files.rows[key], path, held, stamp)
            if not steps:
                raise LookupError("edited since, so take it out yourself")
            if photo_id not in decisions and all(
                row["photo_id"] != photo_id for row in files.rows[key]
            ):
                raise LookupError("written for the picture that was there before")
            files.claims[key, path].require_exclusive()
            _check_place(path)
        except (OSError, LookupError) as error:
            logging.warning(
                "%s still says %s, which you don't give this photo (%s)",
                path,
                what,
                error,
            )
            failed += 1
            continue
        found.append((path, photo_id, what, held, steps))

    before = _read_contents([steps[-1]["original"] for *_, steps in found])
    keep_place: list[Change] = []
    for (path, photo_id, what, held, steps), record in zip(found, before, strict=True):
        original = steps[-1]["original"]
        claim = files.claims[held_by[path][0], path]
        try:
            if _written_dates(record, written[photo_id]):
                raise LookupError("an edit kept it, so take it out yourself")
            place = next((step["place"] for step in steps if step["place"]), None)
            if place:
                point = parse_point(place)
                own = steps[0]["own"]
                keep_place.append(
                    Change(
                        claim,
                        path,
                        held,
                        None,
                        point,
                        own=own,
                        restart=True,
                        source=original,
                    )
                )
            elif apply:
                _put_back(path, original, held, claim)
                with db:
                    db.executemany(
                        "UPDATE sidecar SET undone = 1 WHERE id = ?",
                        [(step["id"],) for step in steps],
                    )
        except (OSError, LookupError) as error:
            logging.warning(
                "%s still says %s, which you don't give this photo (%s)",
                path,
                what,
                error,
            )
            failed += 1
            continue
        logging.info("%s: without %s, which you no longer give this photo", path, what)
        done += not place
    more, left = write_changes(db, keep_place, apply)
    return done + more, failed + left


def export_originals(db: sqlite3.Connection, target: Path) -> int:
    """Copy out everything sidecars held that descan replaced, except its own work."""
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        raise ValueError(f"{target} isn't empty.")
    count = 0
    for photo_id, rows in _Files(db).rows.items():
        ours = {row["digest"] for row in rows}
        for row in rows:
            if row["original"] is None or _digest(row["original"]) in ours:
                continue
            end = os.fsencode(Path(row["path"]).name)[-200:].decode(errors="ignore")
            copy = target / f"{row['id']:05}_{end}"
            with copy.open("xb") as file:
                file.write(row["original"])
            logging.info("%s: from %s (photo %s)", copy.name, row["path"], photo_id)
            count += 1
    return count
