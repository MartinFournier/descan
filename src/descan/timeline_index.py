"""SQLite index behind ``descan timeline``."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
from collections import defaultdict
from collections.abc import Iterator
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path

from descan.dates import parse_date

INDEX_NAME = "index.sqlite"
SCHEMA_VERSION = 15

# Photos are keyed by a hash of their pixels' encoded data, so renames and
# metadata edits keep their identity. Observations are what files say and are
# rebuilt by a scan; anything a person decides must live in its own table.
SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE photo (
    id TEXT PRIMARY KEY,
    thumb_error TEXT
);
CREATE TABLE file (
    path TEXT PRIMARY KEY,
    photo_id TEXT NOT NULL REFERENCES photo(id),
    stamp TEXT NOT NULL,
    camera TEXT,
    software TEXT,
    has_exposure INTEGER NOT NULL
);
CREATE INDEX file_photo ON file(photo_id);
CREATE TABLE observation (
    path TEXT NOT NULL REFERENCES file(path) ON DELETE CASCADE,
    source TEXT NOT NULL,
    tag TEXT NOT NULL,
    kind TEXT NOT NULL,
    raw TEXT NOT NULL,
    date TEXT,
    timezone TEXT,
    PRIMARY KEY (path, source, tag)
);
"""
# Kept when a photo's files disappear: they may come back.
DECISIONS = """
CREATE TABLE decision (
    photo_id TEXT PRIMARY KEY,
    status TEXT CHECK (status IN ('dated', 'unknown', 'deferred')),
    date TEXT,
    after_id TEXT,
    CHECK ((status IS 'dated') = (date IS NOT NULL))
);
"""

# Where in which scan a crop was cut, and the scan file's own date.
LINKS = """
CREATE TABLE link (
    photo_id TEXT PRIMARY KEY,
    scan TEXT NOT NULL,
    scan_date TEXT,
    x INTEGER NOT NULL,
    y INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    turns INTEGER NOT NULL
);
"""
# What was read off the print. A row without text means nothing was found.
STAMPS = """
CREATE TABLE stamp (
    photo_id TEXT PRIMARY KEY,
    reader INTEGER NOT NULL,
    text TEXT,
    score REAL,
    dates TEXT NOT NULL
);
"""
BASIS = "ALTER TABLE decision ADD COLUMN basis TEXT;"
# Computed likeness, and the events a person confirmed.
EVENTS = """
CREATE TABLE feature (
    photo_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (photo_id, kind)
);
CREATE TABLE pair (
    first TEXT NOT NULL,
    second TEXT NOT NULL,
    likeness REAL NOT NULL,
    points INTEGER NOT NULL,
    share REAL NOT NULL,
    PRIMARY KEY (first, second)
);
ALTER TABLE decision ADD COLUMN event_id TEXT;
"""
# Faces are numbered within a photo. ``person_face`` is the number a reviewer
# confirmed as the person being followed, or -1 when they aren't in the photo.
FACES = """
CREATE TABLE face (
    photo_id TEXT NOT NULL,
    number INTEGER NOT NULL,
    vector BLOB NOT NULL,
    picture BLOB NOT NULL,
    PRIMARY KEY (photo_id, number)
);
CREATE TABLE face_reading (
    photo_id TEXT PRIMARY KEY,
    reader INTEGER NOT NULL
);
ALTER TABLE decision ADD COLUMN person_face INTEGER;
"""
# People, places and events the reviewer described. ``decision.life`` lists those of
# a photo. Files are read again, for their GPS position.
LIVES = """
CREATE TABLE life (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('event', 'person')),
    dates TEXT,
    latitude REAL,
    longitude REAL,
    followed INTEGER NOT NULL
);
ALTER TABLE decision ADD COLUMN life TEXT;
UPDATE file SET stamp = '';
"""
# Every sidecar written on request, one row per write and none ever deleted: what was
# put in, exactly what the file held before (NULL when there was none), and the values
# the photo's sidecars had of their own. ``place`` is written as observations have it.
# ``was`` and ``stamp`` are the file's modification times before and after, which tell
# apart copies of a photo. ``became`` has photos found beside a sidecar written for the
# picture that was there before.
SIDECARS = """
CREATE TABLE sidecar (
    id INTEGER PRIMARY KEY,
    photo_id TEXT NOT NULL,
    path TEXT NOT NULL,
    digest TEXT NOT NULL,
    date TEXT,
    place TEXT,
    original BLOB,
    own TEXT NOT NULL,
    was INTEGER,
    stamp INTEGER,
    undone INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX sidecar_photo ON sidecar (photo_id);
CREATE TABLE became (
    photo_id TEXT NOT NULL,
    was TEXT NOT NULL,
    PRIMARY KEY (photo_id, was)
);
"""
# How likely each age group is, read once a face is confirmed.
AGES = "ALTER TABLE face ADD COLUMN ages BLOB;"
# The word approved for the photo's file name.
TAGS = "ALTER TABLE decision ADD COLUMN tag TEXT;"
# Every scan a crop fits, not only the first: one row means that it is known. ``digest``
# is of the scan's pixels, so that a moved scan isn't taken for a second one.
# A scan was searched for the crops numbered up to ``upto``; numbers aren't reused.
# ``meta`` has "linking" and the folder until the search of its scans is complete.
CANDIDATES = """
ALTER TABLE link RENAME TO first_link;
CREATE TABLE link (
    photo_id TEXT NOT NULL,
    scan TEXT NOT NULL,
    scan_date TEXT,
    x INTEGER NOT NULL,
    y INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    turns INTEGER NOT NULL,
    digest TEXT,
    PRIMARY KEY (photo_id, scan)
);
INSERT INTO link SELECT *, NULL FROM first_link;
INSERT INTO meta SELECT 'linking', '1' WHERE EXISTS (SELECT 1 FROM first_link);
DROP TABLE first_link;
CREATE TABLE link_crop (
    number INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id TEXT NOT NULL UNIQUE
);
CREATE TABLE link_scan (
    path TEXT PRIMARY KEY,
    stamp TEXT NOT NULL,
    upto INTEGER NOT NULL
);
"""
# The camera's model and serial number, NULL when it wrote none: a model alone doesn't
# say which camera it was. Files are read again for it.
DEVICES = """
ALTER TABLE file ADD COLUMN device TEXT;
UPDATE file SET stamp = '';
"""
# Whether a date was approved with many others, so that nobody looked at this photo.
BULK = "ALTER TABLE decision ADD COLUMN bulk INTEGER NOT NULL DEFAULT 0;"
# Older individual and migrated bulk approvals cannot be told apart. Leave recorded
# bulk approvals intact and require older dates matching the camera to be checked.
APPROVAL_PROVENANCE = (
    "UPDATE decision SET bulk = -1 WHERE status = 'dated' AND bulk = 0;"
)
# From version N to N + 1.
UPGRADES = {
    0: SCHEMA,
    1: DECISIONS,
    2: LINKS,
    3: STAMPS,
    4: BASIS,
    5: EVENTS,
    6: FACES,
    7: LIVES,
    8: SIDECARS,
    9: AGES,
    10: TAGS,
    11: CANDIDATES,
    12: DEVICES,
    13: BULK,
    14: APPROVAL_PROVENANCE,
}


def data_directory() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "descan"


def default_index_directory(photos: Path) -> Path:
    """Per-collection directory outside the photo folder."""
    digest = hashlib.sha256(os.fsencode(photos)).hexdigest()[:8]
    return data_directory() / f"{photos.name or 'root'}-{digest}"


def orphaned_indexes() -> list[Path]:
    """Photo folders that have an index but aren't there any more."""
    folders = []
    for path in sorted(data_directory().glob(f"*/{INDEX_NAME}")):
        try:
            with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
                row = db.execute(
                    "SELECT value FROM meta WHERE key = 'photos'"
                ).fetchone()
        except sqlite3.Error:  # not ours, or damaged
            continue
        if row and not Path(row[0]).exists():
            folders.append(Path(row[0]))
    return folders


def decided_files(index: Path | None = None) -> set[Path]:
    """Photos with a decision in any default index, plus a selected custom one."""

    def read(path: Path) -> set[Path]:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
            rows = db.execute("SELECT path FROM file JOIN decision USING (photo_id)")
            return {Path(row[0]).resolve() for row in rows}

    found: set[Path] = set()
    if index is not None:
        selected = index.expanduser().resolve()
        if selected.is_dir():
            selected /= INDEX_NAME
        found.update(read(selected))  # a requested index must not fail open
    for path in data_directory().glob(f"*/{INDEX_NAME}"):
        with suppress(sqlite3.Error):
            found.update(read(path))
    return found


def _has_decisions(directory: Path) -> bool:
    path = directory / INDEX_NAME
    if not path.exists():
        return False
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        # Tables with work in them, and the version that brought each.
        tables = {"decision": 2, "life": 8, "sidecar": 9}
        return any(
            db.execute(f"SELECT EXISTS (SELECT 1 FROM {table})").fetchone()[0]
            for table, since in tables.items()
            if version >= since
        )


def adopt_index(old: Path, new: Path) -> None:
    """Keep using the index of a photo folder that was moved."""
    source, target = default_index_directory(old), default_index_directory(new)
    if not (source / INDEX_NAME).exists():
        raise FileNotFoundError(f"No timeline index for {old}")
    if old.exists():
        raise ValueError(f"{old} still exists, so it wasn't moved")
    if target.exists():  # made by scanning the new folder before reading the advice
        if _has_decisions(target):
            raise ValueError(f"{new} already has an index with decisions: {target}")
        shutil.rmtree(target)
    source.rename(target)


def thumbnail_path(directory: Path, photo_id: str) -> Path:
    name = photo_id.replace(":", "-")
    return directory / "thumbs" / name[-2:] / f"{name}.jpg"


@contextmanager
def review_session(directory: Path) -> Iterator[None]:
    """
    Allow one review at a time: a second would save over the first's decisions.

    SQLite's own lock works on every system and goes away if the program dies.
    """
    lock = sqlite3.connect(directory / "review.lock", timeout=0, isolation_level=None)
    try:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            raise ValueError("A review of these photos is already open.") from error
        yield
    finally:
        lock.close()


def first_present(copies: list[Path]) -> Path:
    """A copy that is still there; else the first, whose absence is reported."""
    return next((path for path in copies if path.exists()), copies[0])


def stamp_path(directory: Path, photo_id: str) -> Path:
    """Picture of the printed date, so its reading can be checked."""
    name = photo_id.replace(":", "-")
    return directory / "stamps" / name[-2:] / f"{name}.jpg"


def open_index(
    directory: Path, create: bool = False, shared: bool = False
) -> sqlite3.Connection:
    """
    Open the index, or raise FileNotFoundError / ValueError.

    ``shared`` allows use from several threads; the caller must lock.
    """
    path = directory / INDEX_NAME
    if not create and not path.exists():
        raise FileNotFoundError(
            f"No timeline index at {path}; run `descan-timeline scan`"
        )
    if create:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    db = sqlite3.connect(path, check_same_thread=not shared)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version > SCHEMA_VERSION or (version == 0 and not create):
        db.close()
        raise ValueError(f"Unsupported timeline index version {version} at {path}")
    for step in range(version, SCHEMA_VERSION):
        db.executescript(
            f"BEGIN; {UPGRADES[step]} PRAGMA user_version = {step + 1}; COMMIT;"
        )
    return db


def known_scans(db: sqlite3.Connection) -> dict[str, str]:
    """The scan of each crop that fits only one, once all were searched."""
    if db.execute("SELECT 1 FROM meta WHERE key LIKE 'linking%'").fetchone():
        return {}
    return dict(
        db.execute(
            "SELECT photo_id, MIN(scan) FROM link GROUP BY photo_id HAVING COUNT(*) = 1"
        )
    )


@dataclass
class Written:
    """What descan put in a photo's sidecars, ever."""

    values: set[str] = field(default_factory=set)
    own: set[str] = field(default_factory=set)  # tag=value, there before descan

    def has(self, tag: str, value: str) -> bool:
        return value in self.values and f"{tag}={value}" not in self.own


def written_values(db: sqlite3.Connection) -> dict[str, Written]:
    """
    What was written for each photo, so that a scan doesn't take it for evidence.

    Undoing or correcting a date doesn't remove it from here: other software may still
    have it and save it again. darktable reads 1994 as January 1 and may save that.
    """
    found: dict[str, Written] = defaultdict(Written)
    first_of = first_photos(db)
    for row in db.execute("SELECT photo_id, date, place, own FROM sidecar"):
        span = parse_date(row["date"] or "")
        first = span.earliest.isoformat() if span else None
        written = found[first_of.get(row["photo_id"], row["photo_id"])]
        written.values |= {v for v in (row["date"], row["place"], first) if v}
        written.own |= set(json.loads(row["own"]))
    found |= {key: found[first] for key, first in first_of.items() if first in found}
    return dict(found)


def first_photos(db: sqlite3.Connection) -> dict[str, str]:
    """One id for all the pictures that had the same sidecar, one after another."""
    parent: dict[str, str] = {}

    def top(key: str) -> str:
        while parent.get(key, key) != key:
            key = parent[key]
        return key

    for photo_id, was in db.execute("SELECT photo_id, was FROM became ORDER BY rowid"):
        parent.setdefault(photo_id, photo_id)
        parent[top(photo_id)] = top(was)
    return {key: top(key) for key in parent}


@dataclass
class Journal:
    """Whose sidecar a file is, by where and when descan wrote it."""

    written: dict[str, Written] = field(default_factory=dict)
    at: dict[str, str] = field(default_factory=dict)  # by path
    # By modification time: the digest and the photo.
    made: dict[int, tuple[str, str]] = field(default_factory=dict)


def read_journal(db: sqlite3.Connection) -> Journal:
    journal = Journal(written_values(db))
    for row in db.execute(
        "SELECT photo_id, path, stamp, digest FROM sidecar ORDER BY id"
    ):
        journal.at[row["path"]] = row["photo_id"]
        if row["stamp"] is not None:
            journal.made[row["stamp"]] = row["digest"], row["photo_id"]
    return journal
