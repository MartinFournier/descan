"""SQLite index behind ``descan timeline``."""

from __future__ import annotations

import hashlib
import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

INDEX_NAME = "index.sqlite"
SCHEMA_VERSION = 1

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


def adopt_index(old: Path, new: Path) -> None:
    """Keep using the index of a photo folder that was moved."""
    source, target = default_index_directory(old), default_index_directory(new)
    if not (source / INDEX_NAME).exists():
        raise FileNotFoundError(f"No timeline index for {old}")
    if old.exists():
        raise ValueError(f"{old} still exists, so it wasn't moved")
    if target.exists():  # made by scanning the new folder before reading the advice
        shutil.rmtree(target)
    source.rename(target)


def thumbnail_path(directory: Path, photo_id: str) -> Path:
    name = photo_id.replace(":", "-")
    return directory / "thumbs" / name[-2:] / f"{name}.jpg"


def open_index(directory: Path, create: bool = False) -> sqlite3.Connection:
    """Open the index, or raise FileNotFoundError / ValueError."""
    path = directory / INDEX_NAME
    if not create and not path.exists():
        raise FileNotFoundError(
            f"No timeline index at {path}; run `descan-timeline scan`"
        )
    if create:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    version = db.execute("PRAGMA user_version").fetchone()[0]
    if version == 0 and create:
        db.executescript(f"{SCHEMA}\nPRAGMA user_version = {SCHEMA_VERSION};")
    elif version != SCHEMA_VERSION:
        db.close()
        raise ValueError(f"Unsupported timeline index version {version} at {path}")
    return db
