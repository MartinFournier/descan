"""
``descan timeline link``: find which scan each crop was cut from.

Crops are exact copies of scan pixels, possibly rotated by quarter turns. So one
textured strip of 32 pixels per crop is hashed and looked up at every position of
every scan, and each hit is confirmed by comparing the whole crop. Renames and
trims don't matter; edited or JPEG-recompressed crops won't match.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from descan.imageio import SUPPORTED_EXTENSIONS, find_input_files, read_image
from descan.orient import rotate_right_angle
from descan.rename_photos import read_dates
from descan.timeline_scan import file_stamp, is_utf8

STRIP = 32  # pixels; a power of two
MIN_CONTRAST = 3.0  # flatter strips would match blank paper everywhere
MAX_HITS = 64  # per crop and scan
BLOCK_ROWS = 256
FILTER_BITS = 24
MULTIPLIERS = [
    np.uint64(value)
    for value in (
        0x9E3779B97F4A7C15,
        0xC2B2AE3D27D4EB4F,
        0x165667B19E3779F9,
        0xD6E8FEB86659FD93,
        0xA0761D6478BD642F,
    )
]


@dataclass(frozen=True)
class Strip:
    photo_id: str
    path: Path
    turns: int  # clockwise quarter turns applied after cutting
    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class Link:
    photo_id: str
    x: int
    y: int
    width: int
    height: int
    turns: int


def strip_hashes(rows: np.ndarray) -> np.ndarray:
    """Hash every horizontal run of STRIP pixels; shape (rows, width - 31)."""
    values = rows.astype(np.uint64)
    packed = values[..., 0] | values[..., 1] << np.uint64(8)
    packed |= values[..., 2] << np.uint64(16)
    span = 1
    for multiplier in MULTIPLIERS:  # overflow wraps, as intended
        packed = packed[:, :-span] * multiplier + packed[:, span:]
        packed ^= packed >> np.uint64(29)
        span *= 2
    return packed


def best_strip(image: np.ndarray) -> tuple[int, int] | None:
    """Position of the most textured strip away from the edges."""
    height, width = image.shape[:2]
    if width < STRIP * 2 or height < 8:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rows = np.unique(np.linspace(height * 0.2, height * 0.8, 40).astype(int))
    count = width // STRIP
    parts = gray[rows, : count * STRIP].reshape(len(rows), count, STRIP)
    contrast = parts.std(axis=2)
    row, column = np.unravel_index(int(contrast.argmax()), contrast.shape)
    if contrast[row, column] < MIN_CONTRAST:
        return None
    return int(column) * STRIP, int(rows[row])


def crop_strips(photo_id: str, path: Path) -> list[tuple[int, Strip]] | None:
    """What to look for, if anything; None when the crop can't be read."""
    try:
        crop = read_image(path)
    except (OSError, ValueError):
        return None
    found = []
    for turns in range(4):
        original = rotate_right_angle(crop, -turns)
        position = best_strip(original)
        if position:
            x, y = position
            value = int(strip_hashes(original[y : y + 1, x : x + STRIP])[0, 0])
            height, width = original.shape[:2]
            found.append((value, Strip(photo_id, path, turns, x, y, width, height)))
    return found


class StripTable:
    def __init__(self, strips: list[tuple[int, Strip]]) -> None:
        self.strips: dict[int, list[Strip]] = defaultdict(list)
        for value, strip in strips:
            self.strips[value].append(strip)
        self.values = np.array(sorted(self.strips), dtype=np.uint64)
        # Cheap first pass, so almost no pixel needs the exact lookup.
        self.maybe = np.zeros(1 << FILTER_BITS, dtype=bool)
        self.maybe[self.values >> np.uint64(64 - FILTER_BITS)] = True

    def search(self, scan: np.ndarray) -> list[Link]:
        scan_height, scan_width = scan.shape[:2]
        links: dict[str, Link] = {}
        tries: dict[Strip, int] = defaultdict(int)
        if scan_width < STRIP:
            return []
        for top in range(0, scan_height, BLOCK_ROWS):
            hashes = strip_hashes(scan[top : top + BLOCK_ROWS])
            rows, columns = np.nonzero(
                self.maybe[hashes >> np.uint64(64 - FILTER_BITS)]
            )
            values = hashes[rows, columns]
            exact = np.isin(values, self.values)
            for row, column, value in zip(
                rows[exact], columns[exact], values[exact], strict=True
            ):
                for strip in self.strips[int(value)]:
                    x, y = int(column) - strip.x, top + int(row) - strip.y
                    if (
                        strip.photo_id in links
                        or x < 0
                        or y < 0
                        or x + strip.width > scan_width
                        or y + strip.height > scan_height
                        # A copy of the scan isn't a crop of it.
                        or strip.width * strip.height == scan_width * scan_height
                        or tries[strip] >= MAX_HITS
                    ):
                        continue
                    tries[strip] += 1
                    if confirm(scan, strip, x, y):
                        links[strip.photo_id] = Link(
                            strip.photo_id, x, y, strip.width, strip.height, strip.turns
                        )
        return list(links.values())


def confirm(scan: np.ndarray, strip: Strip, x: int, y: int) -> bool:
    crop = rotate_right_angle(read_image(strip.path), -strip.turns)
    return np.array_equal(scan[y : y + strip.height, x : x + strip.width], crop)


def _number_crops(db: sqlite3.Connection, crops: list[str]) -> dict[str, int]:
    """Number crops in the order they came. One that was away counts as new."""
    known = dict(db.execute("SELECT photo_id, number FROM link_crop"))
    gone = known.keys() - set(crops)
    db.executemany("DELETE FROM link_crop WHERE photo_id = ?", [(x,) for x in gone])
    db.executemany(
        "INSERT INTO link_crop (photo_id) VALUES (?)",
        [(crop,) for crop in crops if crop not in known],
    )
    return dict(db.execute("SELECT photo_id, number FROM link_crop"))


def _linked(db: sqlite3.Connection) -> set[str]:
    """Crops with a scan that is still there."""
    rows = db.execute("SELECT photo_id, scan FROM link").fetchall()
    there = {scan for scan in {row["scan"] for row in rows} if Path(scan).exists()}
    return {row["photo_id"] for row in rows if row["scan"] in there}


def _drop_missing_scans(db: sqlite3.Connection, scans_directory: Path) -> None:
    """
    Forget scans that are gone, where the crop has another.

    Only those deleted from the folder just searched, and those that moved: a drive
    that isn't connected doesn't make another scan the right one.
    """
    found: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for row in db.execute("SELECT photo_id, scan, digest FROM link"):
        found[row["photo_id"]].append(row)
    paths = {row["scan"] for rows in found.values() for row in rows}
    there = {path for path in paths if Path(path).exists()}
    dropped = []
    for photo_id, rows in found.items():
        kept = {row["digest"] for row in rows if row["scan"] in there}
        dropped += [
            (photo_id, row["scan"])
            for row in rows
            if kept
            and row["scan"] not in there
            and (
                row["digest"] is None
                or row["digest"] in kept
                or Path(row["scan"]).is_relative_to(scans_directory)
            )
        ]
    db.executemany("DELETE FROM link WHERE photo_id = ? AND scan = ?", dropped)
    # Searched again if they come back.
    db.executemany(
        "DELETE FROM link_scan WHERE path = ?", {(scan,) for _, scan in dropped}
    )


def link(db: sqlite3.Connection, scans_directory: Path) -> dict[str, int]:
    """
    Find every scan each crop fits. Commits per scan, so it can be resumed.

    Only what is new is searched: new crops in all scans, and all crops in new scans.
    """
    rows = db.execute(
        "SELECT photo_id, MIN(path) AS path FROM file "
        "GROUP BY photo_id HAVING MAX(has_exposure) = 0 ORDER BY path"
    ).fetchall()
    crops = {
        row["photo_id"]: Path(row["path"])
        for row in rows
        if Path(row["path"]).suffix.lower() in SUPPORTED_EXTENSIONS
    }
    before = _linked(db)
    scans = []
    for scan in find_input_files(scans_directory, True):
        if is_utf8(scan):
            scans.append(scan)
        else:
            name = os.fsencode(scan).decode(errors="replace")
            logging.warning(
                "%s: left out (its name isn't valid UTF-8, so give it another name)",
                name,
            )
    with db:
        numbers = _number_crops(db, list(crops))
    last = max(numbers.values(), default=0)
    searched = {
        row["path"]: (row["stamp"], row["upto"])
        for row in db.execute("SELECT * FROM link_scan")
    }
    waiting: list[tuple[Path, str, int]] = []  # scan, its stamp, crops done
    obsolete = []
    pending = False
    for scan in scans:
        try:
            stamp = file_stamp(scan, None)
        except OSError as error:
            logging.warning("%s: %s", scan.name, error)
            obsolete.append((str(scan),))
            pending = True
            continue
        known, upto = searched.get(str(scan), ("", 0))
        if known != stamp:
            obsolete.append((str(scan),))
            upto = 0
        if not upto or upto < last:
            waiting.append((scan, stamp, upto))
    unfinished = f"linking {scans_directory}"
    quiet = not sys.stderr.isatty()
    workers = min(8, os.cpu_count() or 1)  # large scans take a lot of memory

    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        if waiting or pending:
            with db:
                db.execute("INSERT OR REPLACE INTO meta VALUES (?, '1')", (unfinished,))
                db.executemany("DELETE FROM link WHERE scan = ?", obsolete)
                db.executemany("DELETE FROM link_scan WHERE path = ?", obsolete)
        needed = min((upto for *_, upto in waiting), default=last)
        reading = [item for item in crops.items() if numbers[item[0]] > needed]
        strips: list[tuple[int, Strip]] = []
        unread = []
        for (photo_id, _), found in zip(
            reading,
            tqdm(
                pool.map(lambda crop: crop_strips(*crop), reading),
                total=len(reading),
                unit="crop",
                disable=quiet,
            ),
            strict=True,
        ):
            if found is None:
                unread.append((photo_id,))
            else:
                strips += found
        with db:  # they get a new number, so that they are tried again
            db.executemany("DELETE FROM link_crop WHERE photo_id = ?", unread)
        tables = {
            done: StripTable([s for s in strips if numbers[s[1].photo_id] > done])
            for done in {upto for *_, upto in waiting}
        }
        dates = read_dates([scan.resolve() for scan, *_ in waiting]) if strips else {}

        def search(item: tuple[Path, str, int]) -> tuple[list[Link], str | None] | None:
            path, _, done = item
            if not tables[done].strips:
                return [], None
            try:
                image = read_image(path)
            except (OSError, ValueError) as error:
                logging.warning("%s: %s", path.name, error)
                return None
            links = tables[done].search(image)
            if not links:
                return [], None
            digest = hashlib.sha256(str(image.shape).encode())
            digest.update(np.ascontiguousarray(image).data)
            return links, digest.hexdigest()

        results = zip(waiting, pool.map(search, waiting), strict=True)
        for (path, stamp, _), result in tqdm(
            results, total=len(waiting), unit="scan", disable=quiet
        ):
            if result is None:
                pending = True
                continue
            links, digest = result
            with db:
                db.executemany(
                    "INSERT OR REPLACE INTO link VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            item.photo_id,
                            str(path),
                            dates.get(path.resolve()),
                            item.x,
                            item.y,
                            item.width,
                            item.height,
                            item.turns,
                            digest,
                        )
                        for item in links
                    ],
                )
                db.execute(
                    "INSERT OR REPLACE INTO link_scan VALUES (?, ?, ?)",
                    (str(path), stamp, last),
                )
    finally:
        pool.shutdown(cancel_futures=True)
    if not pending:
        with db:
            if scans:
                _drop_missing_scans(db, scans_directory)
            db.execute("DELETE FROM meta WHERE key IN ('linking', ?)", (unfinished,))
    for (key,) in db.execute("SELECT key FROM meta WHERE key LIKE 'linking %'"):
        logging.warning(
            "No photo's scan counts as known until link has finished with %s too",
            key.partition(" ")[2],
        )
    fits = dict(db.execute("SELECT photo_id, COUNT(*) FROM link GROUP BY photo_id"))
    return {
        "linked": len(crops.keys() & _linked(db) - before),
        "missing": len(crops.keys() - fits.keys()),
        "unclear": sum(fits.get(photo_id, 0) > 1 for photo_id in crops),
        "scans": len(scans),
        "total": len(fits),
    }
