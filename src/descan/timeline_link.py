"""
``descan timeline link``: find which scan each crop was cut from.

Crops are exact copies of scan pixels, possibly rotated by quarter turns. So one
textured strip of 32 pixels per crop is hashed and looked up at every position of
every scan, and each hit is confirmed by comparing the whole crop. Renames and
trims don't matter; edited or JPEG-recompressed crops won't match.
"""

from __future__ import annotations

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
from descan.timeline_scan import is_utf8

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


def crop_strips(photo_id: str, path: Path) -> list[tuple[int, Strip]]:
    try:
        crop = read_image(path)
    except (OSError, ValueError):
        return []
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


def link(db: sqlite3.Connection, scans_directory: Path) -> dict[str, int]:
    """Link crops that have no scan, or whose scan is gone. Commits per scan."""
    known = db.execute("SELECT photo_id, scan FROM link").fetchall()
    done = {row["photo_id"] for row in known if Path(row["scan"]).exists()}
    waiting = db.execute(
        "SELECT photo_id, MIN(path) AS path FROM file "
        "GROUP BY photo_id HAVING MAX(has_exposure) = 0 ORDER BY path"
    ).fetchall()
    crops = [
        (row["photo_id"], Path(row["path"]))
        for row in waiting
        if row["photo_id"] not in done
        and Path(row["path"]).suffix.lower() in SUPPORTED_EXTENSIONS
    ]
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
    quiet = not sys.stderr.isatty()
    workers = min(8, os.cpu_count() or 1)  # large scans take a lot of memory
    linked = 0

    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        read = pool.map(lambda crop: crop_strips(*crop), crops)
        strips = [
            strip
            for found in tqdm(read, total=len(crops), unit="crop", disable=quiet)
            for strip in found
        ]
        if strips:
            table = StripTable(strips)
            dates = read_dates([scan.resolve() for scan in scans])

            def search(path: Path) -> list[Link]:
                try:
                    return table.search(read_image(path))
                except (OSError, ValueError) as error:
                    logging.warning("%s: %s", path.name, error)
                    return []

            # In scan order, so a crop found in two scans always gets the first.
            results = zip(scans, pool.map(search, scans), strict=True)
            for path, links in tqdm(
                results, total=len(scans), unit="scan", disable=quiet
            ):
                with db:
                    for item in links:
                        if item.photo_id in done:
                            continue
                        done.add(item.photo_id)
                        linked += 1
                        db.execute(
                            "INSERT OR REPLACE INTO link "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                item.photo_id,
                                str(path),
                                dates.get(path.resolve()),
                                item.x,
                                item.y,
                                item.width,
                                item.height,
                                item.turns,
                            ),
                        )
    finally:
        pool.shutdown(cancel_futures=True)
    return {
        "linked": linked,
        "missing": len(crops) - linked,
        "scans": len(scans),
        "total": db.execute("SELECT COUNT(*) FROM link").fetchone()[0],
    }
