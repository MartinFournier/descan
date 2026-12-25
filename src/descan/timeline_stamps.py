"""``descan timeline stamps``: read dates printed on the photos themselves."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from tqdm import tqdm

from descan.orient import rotate_right_angle
from descan.stamps import Stamp, find_stamp
from descan.timeline_evidence import assess, load_photos
from descan.timeline_index import first_present, stamp_path
from descan.timeline_scan import encode_jpeg, load_upright, write_thumbnail

READER = 1  # raise when stamps.py improves, so photos are read again
CROP_SIZE = 480


def read_stamp(path: Path) -> tuple[Stamp | None, bytes | None]:
    """The stamp and an upright picture of it, with some surroundings."""
    image = load_upright(path)
    stamp = find_stamp(image)
    if stamp is None:
        return None, None
    x, y, width, height = stamp.box
    margin = round(min(width, height) * 0.5)
    crop = image[
        max(0, y - margin) : y + height + margin,
        max(0, x - margin) : x + width + margin,
    ]
    return stamp, encode_jpeg(rotate_right_angle(crop, stamp.turns), CROP_SIZE)


def read_stamps(
    db: sqlite3.Connection, directory: Path, everything: bool = False
) -> dict[str, int]:
    """Read photos not read yet; skips trusted camera dates. Commits per photo."""
    done = {
        row["photo_id"]
        for row in db.execute("SELECT photo_id FROM stamp WHERE reader = ?", (READER,))
    }
    today = date.today()
    waiting = [
        photo
        for photo in load_photos(db)
        if photo.id not in done
        and (everything or assess(photo, today).group != "camera")
    ]
    counts = {"read": 0, "found": 0, "unreadable": 0}

    def work(path: Path) -> tuple[Stamp | None, bytes | None] | Exception:
        try:
            return read_stamp(path)
        except Exception as error:  # one bad file must not stop the rest
            return error

    # Each worker holds both networks and a full-size photo.
    pool = ThreadPoolExecutor(max_workers=max(1, min(4, (os.cpu_count() or 1) // 2)))
    try:
        paths = [first_present(photo.paths) for photo in waiting]
        results = pool.map(work, paths)
        for photo, result in tqdm(
            zip(waiting, results, strict=True),
            total=len(waiting),
            unit="photo",
            disable=not sys.stderr.isatty(),
        ):
            if isinstance(result, Exception):
                logging.warning("%s: %s", photo.paths[0], result)
                counts["unreadable"] += 1
                continue
            stamp, picture = result
            if picture:
                write_thumbnail(stamp_path(directory, photo.id), picture)
            with db:
                db.execute(
                    "INSERT OR REPLACE INTO stamp VALUES (?, ?, ?, ?, ?)",
                    (
                        photo.id,
                        READER,
                        stamp.text if stamp else None,
                        stamp.score if stamp else None,
                        json.dumps(stamp.dates if stamp else ()),
                    ),
                )
            counts["read"] += 1
            counts["found"] += stamp is not None
    finally:
        pool.shutdown(cancel_futures=True)
    return counts
