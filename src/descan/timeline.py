#!/usr/bin/env python3
"""
Work out when each photo in a collection was taken.

    descan-timeline scan ~/Photos      # index dates and thumbnails
    descan-timeline report ~/Photos    # contact sheets of what was found

Never writes to photos or sidecars. The index lives outside the photo folder
(``~/.local/share/descan/`` unless ``--index`` is given) and stays on this machine.
"""

from __future__ import annotations

import argparse
import logging
import shlex
import shutil
import sqlite3
import sys
import webbrowser
from datetime import date
from pathlib import Path

from descan.exiftool import ExiftoolError
from descan.timeline_index import (
    INDEX_NAME,
    adopt_index,
    default_index_directory,
    open_index,
    orphaned_indexes,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Work out when each photo in a collection was taken."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("photos", type=Path, help="Folder of photos (recursive).")
    common.add_argument(
        "--index",
        type=Path,
        default=None,
        metavar="DIR",
        help="Index directory. Default: one per folder in ~/.local/share/descan/.",
    )

    scan = commands.add_parser(
        "scan",
        parents=[common],
        help="Index date evidence and thumbnails; re-run to update.",
    )
    scan.add_argument(
        "--moved-from",
        type=Path,
        default=None,
        metavar="OLD",
        help="The photo folder used to be here: keep its index and decisions.",
    )
    report = commands.add_parser(
        "report",
        parents=[common],
        help="Write HTML contact sheets of the date evidence.",
    )
    report.add_argument("--open", action="store_true", help="Open it in a browser.")
    return parser.parse_args()


def run_scan(photos: Path, directory: Path, moved_from: Path | None) -> int:
    from descan.timeline_scan import scan

    if not shutil.which("exiftool"):
        logging.error("exiftool not found on PATH")
        return 2
    if directory.is_relative_to(photos):
        logging.error("The index can't be inside the photo folder.")
        return 2
    if moved_from:
        if directory != default_index_directory(photos):
            logging.error("With --index, the index doesn't need --moved-from.")
            return 2
        adopt_index(moved_from.expanduser().resolve(), photos)
    if not (directory / INDEX_NAME).exists():
        for old in orphaned_indexes():
            logging.warning(
                "There is an index for %s, which is gone. If that folder is now %s, "
                "run: descan-timeline scan %s --moved-from %s",
                old,
                photos,
                shlex.quote(str(photos)),
                shlex.quote(str(old)),
            )
    db = open_index(directory, create=True)
    try:
        counts = scan(db, photos, directory)
    except KeyboardInterrupt:
        logging.warning("Interrupted; run the same command again to resume.")
        return 130
    finally:
        db.close()
    logging.info(
        "%(files)d file(s), %(photos)d distinct photo(s): %(read)d read, "
        "%(removed)d removed, %(unreadable)d without a thumbnail, "
        "%(skipped)d left out",
        counts,
    )
    logging.info("Index: %s", directory)
    return 0


def run_report(directory: Path, open_browser: bool) -> int:
    from descan.timeline_report import write_report

    db = open_index(directory)
    try:
        first = write_report(db, directory, date.today())
    finally:
        db.close()
    logging.info("Report: %s", first)
    if open_browser:
        webbrowser.open(first.as_uri())
    return 0


def main() -> int:
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    photos = args.photos.expanduser().resolve()
    if not photos.is_dir():
        logging.error("Not a directory: %s", photos)
        return 2
    directory = (args.index or default_index_directory(photos)).expanduser().resolve()
    try:
        if args.command == "report":
            return run_report(directory, args.open)
        return run_scan(photos, directory, args.moved_from)
    except (OSError, ValueError, sqlite3.Error, ExiftoolError) as error:
        logging.error("%s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
