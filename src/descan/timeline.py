#!/usr/bin/env python3
"""
Work out when each photo in a collection was taken.

    descan-timeline build ~/Photos --scans ~/Scans  # all of the below, then review

    descan-timeline scan ~/Photos      # index dates and thumbnails
    descan-timeline link ~/Photos ~/Scans  # find each crop's scan (optional)
    descan-timeline stamps ~/Photos    # read dates printed on the photos
    descan-timeline events ~/Photos    # find photos of the same scene
    descan-timeline faces ~/Photos     # find faces, to follow one person
    descan-timeline report ~/Photos    # contact sheets of what was found

Then ``review`` to decide dates in a browser, ``export`` to save them as a plan, and
``write`` to put them in ``.xmp`` sidecars. Only ``write --apply`` changes sidecars,
and nothing ever changes a photo. The index lives outside the photo folder
(``~/.local/share/descan/`` unless ``--index`` is given) and stays on this machine.
"""

from __future__ import annotations

import argparse
import logging
import shlex
import shutil
import socket
import sqlite3
import sys
import webbrowser
from collections.abc import Callable
from datetime import date
from pathlib import Path

from descan.exiftool import ExiftoolError
from descan.timeline_index import (
    INDEX_NAME,
    adopt_index,
    default_index_directory,
    open_index,
    orphaned_indexes,
    review_session,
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

    serving = argparse.ArgumentParser(add_help=False)
    serving.add_argument("--port", type=int, default=0, help="Default: any free port.")
    serving.add_argument(
        "--no-open", action="store_true", help="Print the address, don't open it."
    )
    serving.add_argument(
        "--tag-people",
        action="store_true",
        help="Also suggest people's names as file name tags.",
    )

    build = commands.add_parser(
        "build",
        parents=[common, serving],
        help="Run every step below that finds dates, then open the review.",
    )
    build.add_argument(
        "--scans",
        type=Path,
        default=None,
        metavar="DIR",
        help="Folder of original scans, to find which one each crop was cut from.",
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
    link = commands.add_parser(
        "link",
        parents=[common],
        help="Find which scan each crop was cut from.",
    )
    link.add_argument("scans", type=Path, help="Folder of original scans (recursive).")

    stamps = commands.add_parser(
        "stamps",
        parents=[common],
        help="Read dates printed on the photos (OCR, on this machine).",
    )
    stamps.add_argument(
        "--all",
        action="store_true",
        help="Also read photos that already have a consistent camera date.",
    )

    commands.add_parser(
        "events",
        parents=[common],
        help="Find photos of the same scene, to date them together.",
    )
    commands.add_parser(
        "faces",
        parents=[common],
        help="Find faces, to follow one person through the years.",
    )

    report = commands.add_parser(
        "report",
        parents=[common],
        help="Write HTML contact sheets of the date evidence.",
    )
    report.add_argument("--open", action="store_true", help="Open it in a browser.")
    commands.add_parser(
        "review",
        parents=[common, serving],
        help="Decide dates in a browser page served to this machine only.",
    )

    export = commands.add_parser(
        "export", parents=[common], help="Write the decisions to a plan file."
    )
    export.add_argument(
        "--output",
        type=Path,
        default=None,
        metavar="FILE",
        help="Default: plan.json in the index directory.",
    )

    write = commands.add_parser(
        "write",
        parents=[common],
        help="Save approved dates in .xmp sidecars. Without --apply, only list them.",
    )
    write.add_argument("--apply", action="store_true", help="Really do it.")
    write.add_argument(
        "--places",
        action="store_true",
        help="Also save the coordinates of life events, for photos without any.",
    )
    write.add_argument(
        "--undo",
        action="store_true",
        help="Put the sidecars back as they were instead (also needs --apply).",
    )
    write.add_argument(
        "--originals",
        type=Path,
        default=None,
        metavar="DIR",
        help="Only copy what the sidecars held before each write to an empty folder.",
    )
    args = parser.parse_args()
    if (
        args.command == "write"
        and args.originals
        and (args.apply or args.undo or args.places)
    ):
        parser.error("--originals only copies files; use it on its own")
    return args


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


def run_link(directory: Path, scans: Path) -> int:
    from descan.timeline_link import link

    if not scans.is_dir():
        logging.error("Not a directory: %s", scans)
        return 2
    db = open_index(directory)
    try:
        counts = link(db, scans)
    except KeyboardInterrupt:
        logging.warning(
            "Interrupted; run the same command again to resume. Until it is done, "
            "no photo's scan counts as known."
        )
        return 130
    finally:
        db.close()
    logging.info(
        "%(linked)d crop(s) newly linked across %(scans)d scan(s), %(total)d in all; "
        "%(missing)d photo(s) without camera settings not found in any scan, "
        "%(unclear)d found in several, so their scan isn't known",
        counts,
    )
    return 0


def run_stamps(directory: Path, everything: bool) -> int:
    from descan.models import require
    from descan.timeline_stamps import read_stamps

    require("stamps")
    db = open_index(directory)
    try:
        counts = read_stamps(db, directory, everything)
    except KeyboardInterrupt:
        logging.warning("Interrupted; run the same command again to resume.")
        return 130
    finally:
        db.close()
    logging.info(
        "%(read)d photo(s) read, %(found)d with a printed date, "
        "%(unreadable)d unreadable. Check the readings in review.",
        counts,
    )
    return 0


def run_events(directory: Path) -> int:
    from descan.models import require
    from descan.timeline_events import find_events

    (model,) = require("events")
    db = open_index(directory)
    try:
        counts = find_events(db, directory, model)
    except KeyboardInterrupt:
        logging.warning("Interrupted; run the same command again to resume.")
        return 130
    finally:
        db.close()
    logging.info(
        "%(described)d new photo(s), %(pairs)d pair(s) compared. In all, %(scenes)d "
        "pair(s) show the same scene, %(copies)d of them almost the same picture.",
        counts,
    )
    return 0


def run_faces(directory: Path) -> int:
    from descan.models import require
    from descan.timeline_faces import read_faces

    model = require("faces")[0]
    db = open_index(directory)
    try:
        with review_session(directory):  # it may renumber confirmed faces
            counts = read_faces(db, model)
    except KeyboardInterrupt:
        logging.warning("Interrupted; run the same command again to resume.")
        return 130
    finally:
        db.close()
    logging.info(
        "%(read)d photo(s) read, %(unreadable)d unreadable. In all, %(faces)d face(s) "
        "in %(photos)d photo(s). Open a photo in review to pick the person.",
        counts,
    )
    return 0


def run_report(photos: Path, directory: Path, open_browser: bool) -> int:
    from descan.timeline_report import write_report

    db = open_index(directory)
    try:
        first = write_report(db, directory, photos, date.today())
    finally:
        db.close()
    logging.info("Report: %s", first)
    if open_browser:
        webbrowser.open(first.as_uri())
    return 0


def run_review(
    photos: Path,
    directory: Path,
    port: int,
    open_browser: bool,
    tag_people: bool = False,
) -> int:
    from descan.timeline_review import Review, make_server

    db = open_index(directory, shared=True)
    try:
        with review_session(directory):
            review = Review(db, directory, photos, tag_people)
            server, address = make_server(review, port)
            logging.info(
                "Review at %s\nDecisions save as you go. Ctrl-C to stop.", address
            )
            if open_browser:
                webbrowser.open(address)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                logging.info("Stopped.")
            finally:
                server.server_close()
    finally:
        db.close()
    return 0


def run_export(photos: Path, directory: Path, output: Path | None) -> int:
    from descan.timeline_clock import hold_doubted
    from descan.timeline_evidence import load_photos
    from descan.timeline_plan import load_decisions, looks_like_plan, write_plan

    db = open_index(directory)
    try:
        names: dict[str, str] = {}
        for row in db.execute("SELECT photo_id, path FROM file ORDER BY path"):
            path = Path(row["path"])
            shown = path.relative_to(photos) if path.is_relative_to(photos) else path
            names.setdefault(row["photo_id"], shown.as_posix())
        target = (output or directory / "plan.json").expanduser().resolve()
        if target.is_relative_to(photos):
            raise ValueError("The plan can't be written inside the photo folder.")
        if output and target.exists() and not looks_like_plan(target):
            raise ValueError(f"{target} exists and isn't a plan, so it was left alone.")
        decisions = load_decisions(db)
        if not any(d.settled for d in decisions.values()):
            raise ValueError("There are no decisions to export yet; run `review`")
        known = {photo.id: photo for photo in load_photos(db)}
        kept = hold_doubted(known, decisions, date.today())
        count = write_plan(target, kept, names)
    finally:
        db.close()
    logging.info("Wrote %d decision(s) to %s", count, target)
    return 0


def open_index_of(photos: Path, directory: Path) -> sqlite3.Connection:
    """The index, if it is that folder's: its paths are where sidecars get written."""
    db = open_index(directory)
    row = db.execute("SELECT value FROM meta WHERE key = 'photos'").fetchone()
    if row and row[0] != str(photos):
        db.close()
        raise ValueError(
            f"That index is for {row[0]}, not {photos}. If the folder was moved, run "
            "scan first."
        )
    return db


def run_write(
    photos: Path,
    directory: Path,
    apply: bool,
    places: bool,
    put_back: bool,
    originals: Path | None,
) -> int:
    from descan.safe_rename import RenameError, only_run, unfinished
    from descan.timeline_write import (
        export_originals,
        plan_changes,
        undo,
        withdraw,
        write_changes,
    )

    if originals:
        if originals.is_relative_to(photos):
            raise ValueError("The originals can't go inside the photo folder.")
        db = open_index_of(photos, directory)
        try:
            count = export_originals(db, originals)
        finally:
            db.close()
        logging.info("%d saved sidecar(s) copied to %s", count, originals)
        return 0
    if problem := unfinished(photos, True):
        logging.error("%s", problem)
        return 2
    db = open_index_of(photos, directory)
    failed = 0
    try:
        with review_session(directory), only_run(photos):
            if put_back:
                done, failed = undo(db, apply)
                verb = "put back" if apply else "to put back"
            else:
                taken, failed = withdraw(db, apply)
                changes, skipped = plan_changes(db, places)
                done, left = write_changes(db, changes, apply)
                failed += left
                for reason, count in skipped.items():
                    logging.info("Left out: %s (%d)", reason, count)
                verb = "written" if apply else "to write"
                if taken:
                    verb += (
                        f", {taken} old date(s) {'' if apply else 'to be '}taken out"
                    )
    except RenameError as error:
        logging.error("%s", error)
        return 2
    except KeyboardInterrupt:
        logging.warning("Interrupted; the sidecars written so far can be undone.")
        return 130
    finally:
        db.close()
    logging.info("%d sidecar(s) %s", done, verb)
    if not apply:
        logging.info("Nothing was changed. Add --apply to do it.")
    return 1 if failed else 0


def run_build(
    photos: Path,
    directory: Path,
    scans: Path | None,
    port: int,
    open_browser: bool,
    tag_people: bool = False,
) -> int:
    """Every step in order. Each skips what it did before, so a rerun resumes."""
    from descan.models import MODELS, ModelMissing, require

    # It can take hours, so what would stop a later step is checked first.
    if scans and not scans.is_dir():
        logging.error("Not a directory: %s", scans)
        return 2
    try:
        for command in MODELS:
            require(command)
    except ModelMissing as error:
        reason = str(error).partition(". Run")[0]
        logging.error("%s. Run this once: descan-fetch-models", reason)
        return 2
    if directory.is_relative_to(photos):  # before anything is written in it
        logging.error("The index can't be inside the photo folder.")
        return 2
    try:
        socket.create_server(("127.0.0.1", port)).close()
    except (OSError, OverflowError) as error:
        logging.error("Can't use --port %d: %s", port, error)
        return 2
    if directory.exists():
        with review_session(directory):
            pass

    steps: list[tuple[str, Callable[[], int]]] = [
        ("Reading dates", lambda: run_scan(photos, directory, None)),
        ("Reading printed dates", lambda: run_stamps(directory, False)),
        ("Matching photos of the same scene", lambda: run_events(directory)),
        ("Finding faces", lambda: run_faces(directory)),
    ]
    if scans:
        steps.insert(1, ("Finding scans", lambda: run_link(directory, scans)))
    for number, (title, step) in enumerate(steps, 1):
        logging.info("\n%d/%d %s", number, len(steps), title)
        status = step()
        if status:
            return status
    logging.info("")
    return run_review(photos, directory, port, open_browser, tag_people)


def main() -> int:
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    photos = args.photos.expanduser().resolve()
    if not photos.is_dir():
        logging.error("Not a directory: %s", photos)
        return 2
    directory = (args.index or default_index_directory(photos)).expanduser().resolve()
    try:
        if args.command == "build":
            scans = args.scans.expanduser().resolve() if args.scans else None
            return run_build(
                photos,
                directory,
                scans,
                args.port,
                not args.no_open,
                args.tag_people,
            )
        if args.command == "link":
            return run_link(directory, args.scans.expanduser().resolve())
        if args.command == "stamps":
            return run_stamps(directory, args.all)
        if args.command == "faces":
            return run_faces(directory)
        if args.command == "events":
            return run_events(directory)
        if args.command == "report":
            return run_report(photos, directory, args.open)
        if args.command == "review":
            return run_review(
                photos, directory, args.port, not args.no_open, args.tag_people
            )
        if args.command == "export":
            return run_export(photos, directory, args.output)
        if args.command == "write":
            saved = args.originals.expanduser().resolve() if args.originals else None
            return run_write(
                photos, directory, args.apply, args.places, args.undo, saved
            )
        return run_scan(photos, directory, args.moved_from)
    except (OSError, ValueError, OverflowError, sqlite3.Error, ExiftoolError) as error:
        logging.error("%s", error)
        return 2


if __name__ == "__main__":
    sys.exit(main())
