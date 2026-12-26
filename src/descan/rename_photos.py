#!/usr/bin/env python3
"""
Rename photos to ``YYYY-MM-DD__<Name>_seqNNN__<cleaned-original>.ext``.

The date is read from each photo's darktable ``.xmp`` sidecar (or the image's
own EXIF if there is no sidecar), via exiftool. Files are numbered ``seqNNN`` in
ascending capture-date order. Each image's sidecar is renamed alongside it so
darktable keeps the edit history linked.

The original name is cleaned: crop suffixes (``_pNN``, including repeated ones
from re-splits), the ``2x/3x/4x/6x`` sheet markers, trailing split indices
(``_1``, ``_2`` ...), and any tokens passed with ``--strip`` are removed.

    3x_beach_p02.png (+ .xmp)   -> 1994-08-28__Person_seq007__beach.png (+ .xmp)
    house_p03_p01.png           -> ...__Person_seqNNN__house.png

Re-running is safe: an already-applied ``DATE__Name_seqNNN__`` prefix (or the
older ``_pNNN__``) is stripped before rebuilding (no stacking), the date is
re-read from the sidecar (a prior in-name date is kept, and reported, only when
there is no metadata date), and ``seqNNN`` is renumbered over the current set, so
adding or deleting files just re-sequences them. It widens past 999 photos so
names still sort in order.

Unknown date digits are written as ``X`` (EDTF, ISO 8601-2): ``1994-08-XX``,
``1994-XX-XX``, ``XXXX-XX-XX``. They sort after exact dates in the same period.

With ``--timeline PLAN`` (from ``descan-timeline export``), approved dates and
placements win over metadata, and an approved tag takes the place of ``<Name>``. Pass
it on every run, or metadata and ``--name`` win again.

Dry-run by default; pass --apply to actually rename. Nothing is ever overwritten,
and ``--recover`` puts every file back if a run was cut short.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from datetime import date
from pathlib import Path

from descan.cliargs import add_recursive
from descan.dates import (
    FILENAME_DATE,
    LEGACY_PLACEHOLDER_DATE,
    PLACEHOLDER_DATE,
    filename_date,
    parse_date,
    parse_metadata_date,
)
from descan.exiftool import ExiftoolError, read_metadata, require_image_hash
from descan.identity import read_photo_ids
from descan.imageio import HEIF_EXTENSIONS, SUPPORTED_EXTENSIONS, find_input_files
from descan.safe_rename import (
    JOURNAL,
    Move,
    RenameError,
    apply_moves,
    describes,
    find_sidecars,
    only_run,
    plan_moves,
    recover,
    target_sidecar,
    unfinished,
)
from descan.timeline_plan import DOUBTED, Decision, place, read_plan

LISTED = 20  # photos of a plan that aren't in the folder

# EXIF/XMP tags tried in order for a capture date.
DATE_TAGS = ["DateTimeOriginal", "CreateDate", "DateCreated", "MediaCreateDate"]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rename photos (and darktable .xmp sidecars) with a date prefix."
    )
    parser.add_argument("input_path", type=Path, help="Folder of photos.")
    parser.add_argument(
        "--name",
        default="Person",
        help="Subject name, for photos without a tag in the plan. Default: Person.",
    )
    parser.add_argument(
        "--strip",
        action="append",
        default=[],
        metavar="TOKEN",
        help="Remove this token from names, repeatable (e.g. --strip nickname).",
    )
    parser.add_argument(
        "--fallback-date",
        default=None,
        metavar="YYYY-MM-DD",
        help="Date for files with no capture date; X marks unknown digits "
        "(e.g. 1994-XX-XX). "
        f"Without it, undated files get {PLACEHOLDER_DATE} and sort last.",
    )
    parser.add_argument(
        "--timeline",
        type=Path,
        default=None,
        metavar="PLAN",
        help="Use the dates, placements and tags approved in this plan "
        "(from descan-timeline export).",
    )
    parser.add_argument(
        "--start", type=int, default=1, help="First seqNNN index. Default: 1."
    )
    add_recursive(parser)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually rename. Without it, only prints the planned renames.",
    )
    parser.add_argument(
        "--recover",
        action="store_true",
        help="Undo a rename of this folder that was interrupted, then stop.",
    )
    return parser.parse_args()


# A prefix this script applied: its date, number and what follows.
APPLIED = re.compile(rf"({FILENAME_DATE.pattern})__.+?_(?:p|seq)(\d+)__(.*)", re.DOTALL)


def split_applied_prefix(stem: str) -> tuple[str | None, str]:
    """
    Undo a prefix this script applied, under any --name, so none are stacked.

    ``2012-01-01__Person_seq084__beach`` -> ("2012-01-01", "beach").
    Also accepts the older ``_p084__`` form.
    Returns (date-or-None, remaining-stem). A placeholder is not a date.
    """
    match = APPLIED.match(stem)
    if not match:
        return None, stem
    applied_date, _, base = match.groups()
    if applied_date in (PLACEHOLDER_DATE, LEGACY_PLACEHOLDER_DATE):
        return None, base
    return applied_date, base


def tie_key(image: Path) -> str:
    """
    Name sort key that keeps the order of an earlier run.

    seq999 comes before seq1000, whatever names or tags stand before them.
    """
    match = APPLIED.match(image.name)
    if not match:
        return image.name.casefold()
    applied_date, number, base = match.groups()
    return f"{applied_date}__{int(number):09d}__{base}".casefold()


def clean_original(stem: str, strip_tokens: tuple[str, ...] = ()) -> str:
    """Strip crop suffixes, sheet markers, split indices, and any given tokens."""
    while (cleaned := _clean_once(stem, strip_tokens)) != stem:
        stem = cleaned  # one removal can expose another: beach_1_3x
    return stem


def _clean_once(stem: str, strip_tokens: tuple[str, ...]) -> str:
    stem = re.sub(r"(?i)_p\d+", "", stem)  # _pNN crop suffixes (all)
    for token in strip_tokens:  # caller-supplied tokens (e.g. a nickname)
        stem = re.sub(rf"(?i)(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", "", stem)
    stem = re.sub(  # 2x / 3x / x6 sheet markers
        r"(?i)(?<![a-z0-9])(\d+x|x\d+)(?![a-z0-9])", "", stem
    )
    stem = re.sub(r"(_\d{1,2})+$", "", stem)  # trailing _1, _2, ...
    stem = re.sub(r"[_-]{2,}", "_", stem).strip("_-")
    stem = re.sub(r"(?<=[A-Za-z])\d{1,2}$", "", stem)  # voilier2 -> voilier
    return stem or "photo"


def is_filename_date(text: str) -> bool:
    """A real date in a filename form: not ``1994-13-45``."""
    return text == PLACEHOLDER_DATE or (
        bool(FILENAME_DATE.fullmatch(text)) and parse_date(text) is not None
    )


def read_dates(sources: list[Path], tags: list[str] = DATE_TAGS) -> dict[Path, str]:
    """Return {source: filename date} for sources that carry a capture date."""
    dates: dict[Path, str] = {}
    for source, record in read_metadata(sources, *(f"-{tag}" for tag in tags)).items():
        found = (parse_metadata_date(record.get(tag)) for tag in tags)
        if first := next(filter(None, found), None):
            dates[source] = first
    return dates


def main() -> int:
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    folder = args.input_path.expanduser().resolve()
    if not folder.is_dir():
        logging.error("Not a directory: %s", folder)
        return 2
    if args.fallback_date and not is_filename_date(args.fallback_date):
        logging.error("--fallback-date must be YYYY-MM-DD (X for unknown digits)")
        return 2

    if "/" in args.name or "\0" in args.name:
        logging.error("--name can't contain a slash")
        return 2
    if not args.apply and not args.recover:
        return rename(folder, args)
    try:
        with only_run(folder):
            return rename(folder, args)
    except RenameError as error:
        logging.error("%s", error)
        return 2


def rename(folder: Path, args: argparse.Namespace) -> int:
    if args.recover:
        if not (folder / JOURNAL).exists():
            logging.info("Nothing to recover in %s", folder)
            return 0
        try:
            logging.info("Put back %d file(s).", recover(folder))
        except (OSError, RenameError) as error:
            logging.error("%s", error)
            return 2
        return 0
    problem = unfinished(folder, args.recursive)
    if problem:
        logging.error("%s", problem)
        return 2

    plan: dict[str, Decision] = {}
    plan_names: dict[str, str] = {}
    if args.timeline:
        try:
            plan, plan_names = read_plan(args.timeline.expanduser())
        except (OSError, ValueError) as error:
            logging.error("Can't use the plan: %s", error)
            return 2

    images = []
    extensions = SUPPORTED_EXTENSIONS | HEIF_EXTENSIONS
    for image in find_input_files(folder, args.recursive, extensions):
        if image.is_symlink():
            logging.warning("skip %s (a link)", image.name)
        else:
            images.append(image)
    if not images:
        logging.error("No supported images in %s", folder)
        return 1

    found = find_sidecars(images)
    sidecars = found.of
    for image, sidecar in found.shared.items():
        logging.warning("skip %s (shares sidecar %s)", image.name, sidecar.name)
    everything = images
    images = [image for image in images if image not in found.shared]
    if found.behind:
        logging.warning(
            "%d file(s) named like a photo won't be renamed with it, e.g. %s",
            len(found.behind),
            found.behind[0].name,
        )
    unused = [path for path in found.loose if path not in found.shared.values()]
    if unused:
        logging.warning(
            "%d sidecar(s) belong to no photo renamed here and stay as they are, "
            "e.g. %s",
            len(unused),
            unused[0].name,
        )

    # Recover the base name and any prior date from a prefix we applied before,
    # so re-runs stay idempotent instead of stacking prefixes.
    applied = {image: split_applied_prefix(image.stem) for image in images}

    # Read the date from each image's sidecar when present, else the image.
    sources = {
        image: next((s for s in sidecars[image] if describes(s, image)), image)
        for image in images
    }
    for source in sources.values():
        if not os.access(source, os.R_OK):
            logging.error("Can't read %s, so its date is unknown", source)
            return 2
    try:
        dates_by_source = read_dates(list(sources.values()))
        # A sidecar with only a rating or edits says nothing about the date. The
        # image's own capture date does; its other dates may be the scan's.
        silent = [
            image
            for image, source in sources.items()
            if source != image and source not in dates_by_source
        ]
        originals = read_dates(silent, DATE_TAGS[:1])
    except ExiftoolError as error:
        logging.error("%s", error)
        return 2

    ids: dict[Path, str] = {}
    if plan:
        try:
            require_image_hash()
            ids = read_photo_ids(images)
        except (OSError, ExiftoolError) as error:
            logging.error("Can't match photos to the plan: %s", error)
            return 2

    # The camera's date would be used instead, and that is the one in doubt.
    held = {
        image
        for image in images
        if plan.get(ids.get(image, ""), Decision()).status == DOUBTED
    }
    images = [image for image in images if image not in held]
    for image in sorted(held):
        logging.warning(
            "skip %s (its date is in doubt: choose in `descan-timeline review`, then "
            "export again)",
            image.name,
        )

    fallback = args.fallback_date or PLACEHOLDER_DATE

    # A reviewer's decision wins; then metadata; then a date this script wrote
    # before; then the fallback.
    date_of: dict[Path, str] = {}
    starts: dict[Path, date] = {}  # orders ranges that share a filename date
    undated = 0
    from_name: list[Path] = []
    for image in images:
        decision = plan.get(ids.get(image, ""), Decision())
        if decision.status == "unknown":
            date_of[image] = PLACEHOLDER_DATE
            continue
        span = parse_date(decision.date) if decision.date else None
        if span:
            date_of[image] = filename_date(span)
            starts[image] = span.earliest
            continue
        metadata_date = dates_by_source.get(sources[image]) or originals.get(image)
        name_date = applied[image][0]
        if not metadata_date:
            if name_date:
                from_name.append(image)
            else:
                undated += 1
        date_of[image] = metadata_date or name_date or fallback

    # Number in ascending capture-date order (then name, for stable ties).
    def order(image: Path) -> tuple[str, date, str]:
        span = parse_date(date_of[image])
        start = starts.get(image) or (span.earliest if span else date.max)
        return date_of[image], start, tie_key(image)

    ordered = sorted(images, key=order)
    anchors = {ids[image]: image for image in ordered if image in ids}
    ordered = place(
        ordered,
        {
            image: anchors.get(plan[photo].after or "")
            for image, photo in ids.items()
            if photo in plan
        },
    )
    index_width = max(3, len(str(args.start + len(images) - 1)))

    groups: dict[Path, list[Move]] = {}
    for offset, image in enumerate(ordered):
        index = args.start + offset
        base = clean_original(applied[image][1], tuple(args.strip))
        sequence = f"seq{index:0{index_width}d}"
        decision = plan.get(ids.get(image, ""), Decision())
        subject = f"{decision.tag or args.name}_{sequence}"
        name = f"{date_of[image]}__{subject}__{base}{image.suffix.lower()}"
        new_image = image.with_name(name)
        groups[image] = [
            (image, new_image),
            *((old, target_sidecar(old, image, new_image)) for old in sidecars[image]),
        ]
    kept = [sidecar for image in held for sidecar in sidecars[image]]
    planned, skipped = plan_moves(groups, [*found.loose, *kept])
    for image, blocker in skipped.items():
        logging.warning("skip %s (%s is in the way)", image.name, blocker.name)

    width = max((len(source.name) for source, _ in planned), default=0)
    for source, target in planned:
        logging.info("%s  ->  %s", source.name.ljust(width), target.name)

    if args.timeline:
        logging.info(
            "\n%d of %d plan decision(s) match photos here.",
            len(plan.keys() & set(ids.values())),
            len(plan),
        )
        here = set(ids.values())
        absent = [photo for photo in plan if photo not in here]
        for photo in absent[:LISTED]:
            logging.info("  not here: %s", plan_names.get(photo, photo))
        if len(absent) > LISTED:
            logging.info("  and %d more", len(absent) - LISTED)
        for image, photo in ids.items():
            after = plan[photo].after if photo in plan else None
            if after and after not in anchors and image not in held:
                logging.warning(
                    "%s can't be placed: the photo it follows %s (%s)",
                    image.name,
                    "is skipped" if after in here else "isn't here",
                    plan_names.get(after, after),
                )

    if undated:
        logging.info(
            "\n%d/%d image(s) had no capture date; used %s.",
            undated,
            len(images),
            fallback,
        )

    if from_name:
        logging.info(
            "\n%d/%d image(s) had no capture date; kept the unverified date "
            "in the filename.",
            len(from_name),
            len(images),
        )
        # An approved date that was cleared later is still in the name.
        for image in from_name if args.timeline else []:
            logging.info("  %s", image.name)

    if not args.apply:
        logging.info(
            "\nDry run. %d rename(s) planned; pass --apply to do it.", len(planned)
        )
        return 0

    # Reading dates takes a while; an editor may have added a sidecar meanwhile.
    if find_sidecars(everything) != found:
        logging.error("\nNothing renamed: sidecars changed meanwhile. Run it again.")
        return 2
    try:
        apply_moves(folder, planned)
    except RenameError as error:
        logging.error("\n%s", error)
        return 2
    logging.info("\nRenamed %d file(s).", len(planned))
    return 0


if __name__ == "__main__":
    sys.exit(main())
