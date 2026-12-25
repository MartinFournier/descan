#!/usr/bin/env python3
"""
Rename photos to ``YYYY-MM-DD_<Name>_pNNN__<cleaned-original>.ext``.

The date is read from each photo's darktable ``.xmp`` sidecar (or the image's
own EXIF if there is no sidecar), via exiftool. Files are numbered ``pNNN`` in
ascending capture-date order. Each image's sidecar is renamed alongside it so
darktable keeps the edit history linked.

The original name is cleaned: crop suffixes (``_pNN``, including repeated ones
from re-splits), the ``2x/3x/4x/6x`` sheet markers, trailing split indices
(``_1``, ``_2`` ...), and any tokens passed with ``--strip`` are removed.

    3x_beach_p02.png (+ .xmp)   -> 1994-08-28__Person_p007__beach.png (+ .xmp)
    house_p03_p01.png           -> ...__Person_pNNN__house.png

Re-running is safe: an already-applied ``DATE__Name_pNNN__`` prefix is stripped
before rebuilding (no stacking), the date is re-read from the sidecar (a prior
in-name date is used only as a fallback), and ``pNNN`` is renumbered over the
current set, so adding or deleting files just re-sequences them.

Dry-run by default; pass --apply to actually rename. Nothing is ever overwritten,
and ``--recover`` puts every file back if a run was cut short.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

from descan.cliargs import add_recursive
from descan.imageio import find_input_files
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

# EXIF/XMP tags tried in order for a capture date.
DATE_TAGS = ["DateTimeOriginal", "CreateDate", "DateCreated", "MediaCreateDate"]
PLACEHOLDER_DATE = "0000-00-00"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rename photos (and darktable .xmp sidecars) with a date prefix."
    )
    parser.add_argument("input_path", type=Path, help="Folder of photos.")
    parser.add_argument(
        "--name", default="Person", help="Subject name. Default: Person."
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
        help="Date for files with no capture date. "
        f"Without it, undated files get {PLACEHOLDER_DATE} and sort first.",
    )
    parser.add_argument(
        "--start", type=int, default=1, help="First pNNN index. Default: 1."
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


def split_applied_prefix(stem: str, name: str) -> tuple[str | None, str]:
    """
    Undo a prefix this script already applied, so re-runs are idempotent.

    ``2012-01-01__Person_p084__beach`` -> ("2012-01-01", "beach").
    Returns (date-or-None, remaining-stem).
    """
    match = re.match(
        rf"^(\d{{4}}-\d{{2}}-\d{{2}})__{re.escape(name)}_p\d+__(.*)$", stem, re.DOTALL
    )
    if match:
        return match.group(1), match.group(2)
    return None, stem


def clean_original(stem: str, strip_tokens: tuple[str, ...] = ()) -> str:
    """Strip crop suffixes, sheet markers, split indices, and any given tokens."""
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


def read_dates(sources: list[Path], tags: list[str] = DATE_TAGS) -> dict[Path, str]:
    """Return {source: 'YYYY-MM-DD'} for sources that carry a capture date."""
    if not sources:
        return {}
    try:
        result = subprocess.run(
            [
                "exiftool",
                "-json",
                "-dateFormat",
                "%Y-%m-%d",
                *(f"-{tag}" for tag in tags),
                *map(str, sources),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        records = json.loads(result.stdout or "[]")
    except FileNotFoundError as error:
        raise RenameError("exiftool not found on PATH") from error
    except json.JSONDecodeError as error:
        raise RenameError(f"exiftool's answer can't be read: {error}") from error

    dates: dict[Path, str] = {}
    for record in records:
        source = Path(record.get("SourceFile", "")).resolve()
        for tag in tags:
            value = record.get(tag)
            if value and re.match(r"\d{4}-\d{2}-\d{2}", str(value)):
                dates[source] = str(value)[:10]
                break
    return dates


def main() -> int:
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    folder = args.input_path.expanduser().resolve()
    if not folder.is_dir():
        logging.error("Not a directory: %s", folder)
        return 2
    if args.fallback_date and not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}", args.fallback_date
    ):
        logging.error("--fallback-date must be YYYY-MM-DD")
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

    images = []
    for image in find_input_files(folder, args.recursive):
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
    applied = {image: split_applied_prefix(image.stem, args.name) for image in images}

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
            if source != image and source.resolve() not in dates_by_source
        ]
        originals = read_dates(silent, DATE_TAGS[:1])
    except RenameError as error:
        logging.error("%s", error)
        return 2

    fallback = args.fallback_date or PLACEHOLDER_DATE

    def resolve_date(image: Path) -> str:
        # Metadata wins; then a date this script wrote before; then the fallback.
        return (
            dates_by_source.get(sources[image].resolve())
            or originals.get(image)
            or applied[image][0]
            or fallback
        )

    date_of = {image: resolve_date(image) for image in images}
    undated = sum(1 for image in images if date_of[image] == fallback)

    # Number in ascending capture-date order (then name, for stable ties).
    ordered = sorted(images, key=lambda image: (date_of[image], image.name.casefold()))

    groups: dict[Path, list[Move]] = {}
    for offset, image in enumerate(ordered):
        index = args.start + offset
        base = clean_original(applied[image][1], tuple(args.strip))
        name = (
            f"{date_of[image]}__{args.name}_p{index:03d}__{base}{image.suffix.lower()}"
        )
        new_image = image.with_name(name)
        groups[image] = [
            (image, new_image),
            *((old, target_sidecar(old, image, new_image)) for old in sidecars[image]),
        ]
    planned, skipped = plan_moves(groups, found.loose)
    for image, blocker in skipped.items():
        logging.warning("skip %s (%s is in the way)", image.name, blocker.name)

    width = max((len(source.name) for source, _ in planned), default=0)
    for source, target in planned:
        logging.info("%s  ->  %s", source.name.ljust(width), target.name)

    if undated:
        logging.info(
            "\n%d/%d image(s) had no capture date; used %s.",
            undated,
            len(images),
            fallback,
        )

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
