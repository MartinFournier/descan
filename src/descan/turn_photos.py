#!/usr/bin/env python3
"""
Turn sideways or upside-down photo crops, a page of nine at a time.

Photos with a face were turned when they were split. For the others the date printed
on them, if any, says which way is up: those are shown turned already, with an orange
label. Nothing is saved until you leave the page with ENTER.

Do this before dating: a turned photo is another photo to ``descan-timeline``. Those
with a decision or a sidecar are left out, as they would lose it.

Controls:
    1-9             turn that photo a quarter turn clockwise
    ENTER / SPACE   save the page as shown, then the next one
    b               back a page, without saving this one
    q / ESC         quit, without saving this page

Example:
    descan-turn ~/Photos/split
"""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from descan.cliargs import add_png_compression, add_recursive
from descan.imageio import (
    find_input_files,
    folded_name,
    read_image,
    read_look,
    sidecar_claims,
    write_png,
)
from descan.models import ModelMissing, require
from descan.orient import auto_orient_photo, load_face_detector, rotate_right_angle
from descan.safe_rename import find_sidecars
from descan.stamps import find_stamp
from descan.timeline_index import decided_files

COLUMNS = 3
PAGE = COLUMNS * 3  # one per digit key
AHEAD = 3  # pages prepared before they are needed
WINDOW = "turn photos"
WHITE, ORANGE = (255, 255, 255), (0, 165, 255)


@dataclass
class Tile:
    path: Path
    picture: np.ndarray  # small, as the file has it
    why: str = ""  # what suggested to turn it
    turns: int = 0  # clockwise quarter turns to save


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Turn sideways or upside-down photo crops."
    )
    parser.add_argument("input_path", type=Path, help="PNG crop or directory.")
    add_recursive(parser)
    parser.add_argument(
        "--index",
        type=Path,
        help="Also protect decisions in this custom timeline index.",
    )
    parser.add_argument(
        "--start", metavar="FILE", help="Begin at this file, as named when you quit."
    )
    parser.add_argument(
        "--no-suggest",
        action="store_true",
        help="Show every photo as it is; don't look for faces and dates.",
    )
    parser.add_argument(
        "--display-size",
        type=int,
        default=300,
        metavar="PIXELS",
        help="Longest side of each photo in the window. Default: 300.",
    )
    add_png_compression(parser)
    return parser.parse_args()


_own = threading.local()  # a face detector can't be shared by threads


def suggest(image: np.ndarray, stamps: bool) -> tuple[int, str]:
    """
    Clockwise quarter turns that look needed, and why.

    A face decides over a date: a camera held upright prints the date sideways.
    """
    if not hasattr(_own, "detector"):
        _own.detector = load_face_detector()
    _, degrees, faces = auto_orient_photo(image, _own.detector, False)
    if faces:
        return degrees // 90, "face" if degrees else ""
    stamp = find_stamp(image) if stamps else None
    return (stamp.turns, "date") if stamp and stamp.turns else (0, "")


def prepare(path: Path, size: int, faces: bool, stamps: bool) -> Tile:
    image = read_image(path)
    turns, why = suggest(image, stamps) if faces else (0, "")
    scale = size / max(image.shape[:2])
    small = [max(1, round(side * scale)) for side in image.shape[1::-1]]
    picture = cv2.resize(image, small, interpolation=cv2.INTER_AREA)
    return Tile(path, picture, why, turns)


def draw(tiles: list[Tile], size: int, title: str) -> np.ndarray:
    bar = 24
    rows = PAGE // COLUMNS
    canvas = np.full((bar + rows * (size + bar), COLUMNS * (size + 8), 3), 40, np.uint8)

    def write(text: str, x: int, y: int, colour: tuple[int, int, int]) -> None:
        cv2.putText(
            canvas,
            text,
            (x + 4, y + 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            colour,
            1,
            cv2.LINE_AA,
        )

    write(title, 0, 0, WHITE)
    for number, tile in enumerate(tiles):
        x = number % COLUMNS * (size + 8)
        y = bar + number // COLUMNS * (size + bar)
        picture = rotate_right_angle(tile.picture, tile.turns)
        height, width = picture.shape[:2]
        left = x + (size - width) // 2
        canvas[y + bar : y + bar + height, left : left + width] = picture
        label = f"{number + 1}  {tile.path.name}"[: size // 10]
        if tile.turns:
            by = f" by its {tile.why}" if tile.why else ""
            label = f"{number + 1}  TURNED {tile.turns * 90}{by}"
        write(label, x, y, ORANGE if tile.turns else WHITE)
    return canvas


class Pages:
    """Photos by page, read ahead in the background."""

    def __init__(self, files: list[Path], args: argparse.Namespace, stamps: bool):
        self.files, self.size = files, args.display_size
        self.index = args.index
        self.faces, self.stamps = not args.no_suggest, stamps
        self.seen: set[Path] = set()  # saved as you wanted: suggest nothing again
        self.waiting: dict[int, list[Future[Tile]]] = {}
        # Each worker holds the networks and a full-size photo.
        self.pool = ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 1) // 2)))

    def __len__(self) -> int:
        return -(-len(self.files) // PAGE)

    def names(self, number: int) -> list[Path]:
        return self.files[number * PAGE : (number + 1) * PAGE]

    def get(self, number: int) -> list[Tile]:
        for page in range(number, min(number + AHEAD, len(self))):
            if page not in self.waiting:
                self.waiting[page] = [
                    self.pool.submit(
                        prepare,
                        path,
                        self.size,
                        self.faces and path not in self.seen,
                        self.stamps,
                    )
                    for path in self.names(page)
                ]
        tiles = []
        for path, future in zip(
            self.names(number), self.waiting.pop(number), strict=True
        ):
            try:
                tiles.append(future.result())
            except Exception as error:  # one bad file must not stop the rest
                logging.error("%s: %s", path, error)
        return tiles

    def close(self) -> None:
        self.pool.shutdown(cancel_futures=True)


def save(
    tiles: list[Tile], compression: int, index: Path | None = None
) -> tuple[int, int]:
    """Turn the files; returns the numbers turned and failed."""
    turned = failed = 0
    candidates = [tile.path for tile in tiles if tile.turns]
    try:
        eligible = set(unprotected(candidates, index))
    except (OSError, sqlite3.Error) as error:
        logging.error("Could not check photo protection: %s", error)
        return 0, len(candidates)
    for tile in tiles:
        if not tile.turns:
            continue
        if tile.path not in eligible:
            logging.error("%s left as it was: sidecar or timeline decision", tile.path)
            failed += 1
            continue
        try:
            image = rotate_right_angle(read_image(tile.path), tile.turns)
            write_png(tile.path, image, compression, read_look(tile.path))
        except (OSError, ValueError) as error:
            logging.error("%s left as it was: %s", tile.path, error)
            failed += 1
        else:
            logging.info("turned %s by %d", tile.path.name, tile.turns * 90)
            turned += 1
    return turned, failed


def review(pages: Pages, number: int, compression: int) -> tuple[int, int, int]:
    """Returns the numbers turned and failed, and the page that is next."""
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    turned = failed = 0
    while number < len(pages):
        tiles = pages.get(number)
        title = f"{number + 1}/{len(pages)}  1-9=turn  ENTER=save, next  b=back  q=quit"
        step = 0
        while not step:
            cv2.imshow(WINDOW, draw(tiles, pages.size, title))
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27) or (
                cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
            ):
                return turned, failed, number
            if key in (13, 32):
                done, left = save(tiles, compression, pages.index)
                turned, failed = turned + done, failed + left
                pages.seen.update(tile.path for tile in tiles)
                step = 1
            elif key == ord("b") and number:
                step = -1
            elif 0 <= key - ord("1") < len(tiles):
                tile = tiles[key - ord("1")]
                tile.turns, tile.why = (tile.turns + 1) % 4, ""
        number += step
    return turned, failed, number


def unprotected(files: list[Path], index: Path | None) -> list[Path]:
    decided = decided_files(index)
    sidecars = find_sidecars(files)
    names = {
        parent: {
            folded_name(entry.name)
            for entry in parent.iterdir()
            if entry.suffix.lower() == ".xmp"
        }
        for parent in {path.parent for path in files}
    }
    return [
        path
        for path in files
        if not path.is_symlink()
        and path.resolve() not in decided
        and not sidecars.of[path]
        and path not in sidecars.shared
        and not sidecar_claims(path, names[path.parent])
    ]


def choose(input_path: Path, recursive: bool, index: Path | None = None) -> list[Path]:
    """The crops that can be turned without losing anything."""
    if input_path.is_dir():
        files = find_input_files(input_path, recursive, {".png"})
    else:
        files = [input_path]
    kept = unprotected(files, index)
    if len(kept) < len(files):
        logging.warning(
            "%d photo(s) with a timeline decision or a sidecar left out: "
            "turned, they would lose it (symbolic links also left alone)",
            len(files) - len(kept),
        )
    return kept


def main() -> int:
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    input_path = args.input_path.expanduser().resolve()
    if not input_path.is_dir() and not (
        input_path.is_file() and input_path.suffix.lower() == ".png"
    ):
        logging.error("No usable input at %s", input_path)
        return 2
    try:
        files = choose(input_path, args.recursive, args.index)
    except (OSError, sqlite3.Error) as error:
        logging.error("Could not check photo protection: %s", error)
        return 2
    if not files:
        logging.error("No PNG crops to turn in %s", input_path)
        return 1
    base = input_path if input_path.is_dir() else input_path.parent
    names = [path.relative_to(base).as_posix() for path in files]
    if args.start and args.start not in names:
        logging.error("%s isn't one of the crops", args.start)
        return 2

    stamps = not args.no_suggest
    if stamps:
        try:
            require("stamps")
        except ModelMissing as error:
            logging.info("Only faces are used to suggest turns, not dates: %s", error)
            stamps = False
    first = names.index(args.start) if args.start else 0
    pages = Pages(files[first:], args, stamps)
    try:
        turned, failed, number = review(pages, 0, args.png_compression)
    finally:
        pages.close()
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    logging.info("Turned %d photo(s)", turned)
    if number < len(pages):
        logging.info("Go on with: --start '%s'", names[first + number * PAGE])
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
