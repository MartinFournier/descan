#!/usr/bin/env python3
"""
Manually split a flatbed scan by drawing rectangles.

For photos the automatic detector in ``ingest.py`` misses or mis-splits. Open a
scan, drag a box around each photo, and each is written as its own PNG using the
same naming and auto-orientation as ``ingest.py``.

Controls:
    drag            draw a box (a full-window crosshair tracks the cursor)
    u / backspace   undo the last box
    c               clear all boxes
    ENTER / ESC     finish this image and save its boxes

By default new crops are numbered after any existing ``<stem>_pNN.png`` so they
add to, rather than overwrite, the automatic output. Use --overwrite to renumber
from p01.

A directory argument iterates over every image in it, one window at a time
(``[3/12] name``). Drawing no box just moves on, leaving that file untouched.

Re-split mode (--replace) is for when the inputs are themselves crops, some of
which still hold more than one photo: point it at the folder of crops (output
may be the same folder), draw a box around each real photo, and the original is
deleted and replaced by its ``_pNN`` pieces. Files you skip are left alone.

Example:
    # split a whole scan
    descan-crop ~/Scans/scan.png ~/Photos/split

    # walk a folder of scans
    descan-crop ~/Scans ~/Photos/split --recursive

    # re-split crops that still contain two photos, in place
    descan-crop ~/Photos/to_fix ~/Photos/to_fix --replace
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from descan.cliargs import add_png_compression, add_recursive
from descan.imageio import (
    SUPPORTED_EXTENSIONS,
    file_identity,
    find_input_files,
    folded_name,
    read_image,
    read_look,
    same_output,
    sidecar_claims,
    write_png,
)
from descan.orient import (
    auto_orient_photo,
    load_face_detector,
    rotate_right_angle,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Manually crop photos out of flatbed scans by drawing boxes."
    )
    parser.add_argument("input_path", type=Path, help="Scan file or directory.")
    parser.add_argument("output_directory", type=Path, help="Directory for the crops.")
    add_recursive(parser)
    parser.add_argument(
        "--display-size",
        type=int,
        default=1400,
        metavar="PIXELS",
        help="Largest window dimension while drawing. Crops stay full-res. "
        "Default: 1400.",
    )
    parser.add_argument(
        "--no-auto-orient",
        action="store_true",
        help="Disable face-based 90-degree orientation.",
    )
    parser.add_argument(
        "--always-landscape",
        action="store_true",
        help="Rotate portrait crops to landscape when no face decides it.",
    )
    add_png_compression(parser)
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument(
        "--overwrite",
        action="store_true",
        help="Number crops from p01, replacing existing files, instead of "
        "appending after them.",
    )
    output_mode.add_argument(
        "--replace",
        action="store_true",
        help="Re-split mode: after drawing boxes for an image, delete the "
        "original file, leaving only its pieces. Use when the inputs are "
        "crops that still contain more than one photo. Drawing no box leaves "
        "the file untouched.",
    )
    return parser.parse_args()


def next_start_index(output_directory: Path, stem: str) -> int:
    """Return the first free ``_pNN`` index for this scan's crops."""
    name = re.compile(re.escape(stem) + r"_p([0-9]+)\.png", re.IGNORECASE)
    matches = (name.fullmatch(path.name) for path in output_directory.iterdir())
    return max((int(match[1]) for match in matches if match), default=0) + 1


def select_boxes(
    image: np.ndarray,
    display_size: int,
    window: str,
) -> list[tuple[int, int, int, int]]:
    """
    Draw crop boxes over the scan and return them in full-resolution coordinates.

    A thin full-window crosshair tracks the cursor so a corner can be placed to
    the pixel regardless of the system pointer size.

    Controls:
        drag                 draw a box
        u / backspace        undo the last box
        c                    clear all boxes
        enter / esc / q      finish this image
    """
    height, width = image.shape[:2]
    scale = min(1.0, display_size / max(height, width))

    if scale < 1.0:
        display = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
    else:
        display = image.copy()
    view_h, view_w = display.shape[:2]

    state: dict[str, Any] = {
        "boxes": [],
        "cursor": (0, 0),
        "drag_from": None,
        "in_view": False,
    }

    def on_mouse(event, x, y, flags, _param):
        x = max(0, min(view_w - 1, x))
        y = max(0, min(view_h - 1, y))
        state["cursor"] = (x, y)
        state["in_view"] = True
        if event == cv2.EVENT_LBUTTONDOWN:
            state["drag_from"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and state["drag_from"] is not None:
            x0, y0 = state["drag_from"]
            box = (min(x0, x), min(y0, y), max(x0, x), max(y0, y))
            if box[2] - box[0] > 3 and box[3] - box[1] > 3:
                state["boxes"].append(box)
            state["drag_from"] = None

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)

    hint = "drag=box  u=undo  c=clear  enter/esc=done"
    while True:
        canvas = display.copy()
        for bx0, by0, bx1, by1 in state["boxes"]:
            cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (0, 255, 0), 2)

        cx, cy = state["cursor"]
        if state["drag_from"] is not None:  # rubber-band the box being drawn
            dx0, dy0 = state["drag_from"]
            cv2.rectangle(canvas, (dx0, dy0), (cx, cy), (0, 200, 255), 2)
        if state["in_view"]:  # full-window crosshair at the cursor
            cv2.line(canvas, (cx, 0), (cx, view_h - 1), (0, 200, 255), 1)
            cv2.line(canvas, (0, cy), (view_w - 1, cy), (0, 200, 255), 1)

        cv2.rectangle(canvas, (0, 0), (view_w, 22), (0, 0, 0), -1)
        cv2.putText(
            canvas,
            f"{hint}   [{len(state['boxes'])} boxes]",
            (6, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(window, canvas)
        key = cv2.waitKey(16) & 0xFF
        if key in (13, 27, ord("q")):  # enter, esc, q
            break
        if key in (ord("u"), 8) and state["boxes"]:  # undo
            state["boxes"].pop()
        elif key == ord("c"):  # clear
            state["boxes"].clear()
        # window closed via the title-bar button
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break

    boxes: list[tuple[int, int, int, int]] = []
    for bx0, by0, bx1, by1 in state["boxes"]:
        x0 = max(0, int(round(bx0 / scale)))
        y0 = max(0, int(round(by0 / scale)))
        x1 = min(width, int(round(bx1 / scale)))
        y1 = min(height, int(round(by1 / scale)))
        if x1 > x0 and y1 > y0:
            boxes.append((x0, y0, x1, y1))
    return boxes


def process_scan(
    path: Path,
    args: argparse.Namespace,
    detector,
    protected_paths: set[tuple[Path, str]],
    protected_files: set[tuple[int, int]],
) -> int:
    image = read_image(path)
    look = read_look(path)

    window = f"{path.name}  -  drag boxes, ESC/ENTER when done"
    try:
        boxes = select_boxes(image, args.display_size, window)
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)  # flush the window close on some backends

    if not boxes:
        logging.info("%s: no boxes drawn; left as is", path.name)
        return 0

    # Existing pieces are never cleared: another file of this name may have made them.
    start = 1 if args.overwrite else next_start_index(args.output_directory, path.stem)

    destinations = [
        args.output_directory / f"{path.stem}_p{start + offset:02d}.png"
        for offset in range(len(boxes))
    ]
    existing = {
        folded_name(entry.name): entry for entry in args.output_directory.iterdir()
    }
    for destination in destinations:
        key = folded_name(destination.name)
        other = existing.get(key)
        if destination.is_symlink() or (other is not None and other != destination):
            raise ValueError(f"crop output aliases another path: {destination}")
        if (destination.parent, key) in protected_paths or (
            destination.exists() and file_identity(destination) in protected_files
        ):
            raise ValueError(f"crop output would replace an input: {destination}")
        if sidecar_claims(destination, existing.keys()):
            raise ValueError(f"crop output is claimed by a sidecar: {destination}")
    if args.replace and sidecar_claims(
        path, {folded_name(entry.name) for entry in path.parent.iterdir()}
    ):
        raise ValueError(f"cannot replace the original with a sidecar: {path}")

    written = 0
    for destination, (x0, y0, x1, y1) in zip(destinations, boxes, strict=True):
        if destination.exists() and not args.overwrite:
            logging.warning("%s: exists; skipping (use --overwrite)", destination.name)
            continue

        cropped = image[y0:y1, x0:x1].copy()

        rotation = 0
        faces = 0
        if not args.no_auto_orient:
            cropped, rotation, faces = auto_orient_photo(
                cropped, detector, args.always_landscape
            )
        elif args.always_landscape and cropped.shape[0] > cropped.shape[1]:
            cropped = rotate_right_angle(cropped, 1)
            rotation = 90

        write_png(
            destination, cropped, args.png_compression, look, overwrite=args.overwrite
        )
        logging.info(
            "  %s: %dx%d, orientation +%d°, faces=%d",
            destination.name,
            cropped.shape[1],
            cropped.shape[0],
            rotation,
            faces,
        )
        written += 1

    # Re-split mode: the original multi-photo file has been replaced by its
    # pieces, so remove it. Only when all of them were actually written.
    if args.replace and written == len(boxes) and path.exists():
        path.unlink()
        logging.info("  removed original %s", path.name)

    return written


def main() -> int:
    args = parse_arguments()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    input_path = args.input_path.expanduser().resolve()
    output_directory = args.output_directory.expanduser().resolve()

    if input_path.is_dir():
        # In re-split mode the folder holds the crops themselves, so output is
        # normally the same folder; that is allowed here.
        scans = find_input_files(input_path, args.recursive)
    elif input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            logging.error("Unsupported file type: %s", input_path.suffix)
            return 2
        scans = [input_path]
    else:
        logging.error("Input path does not exist: %s", input_path)
        return 2

    if not scans:
        logging.error("No supported scans found in %s", input_path)
        return 1

    # Without this flag, crops are numbered after those of the other scan.
    if args.overwrite and (clashes := same_output(scans)):
        for group in clashes:
            logging.error("Same name: %s", ", ".join(map(str, group)))
        logging.error(
            "Nothing was cropped: the crops of one would replace the other's. "
            "Rename these files, or do one folder at a time, each with its own output."
        )
        return 2

    args.output_directory = output_directory
    output_directory.mkdir(parents=True, exist_ok=True)

    detector = None if args.no_auto_orient else load_face_detector()

    protected_paths = {
        (path.parent.resolve(), folded_name(path.name)) for path in scans
    }
    protected_files = {file_identity(path) for path in scans}
    total = failures = 0
    for number, path in enumerate(scans, start=1):
        logging.info("[%d/%d] %s", number, len(scans), path.name)
        try:
            total += process_scan(
                path, args, detector, protected_paths, protected_files
            )
        except Exception as error:  # keep going to the next scan
            failures += 1
            logging.error("%s: %s", path.name, error)

    logging.info("Wrote %d crop%s", total, "" if total == 1 else "s")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
