#!/usr/bin/env python3
"""
Split flatbed scans containing multiple printed photos.

Features:
- Input files are read-only.
- Detects multiple photos per scan and splits them into separate files.
- Photos are kept whole and uncropped: each output is an axis-aligned slice of
  the source, not a tight or deskewed crop.
- Optionally chooses 0/90/180/270-degree orientation using face detection.
- Writes lossless PNG output.
- Names output from the scan filename plus "_pNN".
- Can produce annotated debug images.

Example:
    descan-split ~/Scans ~/Photos/split --debug
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from descan.blank import Blank, read_blank
from descan.check import Crop, suspects
from descan.cliargs import add_png_compression, add_recursive
from descan.detect import (
    Detection,
    crop_bounding_box,
    find_leftovers,
    find_photo_detections,
    make_debug_image,
)
from descan.imageio import (
    find_input_files,
    folded_name,
    output_path_for,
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
        description="Split the individual photos out of flatbed scans."
    )

    parser.add_argument(
        "input_directory",
        type=Path,
        help="Directory containing the original scan files.",
    )
    parser.add_argument(
        "output_directory",
        type=Path,
        help="Directory in which split PNG files will be written.",
    )
    add_recursive(parser)
    parser.add_argument(
        "--min-area",
        type=float,
        default=0.012,
        metavar="FRACTION",
        help=("Minimum photo area as a fraction of the complete scan. Default: 0.012."),
    )
    parser.add_argument(
        "--max-photos",
        type=int,
        default=8,
        help="Maximum detections accepted from one scan. Default: 8.",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=0.003,
        metavar="FRACTION",
        help=(
            "Extra margin retained around each detected photo, relative to "
            "the scan's shorter dimension. Default: 0.003."
        ),
    )
    parser.add_argument(
        "--processing-size",
        type=int,
        default=1200,
        metavar="PIXELS",
        help=(
            "Maximum dimension used during detection. Full resolution is "
            "still used for output. Default: 1200."
        ),
    )
    parser.add_argument(
        "--blank",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "Scan of the empty bed, made with the same settings. Uneven light, a "
            "tinted lid and marks on the glass then don't disturb the detection."
        ),
    )
    parser.add_argument(
        "--no-auto-orient",
        action="store_true",
        help="Disable face-based 90-degree orientation.",
    )
    parser.add_argument(
        "--always-landscape",
        action="store_true",
        help=(
            "When no face is detected, rotate portrait crops to landscape. "
            "Normally their detected orientation is preserved."
        ),
    )
    add_png_compression(parser)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Write annotated detection images into an output/debug directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing crops of the same scan.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Detect photos and report filenames without writing photo crops.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable additional diagnostic logging.",
    )

    args = parser.parse_args()

    if not 0.001 <= args.min_area <= 0.5:
        parser.error("--min-area must be between 0.001 and 0.5")

    if args.max_photos < 1:
        parser.error("--max-photos must be at least 1")

    if not 0.0 <= args.margin <= 0.05:
        parser.error("--margin must be between 0 and 0.05")

    if args.processing_size < 500:
        parser.error("--processing-size must be at least 500")

    return args


def cut_from(original: np.ndarray, path: Path) -> bool:
    """Require exact pixels, possibly rotated or trimmed, for one old crop."""
    from descan.timeline_link import StripTable, crop_strips

    old = read_image(path)
    if any(np.array_equal(rotate_right_angle(old, n), original) for n in range(4)):
        return True
    strips = crop_strips(path.name, path)
    return bool(strips and StripTable(strips).search(original))


@dataclass(frozen=True)
class Result:
    detected: int
    written: int
    missed: bool = False  # something on the bed is in no crop
    crops: tuple[Crop, ...] = ()  # in pixels
    dpi: float | None = None


def measure(name: str, detection: Detection, scan: tuple[int, ...]) -> Crop:
    height, width = scan
    (x0, y0), (x1, y1) = detection.points.min(axis=0), detection.points.max(axis=0)
    near = 0.005 * min(height, width)
    reached = {
        "left": x0 < near,
        "top": y0 < near,
        "right": x1 > width - near,
        "bottom": y1 > height - near,
    }
    edges = tuple(edge for edge, there in reached.items() if there)
    return Crop(name, float(x1 - x0), float(y1 - y0), edges)


def report_suspects(results: list[Result]) -> None:
    # Pixels compare too, if every scan had the same resolution.
    known = all(result.dpi for result in results if result.crops)
    crops = [
        replace(crop, width=crop.width / unit, height=crop.height / unit)
        for result in results
        for unit in [result.dpi if known and result.dpi else 1.0]
        for crop in result.crops
    ]
    if found := suspects(crops):
        logging.info("Worth a second look:")
        for name, why in found:
            logging.info("  %s: %s", name, why)


def process_scan(
    input_path: Path,
    output_directory: Path,
    args: argparse.Namespace,
    face_detector: cv2.FaceDetectorYN | None,
    blank: Blank | None = None,
) -> Result:
    """Process one scanner image."""
    image = read_image(input_path)
    look = read_look(input_path)
    height, width = image.shape[:2]

    if blank and not blank.covers(image, look):
        logging.warning(
            "%s: not the same area as the blank scan, so split without it",
            input_path.name,
        )
        blank = None

    detections, _, _ = find_photo_detections(
        image=image,
        minimum_area_fraction=args.min_area,
        maximum_photos=args.max_photos,
        processing_size=args.processing_size,
        blank=blank.image if blank else None,
    )

    leftovers = []
    if blank:
        leftovers = find_leftovers(
            image, blank.image, detections, args.min_area, args.processing_size
        )
    for corners in leftovers:
        x, y = corners.min(axis=0)
        across, down = np.ptp(corners, axis=0)
        logging.warning(
            "%s: something isn't in any crop, %d x %d pixels at %d, %d",
            input_path.name,
            across,
            down,
            x,
            y,
        )

    if not detections:
        logging.warning("%s: no photos detected", input_path.name)
        if args.debug and leftovers:
            write_debug(input_path, output_directory, image, [], leftovers, args)
        return Result(0, 0, bool(leftovers))

    logging.info(
        "%s: detected %d photo%s",
        input_path.name,
        len(detections),
        "" if len(detections) == 1 else "s",
    )

    margin_pixels = args.margin * min(width, height)
    crops = {
        output_path_for(output_directory, input_path, index): crop_bounding_box(
            image, detection.points, margin_pixels
        )
        for index, detection in enumerate(detections, start=1)
    }
    ours = re.compile(re.escape(folded_name(input_path.stem)) + r"_p\d+\.png")
    existing = list(output_directory.iterdir())
    names = {folded_name(path.name) for path in existing}
    earlier = [p for p in existing if ours.fullmatch(folded_name(p.name))]
    by_name = {folded_name(p.name): p for p in crops}
    for path in earlier:
        target = by_name.get(folded_name(path.name))
        if (
            path.is_symlink()
            or (target is not None and target != path)
            or not cut_from(crops[target] if target is not None else image, path)
        ):
            raise ValueError(
                f"not split, as {output_directory} has crops of another scan of that "
                f"name or the source of {path.name} cannot be verified. "
                f"Rename {input_path}, or split it into its own output directory."
            )
    for destination in crops:
        if (args.overwrite or not destination.exists()) and sidecar_claims(
            destination, names
        ):
            raise ValueError(f"crop output is claimed by a sidecar: {destination}")

    if args.debug:
        write_debug(input_path, output_directory, image, detections, leftovers, args)

    written = 0
    kept: set[Path] = set()

    for destination, cropped in crops.items():
        if destination.exists() and not args.overwrite:
            logging.warning(
                "%s: output exists; skipping. Use --overwrite to replace it",
                destination.name,
            )
            kept.add(destination)
            continue

        rotation = 0
        face_count = 0

        if not args.no_auto_orient:
            cropped, rotation, face_count = auto_orient_photo(
                cropped,
                face_detector,
                args.always_landscape,
            )
        elif args.always_landscape and cropped.shape[0] > cropped.shape[1]:
            cropped = rotate_right_angle(cropped, 1)
            rotation = 90

        logging.info(
            "  %s: %dx%d, orientation +%d°, faces=%d",
            destination.name,
            cropped.shape[1],
            cropped.shape[0],
            rotation,
            face_count,
        )

        if not args.dry_run:
            write_png(
                destination,
                cropped,
                args.png_compression,
                look,
                overwrite=args.overwrite,
            )

        written += 1

    sizes = tuple(
        measure(path.name, detection, (height, width))
        for path, detection in zip(crops, detections, strict=True)
        if path not in kept
    )
    return Result(len(detections), written, bool(leftovers), sizes, look.dpi)


def write_debug(
    input_path: Path,
    output_directory: Path,
    image: np.ndarray,
    detections: list[Detection],
    leftovers: list[np.ndarray],
    args: argparse.Namespace,
) -> None:
    directory = output_directory / "debug"
    directory.mkdir(parents=True, exist_ok=True)
    debug_image = make_debug_image(image, detections, leftovers)
    path = directory / f"{input_path.stem}_detections.png"
    write_png(path, debug_image, args.png_compression)


def main() -> int:
    args = parse_arguments()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    input_directory = args.input_directory.expanduser().resolve()
    output_directory = args.output_directory.expanduser().resolve()

    if not input_directory.is_dir():
        logging.error("Input directory does not exist: %s", input_directory)
        return 2

    if input_directory == output_directory:
        logging.error("Input and output directories must be different")
        return 2

    blank = None
    blank_path = args.blank.expanduser().resolve() if args.blank else None
    if blank_path:
        try:
            blank = read_blank(blank_path, args.processing_size)
        except (OSError, ValueError) as error:
            logging.error("Can't use %s as the blank scan: %s", blank_path, error)
            return 2

    input_files = [
        path
        for path in find_input_files(input_directory, args.recursive)
        if path.resolve() != blank_path
    ]

    if not input_files:
        logging.error("No supported image files found in %s", input_directory)
        return 1

    if clashes := same_output(input_files):
        for group in clashes:
            logging.error("Same name: %s", ", ".join(map(str, group)))
        logging.error(
            "Nothing was split: the crops of one would replace or hide the other's. "
            "Rename these scans, or split each folder into its own output directory."
        )
        return 2

    output_directory.mkdir(parents=True, exist_ok=True)

    face_detector = None
    if not args.no_auto_orient:
        face_detector = load_face_detector()

    scans_processed = 0
    photos_detected = 0
    photos_written = 0
    failures = 0
    missed: list[Path] = []
    results: list[Result] = []

    for input_path in tqdm(input_files, unit="scan", disable=not sys.stderr.isatty()):
        try:
            result = process_scan(
                input_path,
                output_directory,
                args,
                face_detector,
                blank,
            )
            scans_processed += 1
            results.append(result)
            photos_detected += result.detected
            photos_written += result.written
            if result.missed:
                missed.append(input_path)
        except Exception as error:
            failures += 1
            logging.error("%s: %s", input_path.name, error)
            if args.verbose:
                logging.exception("Detailed failure")

    action = "would write" if args.dry_run else "wrote"

    logging.info(
        "Finished: %d scans, %d photos detected, %s %d files, %d failures",
        scans_processed,
        photos_detected,
        action,
        photos_written,
        failures,
    )

    report_suspects(results)
    if missed:
        logging.warning(
            "Something on the bed is in no crop of %d scan(s). Look at them%s, and cut "
            "what is missing with descan-crop:",
            len(missed),
            "" if args.debug else " (--debug marks where)",
        )
        for path in missed:
            logging.warning("  %s", path)

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
