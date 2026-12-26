"""Image IO: read, write, resize, and path helpers."""

from __future__ import annotations

import os
import re
import secrets
import shutil
import struct
import unicodedata
import zlib
from collections import defaultdict
from collections.abc import Collection, Iterable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from descan.safe_rename import RenameError, rename_new

SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".webp",
}
# Not decodable by OpenCV; only for commands that don't need pixels.
HEIF_EXTENSIONS = {".heic", ".heif"}


def read_image(path: Path) -> np.ndarray:
    """
    Read an image without relying on OpenCV's filename handling.

    np.fromfile also works with paths containing non-ASCII characters on
    platforms where cv2.imread may have trouble with them.
    """
    data = np.fromfile(path, dtype=np.uint8)
    try:
        image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    except cv2.error as error:  # an empty file, or a size OpenCV refuses
        raise ValueError("OpenCV could not decode the file") from error

    if image is None:
        raise ValueError("OpenCV could not decode the file")

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        # Composite transparency against white.
        bgr = image[:, :, :3].astype(np.float32)
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        image = np.clip(bgr * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
    elif image.shape[2] != 3:
        raise ValueError(f"unsupported channel count: {image.shape[2]}")

    # Normalize 16-bit scans to 8-bit because the detection and face model
    # work on 8-bit images. The PNG result is therefore also 8-bit.
    if image.dtype == np.uint16:
        image = (image / 257).round().astype(np.uint8)
    elif image.dtype != np.uint8:
        image = cv2.normalize(
            image,
            np.empty_like(image),
            alpha=0,
            beta=255,
            norm_type=cv2.NORM_MINMAX,
        ).astype(np.uint8)

    return image


@dataclass(frozen=True)
class Look:
    """What a scan says of all its pixels, which each crop must repeat."""

    profile: bytes | None = None  # ICC colour profile
    dpi: float | None = None


def read_look(path: Path) -> Look:
    """The file's colour profile and resolution, where they also fit its crops."""
    Image.MAX_IMAGE_PIXELS = None  # large scans are fine; only the header is read
    try:
        with Image.open(path) as image:
            profile = image.info.get("icc_profile")
            across, down = map(float, image.info.get("dpi", (0, 0)))
    except (OSError, ValueError, TypeError, SyntaxError, ZeroDivisionError):
        return Look()
    # Pixels are read as RGB, so a gray or CMYK profile no longer applies to them.
    if profile and profile[16:20] != b"RGB ":
        profile = None
    # Crops can be turned, so only one resolution for both directions is of use.
    return Look(
        profile or None, across if across == down and 1 < across < 1e6 else None
    )


def _chunk(kind: bytes, data: bytes) -> bytes:
    checksum = zlib.crc32(kind + data)
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)


def write_png(
    path: Path,
    image: np.ndarray,
    compression: int,
    look: Look | None = None,
    *,
    overwrite: bool = True,
) -> None:
    """
    Write an image as PNG, supporting non-ASCII paths.

    Replace a file in one step, or install it only if the name is still free.
    """
    success, encoded = cv2.imencode(
        ".png",
        image,
        [cv2.IMWRITE_PNG_COMPRESSION, compression],
    )

    if not success:
        raise OSError("OpenCV failed to encode PNG data")

    extra = b""
    if look and look.profile:
        extra += _chunk(b"iCCP", b"ICC profile\0\0" + zlib.compress(look.profile))
    if look and look.dpi:
        per_metre = round(look.dpi / 0.0254)
        extra += _chunk(b"pHYs", struct.pack(">IIB", per_metre, per_metre, 1))
    data = encoded.tobytes()
    header = 33  # signature and IHDR, which these must follow
    if overwrite:
        path = path.resolve()  # in-place edits still follow a link
    temporary = path.with_name(f".descan_{secrets.token_hex(4)}.tmp")
    file = temporary.open("xb")
    try:
        with file:
            file.write(data[:header] + extra + data[header:])
            file.flush()
            os.fsync(file.fileno())
        if overwrite:
            with suppress(OSError):  # a new file, or a drive without permissions
                shutil.copymode(path, temporary)
            temporary.replace(path)
        else:
            try:
                rename_new(temporary, path)
            except RenameError:
                os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def resize_for_detection(
    image: np.ndarray,
    maximum_dimension: int,
) -> tuple[np.ndarray, float]:
    """
    Return a downscaled working copy and its scale relative to the source.

    A scale of 0.5 means one working-image pixel represents two source pixels.
    """
    height, width = image.shape[:2]
    largest = max(height, width)

    if largest <= maximum_dimension:
        return image.copy(), 1.0

    scale = maximum_dimension / largest
    resized = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def output_path_for(
    output_directory: Path,
    input_path: Path,
    index: int,
) -> Path:
    return output_directory / f"{input_path.stem}_p{index:02d}.png"


def folded_name(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()


def file_identity(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino


def sidecar_claims(path: Path, output_names: Collection[str]) -> bool:
    """Does the output name have an XMP, including Darktable edit copies?"""
    stem, ext = folded_name(path.stem), folded_name(path.suffix)
    own = {stem + ".xmp", stem + ext + ".xmp"}
    duplicate = re.compile(re.escape(stem) + r"_\d+" + re.escape(ext) + r"\.xmp")
    return not own.isdisjoint(output_names) or any(
        duplicate.fullmatch(name) for name in output_names if name.endswith(".xmp")
    )


def same_output(scans: Iterable[Path]) -> list[list[Path]]:
    """Groups of scans whose crops would get the same names, on any filesystem."""
    groups: dict[str, list[Path]] = defaultdict(list)
    for scan in scans:
        groups[folded_name(scan.stem)].append(scan)
    return [group for group in groups.values() if len(group) > 1]


def find_input_files(
    directory: Path,
    recursive: bool,
    extensions: Collection[str] = SUPPORTED_EXTENSIONS,
) -> list[Path]:
    iterator = directory.rglob("*") if recursive else directory.iterdir()

    return sorted(
        (
            path
            for path in iterator
            if path.is_file() and path.suffix.lower() in extensions
        ),
        key=lambda path: str(path).casefold(),
    )
