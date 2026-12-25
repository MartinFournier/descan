"""``descan timeline scan``: record what every photo says about its date."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from descan.dates import FILENAME_DATE, parse_metadata_date
from descan.exiftool import read_metadata, require_image_hash
from descan.identity import BATCH_SIZE, photo_id
from descan.imageio import HEIF_EXTENSIONS, SUPPORTED_EXTENSIONS, find_input_files
from descan.safe_rename import main_sidecars
from descan.timeline_index import Journal, Written, read_journal, thumbnail_path

THUMBNAIL_SIZE = 480

CAPTURE_TAGS = {"DateTimeOriginal", "DateCreated", "GPSDateTime"}
DIGITIZED_TAGS = {"CreateDate", "DateTimeDigitized", "MediaCreateDate"}
OPTIONS = ["-G1", "-a", "-time:all", "-Make", "-Model", "-Software"] + [
    "-ExposureTime",
    "-FNumber",
    "-SerialNumber",
    "-ImageDataHash",
    "-GPSLatitude#",
    "-GPSLongitude#",
]


@dataclass
class Observation:
    source: str  # image, sidecar or filename
    tag: str
    kind: str
    raw: str
    date: str | None
    timezone: str | None = None


@dataclass
class PhotoFile:
    path: Path
    stamp: str
    photo_id: str
    camera: str | None = None
    software: str | None = None
    has_exposure: bool = False
    thumb_error: str | None = None
    observations: list[Observation] = field(default_factory=list)
    device: str | None = None  # this very camera, not just its model
    was: str | None = None  # the picture its sidecar was written for, if another


@dataclass
class Problem:
    """A file left out of the index."""

    path: Path
    reason: str


def file_stamp(image: Path, sidecar: Path | None) -> str:
    """Changes whenever the image or its sidecar does."""
    parts = []
    for path in (image, sidecar):
        if path:
            stat = path.stat()
            times = f"{stat.st_mtime_ns}:{stat.st_ctime_ns}"  # some edits keep mtime
            parts.append(f"{path.name}:{stat.st_size}:{times}")
    return "|".join(parts)


def is_unchanged(image: Path, stamp: str) -> bool:
    """Whether the image itself is still the file that was indexed."""
    try:
        now = file_stamp(image, None)
    except OSError:
        return False
    return stamp == now or stamp.startswith(f"{now}|")


def classify(group: str, tag: str) -> str:
    if group == "System":
        return "filesystem"
    if tag in CAPTURE_TAGS:
        return "capture"
    if tag in DIGITIZED_TAGS:
        return "digitized"
    return "other"  # edits, ICC profiles, ...


def metadata_observations(record: dict, source: str) -> list[Observation]:
    observations = []
    for key, value in record.items():
        group, _, tag = key.partition(":")
        # Without a full 4-digit year this is a time, an offset or a counter.
        if not re.match(r"\d{4}(?!\d)", str(value)) or not re.search("Date|Time", tag):
            continue
        zone = re.search(r"\d{2}:\d{2}.*?(Z|[+-]\d{2}:\d{2})$", str(value))
        observations.append(
            Observation(
                source,
                key,
                classify(group, tag),
                str(value),
                parse_metadata_date(value),
                zone[1] if zone else None,
            )
        )
    return observations


def gps_observation(record: dict, source: str) -> Observation | None:
    """Where it was taken, in signed degrees; 0, 0 is a camera without a fix."""
    for group in ("Composite", "XMP-exif"):
        try:
            latitude = float(record[f"{group}:GPSLatitude"])
            longitude = float(record[f"{group}:GPSLongitude"])
        except (KeyError, TypeError, ValueError):
            continue
        if (latitude or longitude) and abs(latitude) <= 90 and abs(longitude) <= 180:
            raw = f"{latitude:.6f}, {longitude:.6f}"
            return Observation(source, "GPS", "gps", raw, None)
    return None


def filename_observation(path: Path) -> Observation | None:
    """A date in the name. One descan wrote itself is a copy, not evidence."""
    applied = re.match(rf"({FILENAME_DATE.pattern})__.+?_(?:seq|p)\d+__", path.stem)
    if applied:
        return Observation("filename", "descan", "derived", applied[1], applied[1])
    found = re.search(
        r"(?<!\d)((?:19|20)\d{2})([-_]?)(\d{2})\2(\d{2})(?!\d)", path.stem
    )
    if found:
        parsed = parse_metadata_date(f"{found[1]}:{found[3]}:{found[4]}")
        if parsed and "X" not in parsed:
            return Observation("filename", "name", "filename", found[0], parsed)
    return None


def first_value(record: dict, *tags: str) -> str | None:
    for tag in tags:
        for key, value in record.items():
            if key.partition(":")[2] == tag and str(value).strip():
                return str(value).strip()
    return None


def device_of(record: dict, camera: str | None) -> str | None:
    """The camera by its serial number, or None if it can't be told from others."""
    serials = {
        key.partition(":")[0]: str(value).strip()
        for key, value in record.items()
        # exiftool gives 12E456 as a number, which others would share.
        if key.partition(":")[2] == "SerialNumber" and isinstance(value, str | int)
    }
    if not camera or not serials:
        return None
    # The standard tag, else what the maker or an editor calls it.
    serial = serials.get("ExifIFD") or serials[min(serials)]
    kept = re.sub(r"[\W_]", "", serial).upper()
    counted = kept in "01234567890" or kept in "9876543210"
    if len(kept) < 4 or len(set(kept)) == 1 or counted or not re.search(r"\d", kept):
        return None  # left blank, or filled in for every camera
    return f"{camera} no. {serial}"


def load_upright(source: Path) -> np.ndarray:
    """Decode to upright 8-bit BGR; raises when the image can't be decoded."""
    if source.suffix.lower() in HEIF_EXTENSIONS:
        import pillow_heif

        heif = pillow_heif.open_heif(source, convert_hdr_to_8bit=True)
        return np.asarray(heif.to_pillow().convert("RGB"))[:, :, ::-1].copy()
    data = np.fromfile(source, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError("could not decode the image")
    return image


def encode_jpeg(image: np.ndarray, size: int) -> bytes:
    """JPEG no larger than ``size`` pixels on its longest side."""
    scale = size / max(image.shape[:2])
    if scale < 1:
        shape = [max(1, round(side * scale)) for side in image.shape[1::-1]]
        image = cv2.resize(image, shape, interpolation=cv2.INTER_AREA)
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not success:
        raise ValueError("could not encode the image")
    return encoded.tobytes()


def render_thumbnail(source: Path, size: int = THUMBNAIL_SIZE) -> bytes:
    return encode_jpeg(load_upright(source), size)


def write_thumbnail(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    # Unique temp name: duplicates may be processed by two workers at once.
    temporary = target.with_name(f"{target.name}.{os.urandom(4).hex()}.tmp")
    try:
        temporary.write_bytes(data)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def previous_photo(photo: PhotoFile, sidecar: Path, journal: Journal) -> str | None:
    """The photo descan wrote this sidecar for, if the picture was replaced since."""
    ours = journal.written.get(photo.photo_id)
    was = journal.at.get(str(sidecar))
    if was and ours is None:
        then = journal.written[was]
        if any(
            o.source == "sidecar" and then.has(o.tag, o.date or o.raw)
            for o in photo.observations
        ):
            return was
    digest, was = journal.made.get(sidecar.stat().st_mtime_ns, (None, None))
    if (
        was
        and journal.written[was] is not ours
        and hashlib.sha256(sidecar.read_bytes()).hexdigest() == digest
    ):
        return was
    return None


def read_batch(
    batch: list[tuple[Path, Path | None, str]],
    directory: Path,
    journal: Journal,
) -> list[PhotoFile | Problem]:
    """
    Read images, given with their sidecar and stamp.

    ``journal`` has the values descan itself put in sidecars: copies, not evidence.
    """
    paths = [path for image, sidecar, _ in batch for path in (image, sidecar) if path]
    records = read_metadata(list(dict.fromkeys(paths)), *OPTIONS)

    results: list[PhotoFile | Problem] = []
    for image, sidecar, stamp in batch:
        record = records.get(image, {})
        try:
            identity = photo_id(image, record.get("File:ImageDataHash"))
        except OSError as error:
            results.append(Problem(image, error.strerror or str(error)))
            continue
        make, model = first_value(record, "Make"), first_value(record, "Model")
        if make and model and not model.lower().startswith(make.lower().split()[0]):
            model = f"{make} {model}"
        photo = PhotoFile(
            path=image,
            stamp=stamp,
            photo_id=identity,
            camera=model or make,
            software=first_value(record, "Software"),
            device=device_of(record, model or make),
            has_exposure=first_value(record, "ExposureTime", "FNumber") is not None,
            observations=metadata_observations(record, "image"),
        )
        if sidecar:
            photo.observations += [
                item
                for item in metadata_observations(records.get(sidecar, {}), "sidecar")
                if item.kind != "filesystem"
            ]
        extra = [
            gps_observation(record, "image"),
            gps_observation(records.get(sidecar, {}), "sidecar") if sidecar else None,
            filename_observation(image),
        ]
        photo.observations += [item for item in extra if item]
        if sidecar:
            try:
                photo.was = previous_photo(photo, sidecar, journal)
            except OSError as error:
                results.append(Problem(image, error.strerror or str(error)))
                continue
        for key in filter(None, (identity, photo.was)):
            ours = journal.written.get(key, Written())
            for item in photo.observations:
                if item.source == "sidecar" and ours.has(
                    item.tag, item.date or item.raw
                ):
                    item.kind = "derived"

        thumbnail = thumbnail_path(directory, identity)
        if not thumbnail.exists():
            try:
                data = render_thumbnail(image)
            except Exception as error:  # one bad file must not stop the scan
                photo.thumb_error = str(error) or type(error).__name__
            else:
                write_thumbnail(thumbnail, data)  # a full disk must
        results.append(photo)
    return results


def store(db: sqlite3.Connection, photo: PhotoFile) -> None:
    path = str(photo.path)
    db.execute(
        "INSERT INTO photo VALUES (?, ?) "
        "ON CONFLICT(id) DO UPDATE SET thumb_error = excluded.thumb_error",
        (photo.photo_id, photo.thumb_error),
    )
    db.execute("DELETE FROM file WHERE path = ?", (path,))
    db.execute(
        "INSERT INTO file VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            path,
            photo.photo_id,
            photo.stamp,
            photo.camera,
            photo.software,
            photo.has_exposure,
            photo.device,
        ),
    )
    if photo.was:
        db.execute(
            "INSERT OR IGNORE INTO became VALUES (?, ?)", (photo.photo_id, photo.was)
        )
    db.executemany(
        "INSERT OR REPLACE INTO observation VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (path, o.source, o.tag, o.kind, o.raw, o.date, o.timezone)
            for o in photo.observations
        ],
    )


def _batches[T](items: list[T]) -> Iterator[list[T]]:
    for start in range(0, len(items), BATCH_SIZE):
        yield items[start : start + BATCH_SIZE]


def is_utf8(path: Path) -> bool:
    try:
        str(path).encode()
        return True
    except UnicodeEncodeError:
        return False


def unreadable_folders(photos: Path) -> list[Path]:
    """Folders whose photos can't be listed, which doesn't mean they are gone."""
    found = [] if os.access(photos, os.R_OK | os.X_OK) else [photos]
    for root, names, _ in os.walk(photos):
        found += [
            Path(root, name)
            for name in names
            if not os.access(Path(root, name), os.R_OK | os.X_OK)
            and not Path(root, name).is_symlink()
        ]
    return found


def scan(db: sqlite3.Connection, photos: Path, directory: Path) -> dict[str, int]:
    """Bring the index up to date; commits per batch, so it can be resumed."""
    images = find_input_files(photos, True, SUPPORTED_EXTENSIONS | HEIF_EXTENSIONS)
    sidecars = main_sidecars(images)
    problems = [
        Problem(image, "its name isn't valid UTF-8, so give it another name")
        for image in images
        if not is_utf8(image)
    ]
    images = [image for image in images if is_utf8(image)]
    closed = unreadable_folders(photos)
    problems += [Problem(folder, "this folder can't be opened") for folder in closed]
    known = dict(db.execute("SELECT path, stamp FROM file"))
    # Stamps are taken before reading, so a change during the scan is seen next time.
    changed = []
    for image in images:
        try:
            stamp = file_stamp(image, sidecars[image])
        except OSError as error:
            problems.append(Problem(image, error.strerror or str(error)))
            continue
        if known.get(str(image)) == stamp:
            continue
        sidecar = sidecars[image]
        if sidecar and not os.access(sidecar, os.R_OK):
            problems.append(Problem(image, f"can't read {sidecar.name}"))
            continue
        changed.append((image, sidecar, stamp))
    if changed:
        require_image_hash()
    gone = {
        path
        for path in known.keys() - {str(image) for image in images}
        if not any(Path(path).is_relative_to(folder) for folder in closed)
    }

    with db:
        db.execute("INSERT OR REPLACE INTO meta VALUES ('photos', ?)", (str(photos),))
        db.executemany("DELETE FROM file WHERE path = ?", [(path,) for path in gone])

    journal = read_journal(db)
    pool = ThreadPoolExecutor(max_workers=os.cpu_count())
    try:
        jobs = pool.map(
            lambda batch: read_batch(batch, directory, journal), _batches(changed)
        )
        with tqdm(
            total=len(changed), unit="photo", disable=not sys.stderr.isatty()
        ) as bar:
            for batch in jobs:
                with db:
                    for photo in batch:
                        if isinstance(photo, Problem):
                            problems.append(photo)
                        else:
                            store(db, photo)
                bar.update(len(batch))
    finally:
        pool.shutdown(cancel_futures=True)

    unreadable = db.execute(
        "SELECT path, thumb_error FROM file JOIN photo ON photo.id = photo_id "
        "WHERE thumb_error IS NOT NULL ORDER BY path"
    ).fetchall()
    for row in unreadable:
        logging.warning("%s: no thumbnail (%s)", row["path"], row["thumb_error"])
    for problem in problems:
        name = os.fsencode(problem.path).decode(errors="replace")
        logging.warning("%s: left out (%s)", name, problem.reason)
    return {
        "files": len(images),
        "skipped": len(problems),
        "read": len(changed),
        "removed": len(gone),
        "photos": db.execute("SELECT COUNT(DISTINCT photo_id) FROM file").fetchone()[0],
        "unreadable": len(unreadable),
    }
