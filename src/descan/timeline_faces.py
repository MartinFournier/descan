"""
``descan timeline faces``: follow one person through the collection.

Faces are only compared with faces a reviewer confirmed. Linking them on their own
goes wrong quickly: relatives look alike, and a child looks little like the adult.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import sys
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from descan.dates import DateRange, format_range, parse_date
from descan.orient import load_face_detector
from descan.timeline_evidence import Assessment
from descan.timeline_index import first_present
from descan.timeline_plan import Decision
from descan.timeline_scan import encode_jpeg, load_upright

READER = 1  # change when detection or the network does; it renumbers faces
WORK_SIZE = 1600
MIN_FACE = 32  # pixels at that size; smaller ones carry too little detail
MIN_SCORE = 0.8
# On FG-NET, 1 in 100 strangers scores above 0.43. These limits were chosen on the
# same photos they were tested on.
MIN_LIKENESS = 0.35
# With 8 dated photos spread over a life, the years offered were right for 83% of
# FG-NET, with 3 for half. With the 8 youngest dated, only 26% of older ages were.
MIN_DATED = 8
MAX_SPAN_YEARS = 4  # vaguer dates say too little about an age
CLOSE = 0.1  # how far below the best match still counts for the date
MARGIN_YEARS = 3
SAME_FACE = 0.9  # of one face, found again in the same photo


@dataclass(frozen=True)
class Face:
    vector: np.ndarray
    picture: bytes


@dataclass(frozen=True)
class Faces:
    """Every face found; ``owners`` holds its photo and number there."""

    owners: list[tuple[str, int]]
    vectors: np.ndarray

    def chosen(self, decisions: Mapping[str, Decision]) -> dict[str, int]:
        """Row of the confirmed face of each photo that has one."""
        return {
            photo_id: row
            for row, (photo_id, number) in enumerate(self.owners)
            if decisions.get(photo_id, Decision()).person == number
        }


_tools = threading.local()  # neither network can be shared by threads


def _load_tools(model: Path) -> tuple[cv2.FaceDetectorYN, cv2.FaceRecognizerSF]:
    if getattr(_tools, "model", None) != model:
        detector = load_face_detector()
        if detector is None:
            raise FileNotFoundError("The bundled face detector could not be loaded.")
        detector.setScoreThreshold(MIN_SCORE)
        _tools.loaded = detector, cv2.FaceRecognizerSF.create(str(model), "")
        _tools.model = model
    return _tools.loaded


def find_faces(image: np.ndarray, model: Path) -> list[Face]:
    """Faces, largest first."""
    detector, recognizer = _load_tools(model)
    scale = min(1.0, WORK_SIZE / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
    detector.setInputSize(image.shape[1::-1])
    _, found = detector.detect(image)
    faces = []
    for box in sorted([] if found is None else found, key=lambda f: -f[2] * f[3]):
        if min(box[2], box[3]) < MIN_FACE:
            continue
        aligned = recognizer.alignCrop(image, box)
        vector = recognizer.feature(aligned)[0]
        vector = vector / max(float(np.linalg.norm(vector)), 1e-6)
        faces.append(Face(vector, encode_jpeg(aligned, 112)))
    return faces


def read_faces(db: sqlite3.Connection, model: Path) -> dict[str, int]:
    """Read photos not read yet. Commits per photo."""
    copies: dict[str, list[Path]] = {}
    for row in db.execute(
        "SELECT photo_id, path FROM file WHERE photo_id NOT IN "
        "(SELECT photo_id FROM face_reading WHERE reader = ?) ORDER BY path",
        (READER,),
    ):
        copies.setdefault(row["photo_id"], []).append(Path(row["path"]))
    paths = {photo_id: first_present(found) for photo_id, found in copies.items()}
    counts = {"read": 0, "unreadable": 0}
    # Each network otherwise warns that it runs on the CPU.
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)

    def work(path: Path) -> list[Face] | Exception:
        try:
            return find_faces(load_upright(path), model)
        except Exception as error:  # one bad file must not stop the rest
            return error

    # Each worker holds a full-size photo.
    pool = ThreadPoolExecutor(max_workers=max(1, min(4, (os.cpu_count() or 1) // 2)))
    try:
        results = pool.map(work, paths.values())
        for (photo_id, path), result in tqdm(
            zip(paths.items(), results, strict=True),
            total=len(paths),
            unit="photo",
            disable=not sys.stderr.isatty(),
        ):
            if isinstance(result, Exception):
                logging.warning("%s: %s", path, result)
                counts["unreadable"] += 1
                continue
            with db:
                if not _keep_confirmed(db, photo_id, result):
                    logging.warning(
                        "%s: the face you confirmed wasn't found this time; "
                        "pick it again in review",
                        path,
                    )
                db.execute("DELETE FROM face WHERE photo_id = ?", (photo_id,))
                db.executemany(
                    "INSERT INTO face VALUES (?, ?, ?, ?, NULL)",
                    [
                        (
                            photo_id,
                            number,
                            face.vector.astype(np.float16).tobytes(),
                            face.picture,
                        )
                        for number, face in enumerate(result)
                    ],
                )
                db.execute(
                    "INSERT OR REPLACE INTO face_reading VALUES (?, ?)",
                    (photo_id, READER),
                )
            counts["read"] += 1
    finally:
        pool.shutdown(cancel_futures=True)
    faces = load_faces(db)
    counts["faces"] = len(faces.owners)
    counts["photos"] = len({photo_id for photo_id, _ in faces.owners})
    return counts


def _keep_confirmed(db: sqlite3.Connection, photo_id: str, found: list[Face]) -> bool:
    """Point a confirmed face at its new number; False if it had to be forgotten."""
    row = db.execute(
        "SELECT number, vector FROM face JOIN decision USING (photo_id) "
        "WHERE photo_id = ? AND number = person_face",
        (photo_id,),
    ).fetchone()
    if row is None:
        return True
    old = np.frombuffer(row["vector"], np.float16).astype(np.float32)
    likeness = [
        float(face.vector @ old) if face.vector.shape == old.shape else 0.0
        for face in found
    ]
    best = max(range(len(found)), key=likeness.__getitem__, default=None)
    same = best is not None and likeness[best] >= SAME_FACE
    db.execute(
        "UPDATE decision SET person_face = ? WHERE photo_id = ?",
        (best if same else None, photo_id),
    )
    return same


def load_faces(db: sqlite3.Connection) -> Faces:
    rows = db.execute(
        "SELECT photo_id, number, vector FROM face "
        "WHERE photo_id IN (SELECT photo_id FROM file) ORDER BY photo_id, number"
    ).fetchall()
    vectors = [np.frombuffer(row["vector"], np.float16) for row in rows]
    return Faces(
        [(row["photo_id"], row["number"]) for row in rows],
        np.array(vectors, np.float32).reshape(len(rows), -1 if rows else 128),
    )


def face_picture(db: sqlite3.Connection, photo_id: str, number: int) -> bytes | None:
    row = db.execute(
        "SELECT picture FROM face WHERE photo_id = ? AND number = ?",
        (photo_id, number),
    ).fetchone()
    return row["picture"] if row else None


def propose(
    faces: Faces, decisions: Mapping[str, Decision]
) -> dict[str, tuple[float, int]]:
    """Likeness and number of the best face in photos not looked at yet."""
    known = list(faces.chosen(decisions).values())
    if not known:
        return {}
    likeness = (faces.vectors @ faces.vectors[known].T).max(axis=1)
    best: dict[str, tuple[float, int]] = {}
    for (photo_id, number), value in zip(faces.owners, likeness, strict=True):
        if (
            value >= MIN_LIKENESS
            and decisions.get(photo_id, Decision()).person is None
            and value > best.get(photo_id, (0.0, 0))[0]
        ):
            best[photo_id] = float(value), number
    return best


def face_suggestions(
    assessments: Mapping[str, Assessment],
    decisions: Mapping[str, Decision],
    faces: Faces,
    today: date,
) -> dict[str, Assessment]:
    """
    Years the person looked most alike, for their photos without a good date.

    It can't see past the dated ages: someone older than all of them gets years that
    are too early.
    """
    chosen = faces.chosen(decisions)
    dated: list[tuple[int, DateRange]] = []
    for photo_id, row in chosen.items():
        decision = decisions[photo_id]
        # A borrowed date, such as an accepted guess from here, proves nothing.
        span = parse_date(decision.date or "") if not decision.basis else None
        if (
            span
            and span.earliest <= today
            and span.latest.year - span.earliest.year <= MAX_SPAN_YEARS
        ):
            dated.append((row, span))
    if len(dated) < MIN_DATED:
        return {}
    known = faces.vectors[[row for row, _ in dated]]
    results = {}
    for photo_id, row in chosen.items():
        base = assessments.get(photo_id)
        if base is None or base.trusted or decisions[photo_id].decided:
            continue
        likeness = known @ faces.vectors[row]
        best = float(likeness.max())
        if best < MIN_LIKENESS:
            continue
        spans = [
            span
            for value, (_, span) in zip(likeness, dated, strict=True)
            if value >= best - CLOSE
        ]
        first = max(1, min(span.earliest.year for span in spans) - MARGIN_YEARS)
        last = max(span.latest.year for span in spans) + MARGIN_YEARS
        years = DateRange(date(first, 1, 1), date(min(last, today.year), 12, 31))
        results[photo_id] = Assessment(
            "face",
            None,
            ["A guess from the face, only good near the ages you dated"],
            [format_range(years)],
        )
    return results
