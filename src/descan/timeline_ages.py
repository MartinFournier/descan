"""
Years a photo can be from, by how old the person being followed looks in it.

Only for the person whose faces the reviewer confirms, once their birth is known.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Mapping
from datetime import date

import cv2
import numpy as np

from descan.dates import FIRST_PHOTOGRAPH, DateRange, format_range, parse_date
from descan.models import AGES, ModelMissing, model_path, network
from descan.timeline_evidence import Assessment
from descan.timeline_life import Life
from descan.timeline_plan import Decision

STARTS = (0, 10, 20, 30, 40, 50, 60)  # of the network's age groups; the last is open
SIZE, BORDER = 256, 16  # what it takes, and what is added around a face picture
MEAN, SPREAD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# On FG-NET, groups that add up to this held the real age for 91% of faces: 97% below
# ten, 85% from ten to nineteen. It was chosen on those same photos.
SURE = 0.9

Ages = tuple[int, int | None]  # youngest and oldest; None has no limit


def age_groups(picture: bytes) -> np.ndarray:
    """How likely each age group is, from a picture kept by ``faces``."""
    face = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR)
    if face is None:
        raise ValueError("could not decode the face")
    edge = cv2.BORDER_REPLICATE
    face = cv2.copyMakeBorder(face, BORDER, BORDER, BORDER, BORDER, edge)
    face = cv2.resize(face, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC)
    values = (cv2.cvtColor(face, cv2.COLOR_BGR2RGB) / 255 - MEAN) / SPREAD
    net = network(model_path(AGES))
    total = np.zeros(len(STARTS), np.float32)
    for view in (values, values[:, ::-1]):
        blob = np.ascontiguousarray(view.transpose(2, 0, 1)[None], np.float32)
        net.setInput(blob)
        scores = net.forward("age")[0]  # it can tell other things; they aren't read
        scores = np.exp(scores - scores.max())
        total += scores / scores.sum() / 2
    return total


def likely_ages(groups: np.ndarray) -> Ages:
    """The likeliest group, with its neighbours until that is sure enough."""
    first = last = int(groups.argmax())
    while groups[first : last + 1].sum() < SURE and last - first + 1 < len(groups):
        before = groups[first - 1] if first else -1.0
        after = groups[last + 1] if last + 1 < len(groups) else -1.0
        if before > after:
            first -= 1
        else:
            last += 1
    oldest = STARTS[last + 1] - 1 if last + 1 < len(STARTS) else None
    return STARTS[first], oldest


def read_ages(db: sqlite3.Connection, chosen: Mapping[str, int]) -> dict[str, Ages]:
    """Ages of the numbered face in each photo. Those read before are kept."""
    found: dict[str, np.ndarray] = {}
    for photo_id, number in chosen.items():
        row = db.execute(
            "SELECT picture, ages FROM face WHERE photo_id = ? AND number = ?",
            (photo_id, number),
        ).fetchone()
        if row is None:
            continue
        if row["ages"]:
            found[photo_id] = np.frombuffer(row["ages"], np.float32)
            continue
        try:
            groups = age_groups(row["picture"])
        except ModelMissing:
            logging.warning(
                "Ages can't be estimated. Run this once: descan-fetch-models faces"
            )
            break
        except (ValueError, cv2.error) as error:
            logging.warning("%s: no age (%s)", photo_id, error)
            continue
        found[photo_id] = groups
        with db:  # one by one, so that stopping halfway loses nothing
            db.execute(
                "UPDATE face SET ages = ? WHERE photo_id = ? AND number = ?",
                (groups.tobytes(), photo_id, number),
            )
    return {photo_id: likely_ages(groups) for photo_id, groups in found.items()}


def find_birth(life: Life) -> DateRange | None:
    return parse_date((life.dates or "").partition("/")[0])


def age_dates(
    person: Life,
    ages: Mapping[str, Ages],
    assessments: Mapping[str, Assessment],
    decisions: Mapping[str, Decision],
    today: date,
) -> dict[str, Assessment]:
    """Years when the person was that old, for photos without a good date."""
    birth = find_birth(person)
    if birth is None:
        return {}
    death = parse_date((person.dates or "").partition("/")[2])
    end = min(today.year, death.latest.year) if death else today.year
    results = {}
    for photo_id, (youngest, oldest) in ages.items():
        known = assessments.get(photo_id)
        if (
            known is None
            or known.trusted
            or decisions.get(photo_id, Decision()).decided
        ):
            continue
        first = max(birth.earliest.year + youngest, FIRST_PHOTOGRAPH.year)
        # Someone is nine until the day before their tenth birthday.
        last = end if oldest is None else min(birth.latest.year + oldest + 1, end)
        if first > last:
            continue
        shown = f"{youngest} or more" if oldest is None else f"{youngest} to {oldest}"
        results[photo_id] = Assessment(
            "face",
            None,
            [f"{person.name} looks {shown} years old, which is often wrong"],
            [format_range(DateRange(date(first, 1, 1), date(last, 12, 31)))],
        )
    return results
