"""
``descan timeline events``: find photos that show the same scene.

A network proposes look-alikes, then local features must line up geometrically.
The same place isn't the same day, so matches are only shown; a person confirms
which photos belong to one event.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import sys
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from descan.dates import DateRange, format_range, parse_date
from descan.imageio import read_image
from descan.models import network
from descan.timeline_evidence import Assessment
from descan.timeline_index import thumbnail_path
from descan.timeline_plan import Decision

KIND = "scene-1"  # change when the network or its input does
NEIGHBOURS = 10
MIN_LIKENESS = 0.5
# On 347 INRIA Holidays photos: 54% of same-scene pairs found, 208 of 209 right.
# The limits were chosen on those same photos, so expect somewhat worse on others.
SAME_SCENE = 25
COPY_LIKENESS, COPY_SHARE = 0.85, 0.3
EVENT_DAYS = 14  # dates further apart than this contradict one event


@dataclass(frozen=True)
class Match:
    likeness: float
    points: int  # features that line up
    share: float  # of the features that could have

    @property
    def same_scene(self) -> bool:
        return self.points >= SAME_SCENE

    @property
    def same_picture(self) -> bool:
        """Another scan or crop of the print, or a shot moments apart."""
        return (
            self.same_scene
            and self.likeness >= COPY_LIKENESS
            and self.share >= COPY_SHARE
        )


def embed(image: np.ndarray, model: Path) -> np.ndarray:
    work = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA)
    rgb = work[:, :, ::-1].astype(np.float32) / 255
    normal = (rgb - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
    net = network(model)
    net.setInput(normal.transpose(2, 0, 1)[None].astype(np.float32))
    vector = net.forward()[0, 0]
    return (vector / np.linalg.norm(vector)).astype(np.float32)


def load_features(
    db: sqlite3.Connection, kind: str = KIND
) -> tuple[list[str], np.ndarray]:
    rows = db.execute(
        "SELECT photo_id, vector FROM feature WHERE kind = ? "
        "AND photo_id IN (SELECT photo_id FROM file) ORDER BY photo_id",
        (kind,),
    ).fetchall()
    if not rows:
        return [], np.zeros((0, 1), np.float32)
    vectors = np.stack([np.frombuffer(row["vector"], np.float16) for row in rows])
    return [row["photo_id"] for row in rows], vectors.astype(np.float32)


def local_features(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    points, found = cv2.SIFT.create(800).detectAndCompute(gray, None)
    if found is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32)
    rooted = np.sqrt(found / (found.sum(axis=1, keepdims=True) + 1e-6))
    return np.array([p.pt for p in points], np.float32), rooted.astype(np.float32)


def line_up(
    first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray]
) -> tuple[int, float]:
    """Matching points consistent with one scene, and as a flat picture's share."""
    (at_a, a), (at_b, b) = first, second
    if min(len(a), len(b)) < 8:
        return 0, 0.0
    likeness = a @ b.T
    best = np.argpartition(-likeness, 1, axis=1)[:, :2]
    values = np.take_along_axis(likeness, best, axis=1)
    order = np.argsort(-values, axis=1)
    values = np.take_along_axis(values, order, axis=1)
    near, second_near = np.sqrt(np.maximum(0, 2 - 2 * values)).T
    kept = np.flatnonzero(near < 0.8 * second_near)
    if len(kept) < 8:
        return 0, 0.0
    source = at_a[kept]
    target = at_b[np.take_along_axis(best, order, axis=1)[kept, 0]]
    try:
        _, scene = cv2.findFundamentalMat(
            source, target, cv2.USAC_MAGSAC, 2.0, 0.999, 2000
        )
        _, flat = cv2.findHomography(source, target, cv2.USAC_MAGSAC, 3.0)
    except cv2.error:  # degenerate points
        return 0, 0.0
    points = 0 if scene is None else int(scene.sum())
    share = 0.0 if flat is None else float(flat.sum()) / min(len(a), len(b))
    return points, share


def find_events(db: sqlite3.Connection, directory: Path, model: Path) -> dict[str, int]:
    """Describe new photos and check their look-alikes. Commits as it goes."""
    quiet = not sys.stderr.isatty()
    waiting = [
        row["photo_id"]
        for row in db.execute(
            "SELECT DISTINCT photo_id FROM file WHERE photo_id NOT IN "
            "(SELECT photo_id FROM feature WHERE kind = ?) ORDER BY photo_id",
            (KIND,),
        )
        if thumbnail_path(directory, row["photo_id"]).exists()
    ]

    # One damaged thumbnail must not stop the rest; it is tried again next time.
    def describe(photo_id: str) -> bytes | None:
        try:
            image = read_image(thumbnail_path(directory, photo_id))
            return embed(image, model).astype(np.float16).tobytes()
        except (OSError, ValueError, cv2.error) as error:
            logging.warning("%s: %s", photo_id, error)
            return None

    @lru_cache(maxsize=1500)
    def features(photo_id: str) -> tuple[np.ndarray, np.ndarray]:
        return local_features(read_image(thumbnail_path(directory, photo_id)))

    def compare(pair: tuple[str, str, float]) -> tuple[int, float] | None:
        try:
            return line_up(features(pair[0]), features(pair[1]))
        except (OSError, ValueError, cv2.error) as error:
            logging.warning("%s and %s: %s", pair[0], pair[1], error)
            return None

    described = 0
    pool = ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 1) // 2))
    try:
        jobs = pool.map(describe, waiting)
        for photo_id, vector in tqdm(
            zip(waiting, jobs, strict=True),
            total=len(waiting),
            unit="photo",
            disable=quiet,
        ):
            if vector is None:
                continue
            described += 1
            with db:
                db.execute(
                    "INSERT OR REPLACE INTO feature VALUES (?, ?, ?)",
                    (photo_id, KIND, vector),
                )

        pairs = _look_alikes(db)
        checked = pool.map(compare, pairs)
        for (first, second, likeness), result in tqdm(
            zip(pairs, checked, strict=True),
            total=len(pairs),
            unit="pair",
            disable=quiet,
        ):
            if result is None:
                continue
            with db:
                db.execute(
                    "INSERT OR REPLACE INTO pair VALUES (?, ?, ?, ?, ?)",
                    (first, second, likeness, *result),
                )
    finally:
        pool.shutdown(cancel_futures=True)
    matches = load_matches(db)
    return {
        "described": described,
        "pairs": len(pairs),
        "scenes": sum(map(len, matches.values())) // 2,
        "copies": sum(
            m.same_picture for found in matches.values() for m in found.values()
        )
        // 2,
    }


def _look_alikes(db: sqlite3.Connection) -> list[tuple[str, str, float]]:
    """Each photo's closest others, except pairs already checked."""
    ids, vectors = load_features(db)
    done = {(row[0], row[1]) for row in db.execute("SELECT first, second FROM pair")}
    found: dict[tuple[str, str], float] = {}
    count = min(NEIGHBOURS + 1, len(ids))
    for start in range(0, len(ids), 1000):
        likeness = vectors[start : start + 1000] @ vectors.T
        nearest = np.argpartition(-likeness, count - 1, axis=1)[:, :count]
        for row, others in enumerate(nearest):
            for other in others:
                value = float(likeness[row, other])
                if other == start + row or value < MIN_LIKENESS:
                    continue
                first, second = sorted((ids[start + row], ids[other]))
                if (first, second) not in done:
                    found[first, second] = value
    return [(first, second, value) for (first, second), value in sorted(found.items())]


def load_matches(db: sqlite3.Connection) -> dict[str, dict[str, Match]]:
    """Same-scene matches of each photo."""
    matches: dict[str, dict[str, Match]] = defaultdict(dict)
    for row in db.execute(
        "SELECT * FROM pair WHERE points >= ? ORDER BY first, second", (SAME_SCENE,)
    ):
        match = Match(row["likeness"], row["points"], row["share"])
        matches[row["first"]][row["second"]] = match
        matches[row["second"]][row["first"]] = match
    return dict(matches)


def approved_date(decisions: Mapping[str, Decision], photo_id: str) -> DateRange | None:
    """A date a person gave the photo, not one borrowed from others."""
    decision = decisions.get(photo_id, Decision())
    return parse_date(decision.date) if decision.date and not decision.basis else None


def _undecided(decisions: Mapping[str, Decision], photo_id: str) -> bool:
    return not decisions.get(photo_id, Decision()).decided


def _shared_span(spans: list[DateRange]) -> DateRange | None:
    """When all the dates can be of one event; None if they're too far apart."""
    last_start = max(span.earliest for span in spans)
    first_end = min(span.latest for span in spans)
    if last_start <= first_end:
        return DateRange(last_start, first_end)
    if last_start - first_end > timedelta(days=EVENT_DAYS):
        return None
    # 1993 and 1994 touch, but that doesn't make it New Year's Eve.
    return DateRange(
        min(span.earliest for span in spans), max(span.latest for span in spans)
    )


def event_dates(
    assessments: Mapping[str, Assessment], decisions: Mapping[str, Decision]
) -> dict[str, Assessment]:
    """What confirmed events say about their photos that have no decision yet."""
    results: dict[str, Assessment] = {}
    events: dict[str, list[str]] = defaultdict(list)
    for photo_id, decision in decisions.items():
        if decision.event and photo_id in assessments:
            events[decision.event].append(photo_id)

    for members in events.values():
        spans = [span for m in members if (span := approved_date(decisions, m))]
        if not spans:
            continue
        shared = _shared_span(spans)
        reason = f"Same event as {len(spans)} photo(s) you dated"
        for member in members:
            if not _undecided(decisions, member):
                continue
            known = assessments[member]
            if shared:
                guess = _from_event(known, shared, reason)
            elif known.trusted or known.group == "clock":
                guess = None
            else:
                guess = Assessment(
                    "event",
                    None,
                    ["This event's approved dates are far apart; split it?"],
                )
            if guess:
                results[member] = guess
    return results


def count_helped(
    assessments: Mapping[str, Assessment],
    decisions: Mapping[str, Decision],
    matches: Mapping[str, Mapping[str, Match]],
) -> dict[str, int]:
    """
    How many photos without a date would get one to consider if this one had one.

    Only first steps count: not what those photos would lead to in turn.
    """
    events: dict[str, set[str]] = defaultdict(set)
    for photo_id, decision in decisions.items():
        if decision.event and photo_id in assessments:
            events[decision.event].add(photo_id)
    dated = {key for key in decisions if approved_date(decisions, key)}
    lost = {
        key
        for key, known in assessments.items()
        if _undecided(decisions, key) and not known.suggested and not known.trusted
    }
    # Once per event, not per photo: an event can hold thousands.
    waiting = {
        event: members & lost
        for event, members in events.items()
        if members.isdisjoint(dated)
    }
    helped = {}
    for photo_id in assessments:
        if not _undecided(decisions, photo_id):
            continue
        event = decisions.get(photo_id, Decision()).event or ""
        members = waiting.get(event, set())
        scene = {
            other
            for other in matches.get(photo_id, {})
            if other in lost
            and other not in members
            and matches[other].keys().isdisjoint(dated)
        }
        count = len(members) - (photo_id in members) + len(scene - {photo_id})
        if count:
            helped[photo_id] = count
    return helped


def _from_event(known: Assessment, shared: DateRange, reason: str) -> Assessment | None:
    """The event's date for one photo; None when the photo's own already fits."""
    text = format_range(shared)
    if known.trusted or known.group == "clock":

        def fits(day: str | None) -> bool:
            own = parse_date(day or "")
            return bool(own and _shared_span([own, shared]))

        if fits(known.suggested):
            return None
        # Only what the photo itself carries; names are on offer too.
        near = [day for day in known.own if fits(day)]
        if len(near) == 1:
            if not known.suggested:  # which reading of a stamp is right
                return Assessment(known.group, near[0], [reason], [text])
            found = f"{reason}, which fits its own date {near[0]}"
            return Assessment("check", near[0], [found], [text])
        if near and not known.suggested:
            return None
        says = known.suggested or " or ".join(known.own)
    else:
        own = parse_date(known.suggested or "")
        if not own:
            return Assessment("event", text, [reason])
        if common := own.common(shared):
            return Assessment("event", format_range(common), [reason], [text])
        says = str(known.suggested)
    return Assessment(
        "check", None, [f"{reason}, but this one says {says}"], [text], conflict=True
    )


def scene_dates(
    assessments: Mapping[str, Assessment],
    decisions: Mapping[str, Decision],
    matches: Mapping[str, Mapping[str, Match]],
    names: Mapping[str, str],
) -> dict[str, Assessment]:
    """Dates of approved photos of the same scene, for photos without a good one."""
    results: dict[str, Assessment] = {}
    for photo_id, found in matches.items():
        if photo_id not in assessments or not _undecided(decisions, photo_id):
            continue
        if assessments[photo_id].trusted:
            continue
        dated = [
            (match, other, span)
            for other, match in found.items()
            if other in names and (span := approved_date(decisions, other))
        ]
        if not dated:
            continue
        dated.sort(key=lambda item: (-item[0].same_picture, -item[0].points, item[1]))
        dates = list(dict.fromkeys(format_range(span) for _, _, span in dated))[:4]
        match, other, _ = dated[0]
        if not match.same_picture:
            reason = f"Same place as {names[other]}, maybe another day"
            results[photo_id] = Assessment("event", None, [reason], dates)
            continue
        reason = f"Almost the same picture as {names[other]}"
        common: DateRange | None = dated[0][2]
        for copy, _, span in dated:
            if copy.same_picture and common:
                common = common.common(span)
        if not common:
            reason += ", but such pictures have different dates"
            results[photo_id] = Assessment("event", None, [reason], dates)
            continue
        says = assessments[photo_id].suggested
        own = parse_date(says or "")
        if own and not own.overlaps(common):
            reason += f", but this one says {says}"
            results[photo_id] = Assessment(
                "check", None, [reason], dates, conflict=True
            )
            continue
        best = (own and own.common(common)) or common
        results[photo_id] = Assessment("event", format_range(best), [reason], dates)
    return results
