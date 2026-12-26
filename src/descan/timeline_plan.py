"""Reviewer decisions, and the plan file they export to."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import astuple, dataclass
from datetime import date
from pathlib import Path

from descan.dates import format_range, is_plausible, parse_date

PLAN_VERSION = 1
STATUSES = ("dated", "unknown", "deferred")
DOUBTED = "doubted"  # only in plans: approved, but probably wrong
PLAN_KEYS = {"id", "file", "status", "date", "after", "tag"}
MAX_TAG = 40
ABSENT = -1  # the person isn't in the photo


def safe_name(text: str) -> str:
    """Only letters, digits, apostrophes and single hyphens."""
    kept = (
        c if c.isalnum() or c in "'’" or unicodedata.category(c)[0] == "M" else "-"
        for c in unicodedata.normalize("NFC", text)
    )
    return re.sub("-+", "-", "".join(kept)).strip("-")


def clean_tag(text: str) -> str:
    """
    As it can stand in a file name: ``House in Laval`` is ``House-in-Laval``.

    Never has an underscore, so the tag of a renamed file can be told from the rest.
    """
    tag = safe_name(text).strip("-'’")
    if len(tag) > MAX_TAG:
        whole = tag[: MAX_TAG + 1].rpartition("-")[0]
        tag = (whole or tag[:MAX_TAG]).strip("-'’")
    return tag


@dataclass(frozen=True)
class Decision:
    """
    ``status`` None means no decision on the date. ``after`` places the photo
    right after another one, whatever either date is. ``basis`` names the guess an
    approved date came from: such a date must not become proof for the next guess.
    ``event`` is shared by photos confirmed to belong together; ``person`` is the face
    confirmed as the person being followed, or ABSENT; ``life`` lists the life events
    it belongs to. These only help to date photos and aren't exported. ``tag`` stands
    in the file name. ``bulk`` marks a date approved with others, unseen: it can't tell
    that the camera's clock was right. None means an older, unknown approval origin.
    """

    status: str | None = None
    date: str | None = None
    after: str | None = None
    basis: str | None = None
    event: str | None = None
    person: int | None = None
    life: tuple[str, ...] = ()
    tag: str | None = None
    bulk: bool | None = False

    @property
    def decided(self) -> bool:
        """Whether the date was decided; later is not a decision."""
        return self.status in ("dated", "unknown")

    @property
    def settled(self) -> bool:
        """Whether there is something to export."""
        return (
            self.decided
            or self.status == DOUBTED
            or self.after is not None
            or self.tag is not None
        )


def load_decisions(db: sqlite3.Connection) -> dict[str, Decision]:
    return {
        row["photo_id"]: Decision(
            row["status"],
            row["date"],
            row["after_id"],
            row["basis"],
            row["event_id"],
            row["person_face"],
            tuple(json.loads(row["life"] or "[]")),
            row["tag"],
            None if row["bulk"] < 0 else bool(row["bulk"]),
        )
        for row in db.execute("SELECT * FROM decision ORDER BY photo_id")
    }


def save_decisions(db: sqlite3.Connection, changes: Mapping[str, Decision]) -> None:
    """Store decisions atomically; an empty Decision removes the row."""
    with db:
        for photo_id, decision in changes.items():
            db.execute("DELETE FROM decision WHERE photo_id = ?", (photo_id,))
            if decision != Decision():
                *values, life, tag, bulk = astuple(decision)
                db.execute(
                    "INSERT INTO decision VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        photo_id,
                        *values,
                        json.dumps(life) if life else None,
                        tag,
                        -1 if bulk is None else bulk,
                    ),
                )


def find_cycle(after: Mapping[str, str | None]) -> str | None:
    """Return a photo whose placement leads back to itself, if any."""
    safe: set[str] = set()
    for start in after:
        trail: set[str] = set()
        current: str | None = start
        while current is not None and current not in safe:
            if current in trail:
                return current
            trail.add(current)
            current = after.get(current)
        safe |= trail
    return None


def place[T](ordered: Iterable[T], after: Mapping[T, T | None]) -> list[T]:
    """Move placed items right after their anchor, otherwise keeping the order."""
    ordered = list(ordered)
    present = set(ordered)
    followers: dict[T, list[T]] = {}
    roots = []
    for item in ordered:
        anchor = after.get(item)
        if anchor in present and anchor is not None:
            followers.setdefault(anchor, []).append(item)
        else:
            roots.append(item)
    result = []
    stack = roots[::-1]
    while stack:
        item = stack.pop()
        result.append(item)
        stack.extend(reversed(followers.get(item, [])))
    return result


def write_plan(
    path: Path, decisions: Mapping[str, Decision], names: Mapping[str, str]
) -> int:
    """Write settled decisions; the same decisions always give the same bytes."""
    entries = []
    for photo_id, decision in sorted(decisions.items()):
        if not decision.settled:
            continue
        status = None if decision.status == "deferred" else decision.status
        entry: dict[str, str] = {"id": photo_id}
        if photo_id in names:
            entry["file"] = names[photo_id]  # for people; matching uses the id
        if status:
            entry["status"] = status
        if status == "dated" and decision.date:
            entry["date"] = decision.date
        if decision.after:
            entry["after"] = decision.after
        if decision.tag:
            entry["tag"] = decision.tag
        entries.append(entry)
    text = json.dumps(
        {"version": PLAN_VERSION, "photos": entries}, indent=2, ensure_ascii=False
    )
    temporary = path.with_name(f"{path.name}.{os.urandom(4).hex()}.tmp")
    try:
        temporary.write_text(text + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return len(entries)


def looks_like_plan(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError):
        return False
    return isinstance(data, dict) and {"version", "photos"} <= data.keys()


def _without_repeats(pairs: list[tuple[str, object]]) -> dict[str, object]:
    found = dict(pairs)
    if len(found) < len(pairs):
        raise ValueError(f"a key is repeated in {pairs}")
    return found


def read_plan(path: Path) -> tuple[dict[str, Decision], dict[str, str]]:
    """
    Load and validate a plan: its decisions, and the file names it has for people.

    Raises ValueError when it can't be trusted.
    """
    try:
        content = path.read_text(encoding="utf-8")
        data = json.loads(content, object_pairs_hook=_without_repeats)
        version, entries = data["version"], data["photos"]
        if version != PLAN_VERSION:
            raise ValueError(f"unsupported plan version {version}")
        if not isinstance(entries, list) or len(data) > 2:
            raise ValueError("it must have a version and a list of photos, only")
        names: dict[str, str] = {}
        plan: dict[str, Decision] = {}
        for entry in entries:
            # People edit plans: a slip must not quietly drop a decision.
            wrong = {
                key
                for key, value in entry.items()
                if key not in PLAN_KEYS or not isinstance(value, str) or not value
            }
            if wrong:
                raise ValueError(f"{entry} has a wrong {', '.join(sorted(wrong))}")
            photo_id, status = entry["id"], entry.get("status")
            text = entry.get("date")
            tag = entry.get("tag")
            if status is None and "after" not in entry and not tag:
                raise ValueError(f"{photo_id} has no status, after or tag")
            if tag and tag != clean_tag(tag):
                raise ValueError(
                    f"{photo_id} has a tag that can't be used: {tag!r}. "
                    f"Try {clean_tag(tag)!r}"
                )
            if photo_id in plan:
                raise ValueError(f"{photo_id} is listed twice")
            if status not in (None, "dated", "unknown", DOUBTED):
                raise ValueError(f"{photo_id} has unknown status {status!r}")
            span = parse_date(text) if text else None
            if (status == "dated") != (span is not None) or (
                span and not is_plausible(span, date.today())
            ):
                raise ValueError(f"{photo_id} has an invalid date {text!r}")
            if "file" in entry:
                names[photo_id] = entry["file"]
            plan[photo_id] = Decision(
                status,
                format_range(span) if span else None,
                entry.get("after"),
                tag=tag,
            )
    except (
        KeyError,
        TypeError,
        AttributeError,
        RecursionError,
        json.JSONDecodeError,
    ) as error:
        raise ValueError(f"{path} is not a timeline plan ({error!r})") from error
    loop = find_cycle({key: decision.after for key, decision in plan.items()})
    if loop:
        raise ValueError(f"{loop} is placed after itself")
    return plan, names
