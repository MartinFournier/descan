"""Reviewer decisions, and the plan file they export to."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from descan.dates import format_range, parse_date

PLAN_VERSION = 1
STATUSES = ("dated", "unknown", "deferred")


@dataclass(frozen=True)
class Decision:
    """
    ``status`` None means no decision on the date. ``after`` places the photo
    right after another one, whatever either date is.
    """

    status: str | None = None
    date: str | None = None
    after: str | None = None

    @property
    def settled(self) -> bool:
        """Whether there is something to export."""
        return self.status in ("dated", "unknown") or self.after is not None


def load_decisions(db: sqlite3.Connection) -> dict[str, Decision]:
    return {
        row["photo_id"]: Decision(row["status"], row["date"], row["after_id"])
        for row in db.execute("SELECT * FROM decision ORDER BY photo_id")
    }


def save_decisions(db: sqlite3.Connection, changes: Mapping[str, Decision]) -> None:
    """Store decisions atomically; an empty Decision removes the row."""
    with db:
        for photo_id, decision in changes.items():
            db.execute("DELETE FROM decision WHERE photo_id = ?", (photo_id,))
            if decision != Decision():
                db.execute(
                    "INSERT INTO decision VALUES (?, ?, ?, ?)",
                    (photo_id, decision.status, decision.date, decision.after),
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


def place(ordered: Iterable[str], after: Mapping[str, str | None]) -> list[str]:
    """Move placed ids right after their anchor, otherwise keeping the order."""
    ordered = list(ordered)
    present = set(ordered)
    followers: dict[str, list[str]] = {}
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


def read_plan(path: Path) -> dict[str, Decision]:
    """Load and validate a plan; raises ValueError when it can't be trusted."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        version, entries = data["version"], data["photos"]
        if version != PLAN_VERSION:
            raise ValueError(f"unsupported plan version {version}")
        plan: dict[str, Decision] = {}
        for entry in entries:
            photo_id, status = entry["id"], entry.get("status")
            text = entry.get("date")
            if photo_id in plan:
                raise ValueError(f"{photo_id} is listed twice")
            if status not in (None, "dated", "unknown"):
                raise ValueError(f"{photo_id} has unknown status {status!r}")
            span = parse_date(text) if text else None
            if (status == "dated") != (span is not None):
                raise ValueError(f"{photo_id} has an invalid date {text!r}")
            plan[photo_id] = Decision(
                status, format_range(span) if span else None, entry.get("after")
            )
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path} is not a timeline plan ({error!r})") from error
    loop = find_cycle({key: decision.after for key, decision in plan.items()})
    if loop:
        raise ValueError(f"{loop} is placed after itself")
    return plan
