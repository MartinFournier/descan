"""Suggest corrections for cameras whose clock was set wrong."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from itertools import groupby

from descan.dates import DateRange, parse_date
from descan.stamps import year_is_inferred
from descan.timeline_evidence import Assessment, Photo, recorded_date
from descan.timeline_plan import DOUBTED, Decision

MIN_DAYS = 2  # approved photos must agree on this many different days

Shift = tuple[str, int]  # ("years", 1) or ("days", -30)


def _shifts_between(recorded: date, actual: date) -> set[Shift]:
    """A year too many or a number of days: other photos tell which it was."""
    shifts = {("days", (actual - recorded).days)}
    if (recorded.month, recorded.day) == (actual.month, actual.day):
        shifts.add(("years", actual.year - recorded.year))
    return shifts


def _apply(recorded: date, shift: Shift) -> date | None:
    unit, amount = shift
    try:
        if unit == "years":
            return recorded.replace(year=recorded.year + amount)
        return recorded + timedelta(days=amount)
    except (ValueError, OverflowError):  # February 29
        return None


def _describe(shift: Shift) -> str:
    unit, amount = shift
    count = abs(amount)
    name = unit if count > 1 else unit[:-1]
    return f"{count} {name} {'slow' if amount > 0 else 'fast'}"


@dataclass
class _Day:
    """What the reviewer decided about the photos of one recorded day."""

    recorded: date
    exact: list[date] = field(default_factory=list)
    ranges: list[DateRange] = field(default_factory=list)

    def allowed(self, shifts: set[Shift] | None = None) -> set[Shift]:
        """Those of the shifts (default: any) that give every approved date."""
        found = [_shifts_between(self.recorded, actual) for actual in self.exact]
        shifts = set.intersection(*found, *([] if shifts is None else [shifts]))
        return {
            shift
            for shift in shifts
            if (fixed := _apply(self.recorded, shift))
            and all(span.earliest <= fixed <= span.latest for span in self.ranges)
        }


def _runs(days: list[_Day]) -> Iterator[tuple[Shift, list[_Day]]]:
    """Longest stretches between exactly dated days that agree on one shift."""
    agreed: set[Shift] = set()  # up to the last exactly dated day
    left: set[Shift] = set()  # after the ranges seen since
    run: list[_Day] = []
    for day in days:
        if run:
            left = day.allowed(left)
            if left and day.exact:
                agreed = left
                run.append(day)
            if left:
                continue
            yield max(agreed), run  # "years" rather than "days"
            run = []
        if day.exact and (left := day.allowed()):
            agreed = left
            run = [day]
    if run:
        yield max(agreed), run


def _unverified_approval(decision: Decision, recorded: date) -> bool:
    """Legacy dates matching the clock may have been approved with Select all."""
    return decision.bulk is True or (
        decision.bulk is None and _fits(recorded, [decision.date or ""])
    )


def clock_corrections(
    photos: Mapping[str, Photo], decisions: Mapping[str, Decision], today: date
) -> dict[str, Assessment]:
    """
    Corrected dates for undecided photos, from approved ones by the same camera.

    Also for photos approved in bulk, and legacy approvals agreeing with the camera.
    Their dates cannot establish that the clock was right. Older independently
    corrected dates can still serve as evidence.

    That is one camera, by its serial number: another of the same model has its own
    clock, so photos that don't say which one took them are left out.
    A clock can be reset or put right at any time, so a correction covers only
    photos the camera dated between approved ones that agree, never beyond them.
    """
    cameras: dict[str, list[tuple[date, str]]] = defaultdict(list)
    for photo in photos.values():
        recorded = recorded_date(photo)
        if photo.device and photo.has_exposure and recorded:
            cameras[photo.device].append((recorded, photo.id))

    results: dict[str, Assessment] = {}
    for members in cameras.values():
        members.sort()
        days = []
        for recorded, group in groupby(members, key=lambda member: member[0]):
            day = _Day(recorded)
            for _, photo_id in group:
                decision = decisions.get(photo_id, Decision())
                span = parse_date(decision.date) if decision.date else None
                if (
                    not span
                    or decision.basis
                    or _unverified_approval(decision, recorded)
                ):
                    continue
                if span.earliest == span.latest:
                    day.exact.append(span.earliest)
                else:
                    day.ranges.append(span)
            if day.exact or day.ranges:
                days.append(day)

        for shift, run in _runs(days):
            if not shift[1] or len(run) < MIN_DAYS:
                continue
            reason = (
                f"Camera clock looks {_describe(shift)}, "
                f"from approved photos on {len(run)} days around it"
            )
            for recorded, photo_id in members:
                if not run[0].recorded <= recorded <= run[-1].recorded:
                    continue
                decision = decisions.get(photo_id, Decision())
                if decision.decided and not _unverified_approval(decision, recorded):
                    continue
                fixed = _apply(recorded, shift)
                photo = photos[photo_id]
                printed = (
                    [] if year_is_inferred(photo.stamp or "") else photo.stamp_dates
                )
                if (
                    not fixed
                    or fixed > today
                    or (printed and not _fits(fixed, printed))
                ):
                    continue
                reasons = [reason, f"The file says {recorded.isoformat()}"]
                if decision.decided:
                    if _fits(fixed, [decision.date or ""]):
                        continue
                    reasons.append(
                        "Older approval may not have been checked individually"
                        if decision.bulk is None
                        else "You approved its date together with others"
                    )
                results[photo_id] = Assessment("clock", fixed.isoformat(), reasons)
    return results


def hold_doubted(
    photos: Mapping[str, Photo], decisions: Mapping[str, Decision], today: date
) -> dict[str, Decision]:
    """The decisions, with "doubted" for dates a correction contradicts. Lists them."""
    kept = dict(decisions)
    for key, found in clock_corrections(photos, decisions, today).items():
        if key not in kept or not kept[key].decided:
            continue
        previous = kept[key]
        origin = (
            "older approval with unknown provenance"
            if previous.bulk is None
            else 'approved with "Select all"'
        )
        logging.warning(
            "%s: left out %s, %s: the camera's clock looks wrong, and it may be %s. "
            "Choose in `review`.",
            photos[key].paths[0],
            previous.date,
            origin,
            found.suggested,
        )
        kept[key] = replace(
            kept[key], status=DOUBTED, date=None, basis=None, bulk=False
        )
    return kept


def _fits(day: date, printed: list[str]) -> bool:
    spans = [parse_date(text) for text in printed]
    return any(span and span.earliest <= day <= span.latest for span in spans)
