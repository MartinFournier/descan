"""``descan timeline review``: decide dates in a browser, on this machine only."""

from __future__ import annotations

import json
import logging
import re
import secrets
import sqlite3
import threading
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import date
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlsplit

from descan.dates import format_range, is_plausible, parse_date
from descan.timeline_ages import age_dates, find_birth, read_ages
from descan.timeline_batches import batch_dates, load_batches
from descan.timeline_clock import clock_corrections
from descan.timeline_events import (
    count_helped,
    event_dates,
    load_features,
    load_matches,
    scene_dates,
)
from descan.timeline_evidence import (
    GROUPS,
    GUESSES,
    Assessment,
    assess,
    load_photos,
    with_guess,
)
from descan.timeline_faces import (
    face_picture,
    face_suggestions,
    load_faces,
    propose,
)
from descan.timeline_index import stamp_path, thumbnail_path
from descan.timeline_life import (
    Life,
    Limit,
    clip,
    find_limit,
    is_near,
    load_lives,
    location,
    make_life,
    narrow,
    save_lives,
)
from descan.timeline_names import name_dates
from descan.timeline_plan import (
    ABSENT,
    Decision,
    clean_tag,
    find_cycle,
    load_decisions,
    save_decisions,
)
from descan.timeline_scan import is_unchanged, render_thumbnail
from descan.timeline_tags import TagOffer, suggest_tag, words

PAGE_SIZE = 100
LARGE_SIZE = 1800
SIMILAR = 40
OFFERS = 4  # life events proposed for one photo
# Dates that may be approved without being looked at, once they agree.
BULK_GROUPS = ("camera", "sidecar")
MAX_BODY = 8_000_000  # every id of a very large collection
PAGE = Path(__file__).resolve().parent / "assets" / "timeline_review.html"


class ReviewError(ValueError):
    """A request the reviewer can correct; the message is shown to them."""


class StaleError(ReviewError):
    """The page shows an older state than the one the request would change."""


def _folded(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


@dataclass(frozen=True)
class Step:
    """What one change replaced, so that it can be undone."""

    what: str
    decisions: Mapping[str, Decision]
    lives: dict[str, Life] | None = None  # None if they didn't change


class Review:
    """Review state. Evidence is fixed for the session; decisions save at once."""

    def __init__(
        self,
        db: sqlite3.Connection,
        directory: Path,
        root: Path,
        tag_people: bool = False,
    ) -> None:
        self.db = db
        self.tag_people = tag_people
        self.directory = directory
        self.lock = threading.Lock()
        self.decisions = load_decisions(db)
        self.history: list[Step] = []
        self.revision = 0  # goes up with every change, so stale pages are noticed
        self.today = today = date.today()
        judged = [(photo, assess(photo, today)) for photo in load_photos(db)]
        self.photos = {photo.id: photo for photo, _ in judged}
        self.evidence = {photo.id: result for photo, result in judged}
        self.stamps = dict(db.execute("SELECT path, stamp FROM file"))
        shown = {
            photo.id: [
                path.relative_to(root) if path.is_relative_to(root) else path
                for path in photo.paths
            ]
            for photo in self.photos.values()
        }
        self.names = {key: paths[0].as_posix() for key, paths in shown.items()}
        # Of every exact copy. The top folder has no name.
        self.folders = {
            key: ["/".join(path.parent.parts) for path in paths]
            for key, paths in shown.items()
        }
        self.named = name_dates(self.photos, self.evidence, root, today)
        self.batches = load_batches(db)
        self.batch_of = {
            photo_id: str(number)
            for number, batch in enumerate(self.batches)
            for photo_id in batch.pages
        }
        self.matches = load_matches(db)
        self.feature_ids, self.features = load_features(db)
        self.comparable = set(self.feature_ids)
        self.lives = load_lives(db)
        self.places = {key: location(photo) for key, photo in self.photos.items()}
        self.faces = load_faces(db)
        self.face_counts = Counter(photo_id for photo_id, _ in self.faces.owners)
        self._reassess()

    def _reassess(self) -> None:
        """Add suggestions that follow from the decisions made so far."""
        self.assessments = dict(self.evidence)
        clock = clock_corrections(self.photos, self.decisions, self.today)
        # Approved in bulk, and wrong if that clock was: to be looked at after all.
        self.doubted = {key for key in clock if self._has_date(key)}
        # Until then they keep their date, but it is no proof for other photos.
        decisions = dict(self.decisions)
        for key in self.doubted:
            decisions[key] = replace(decisions[key], basis="clock")

        def add(guesses: Mapping[str, Assessment]) -> None:
            for key, guess in guesses.items():
                self.assessments[key] = with_guess(self.assessments[key], guess)

        # In this order: a name says least, a confirmed event most.
        add(self.named)
        add(batch_dates(self.batches, self.assessments, decisions))
        add(self._by_age())
        add(face_suggestions(self.assessments, decisions, self.faces, self.today))
        add(scene_dates(self.assessments, decisions, self.matches, self.names))
        add(clock)
        add(event_dates(self.assessments, decisions))
        self._add_limits()
        self.helped = count_helped(self.assessments, decisions, self.matches)
        self.proposed = propose(self.faces, self.decisions)
        self._count_tags()

    def _count_tags(self) -> None:
        events: dict[str, Counter[str]] = defaultdict(Counter)
        self.tags: set[str] = set()
        for key in self._decided_here():
            decision = self.decisions[key]
            if decision.tag:
                self.tags.add(decision.tag)
                if decision.event:
                    events[decision.event][decision.tag] += 1
        self.event_tags = {
            event: min(tags, key=lambda tag: (-tags[tag], tag))
            for event, tags in events.items()
        }
        people = (life.name for life in self.lives.values() if life.kind == "person")
        self.hidden = None if self.tag_people else set().union(*map(words, people))

    def _tag_offer(self, photo_id: str) -> TagOffer | None:
        decision = self.decisions.get(photo_id, Decision())
        if decision.tag:
            return None
        return suggest_tag(
            self._lives_of(photo_id),
            self.event_tags.get(decision.event or ""),
            self.folders[photo_id],
            self.today,
            self.hidden,
        )

    def _tagged(self, photo_id: str, wanted: str) -> bool:
        if self.decisions.get(photo_id, Decision()).tag:
            return False
        return wanted == "no" or self._tag_offer(photo_id) is not None

    def _by_age(self) -> dict[str, Assessment]:
        person = next((x for x in self.lives.values() if x.followed), None)
        if not person or not find_birth(person):
            return {}
        chosen = {
            key: decision.person
            for key, decision in self.decisions.items()
            if decision.person not in (None, ABSENT) and not decision.decided
        }
        ages = read_ages(self.db, chosen)
        return age_dates(person, ages, self.assessments, self.decisions, self.today)

    def _lives_of(self, photo_id: str) -> list[Life]:
        decision = self.decisions.get(photo_id, Decision())
        shown = decision.person not in (None, ABSENT)
        return [
            life
            for life in self.lives.values()
            if life.id in decision.life or (life.followed and shown)
        ]

    def _add_limits(self) -> None:
        """Rule out what the life events of each photo exclude."""
        self.limits: dict[str, Limit] = {}
        # Life events of the photos in an event, or cut from the same scan.
        self.nearby: dict[str, set[str]] = defaultdict(set)
        for key, decision in self.decisions.items():
            if key not in self.photos:
                continue
            for group in self._groups_of(key):
                self.nearby[group].update(decision.life)
            limit = find_limit(self._lives_of(key), self.today)
            if not limit:
                continue
            self.limits[key] = limit
            known = self.assessments[key]
            if not decision.decided:
                self.assessments[key] = narrow(known, limit)
            elif decision.date and limit.span:
                span = parse_date(decision.date)
                if span and not span.overlaps(limit.span):
                    reason = f"The date you chose is outside {limit.names}"
                    self.assessments[key] = replace(
                        known, reasons=[reason, *known.reasons]
                    )

    def _groups_of(self, photo_id: str) -> list[str]:
        event = self.decisions.get(photo_id, Decision()).event
        scan = self.photos[photo_id].scan
        return [f"event {event}"] * bool(event) + [f"scan {scan}"] * bool(scan)

    def _offers(self, photo_id: str) -> list[dict[str, str]]:
        """Life events the photo may belong to, the best reason first."""
        decision = self.decisions.get(photo_id, Decision())
        result = self.assessments[photo_id]
        day = decision.date or (result.suggested if result.trusted else None)
        own, place = parse_date(day or ""), self.places[photo_id]
        around = {key for g in self._groups_of(photo_id) for key in self.nearby[g]}
        found: list[tuple[int, str, Life]] = []
        for life in self.lives.values():
            if life.kind != "event" or life.id in decision.life:
                continue
            span = life.span(self.today)
            if life.id in around:
                found.append((0, "Same event or scan as a photo added to it", life))
            elif place and life.point and is_near(place, life.point):
                found.append((1, "Taken close to it", life))
            elif life.point and own and span and own.common(span) == own:
                found.append((2, "Its date fits", life))
        found.sort(key=lambda item: (item[0], item[2].name))
        return [
            {"id": life.id, "name": life.name, "why": why}
            for _, why, life in found[:OFFERS]
        ]

    def _state(self, photo_id: str) -> str:
        decision = self.decisions.get(photo_id, Decision())
        if decision.status == "deferred":
            return "deferred"
        if photo_id in self.doubted:
            return "open"
        return "done" if decision.status or decision.after else "open"

    def _has_date(self, photo_id: str) -> bool:
        return self.decisions.get(photo_id, Decision()).decided

    def large(self, photo_id: str) -> bytes:
        """The picture, unless another file took its place since the scan."""
        for path in self.photos[photo_id].paths:
            if is_unchanged(path, self.stamps[str(path)]):
                return render_thumbnail(path, LARGE_SIZE)
        raise FileNotFoundError(photo_id)

    def similar(self, photo_id: str) -> list[str]:
        """The photo, its event, its scene, then others that look like it."""
        event = self.decisions.get(photo_id, Decision()).event
        members = [
            key
            for key, decision in self.decisions.items()
            if event and decision.event == event
        ]
        scene = self.matches.get(photo_id, {})
        found = [photo_id, *members]
        found += sorted(scene, key=lambda key: -scene[key].points)
        if photo_id in self.feature_ids:
            likeness = self.features @ self.features[self.feature_ids.index(photo_id)]
            order = likeness.argsort()[::-1][:SIMILAR]
            found += [self.feature_ids[index] for index in order]
        return [key for key in dict.fromkeys(found) if key in self.photos]

    def matching(self, query: Mapping[str, str]) -> list[str]:
        if query.get("like") in self.photos:
            return self.similar(query["like"])
        group, state = query.get("group", ""), query.get("state", "open")
        camera, text = query.get("camera", ""), _folded(query.get("q", ""))
        scan, person = query.get("scan", ""), query.get("person", "")
        life, event = query.get("life", ""), query.get("event", "")
        folder, batch = query.get("folder", ""), query.get("batch", "")
        tag, tagged = query.get("tag", ""), query.get("tagged", "")
        found = [
            photo_id
            for photo_id, photo in self.photos.items()
            if (not group or self.assessments[photo_id].group == group)
            and (state == "all" or self._state(photo_id) == state)
            and (not camera or photo.camera == camera)
            and (not scan or str(photo.scan) == scan)
            and (not event or self._event(photo_id) == event)
            and (not folder or folder in self.folders[photo_id])
            and (not batch or self.batch_of.get(photo_id) == batch)
            and (not text or text in _folded(self.names[photo_id]))
            and (not person or self._person(photo_id) == person)
            and (not life or any(x.id == life for x in self._lives_of(photo_id)))
            and (not tag or self.decisions.get(photo_id, Decision()).tag == tag)
            and (not tagged or self._tagged(photo_id, tagged))
        ]
        if person == "maybe":
            return sorted(found, key=lambda key: (-self.proposed[key][0], key))
        found.sort(key=self._order)
        if query.get("sort") != "date":
            found.sort(key=lambda key: -self.helped.get(key, 0))
        return found

    def _event(self, photo_id: str) -> str | None:
        return self.decisions.get(photo_id, Decision()).event

    def _person(self, photo_id: str) -> str:
        if photo_id in self.proposed:
            return "maybe"
        number = self.decisions.get(photo_id, Decision()).person
        return "" if number is None else "no" if number == ABSENT else "yes"

    def _order(self, photo_id: str) -> tuple[str, str, str]:
        """By decided or suggested date, then keeping each scan's crops together."""
        decision = self.decisions.get(photo_id, Decision())
        suggested = self.assessments[photo_id].suggested
        shown = decision.date if decision.decided else suggested
        scan = self.photos[photo_id].scan
        return shown or "", str(scan or ""), self.names[photo_id]

    def _describe(self, photo_id: str) -> dict:
        photo, result = self.photos[photo_id], self.assessments[photo_id]
        decision = self.decisions.get(photo_id, Decision())
        offer = self._tag_offer(photo_id)
        return {
            "id": photo_id,
            "name": self.names[photo_id],
            "folder": self.folders[photo_id][0],
            "copies": len(photo.paths),
            "camera": photo.camera,
            "scan": str(photo.scan) if photo.scan else None,
            "suggested": result.suggested,
            "reasons": result.reasons,
            "options": ([] if result.options == [result.suggested] else result.options),
            "stamp": photo.stamp,
            "status": decision.status,
            "doubted": photo_id in self.doubted,
            "date": decision.date,
            "after": self.names.get(decision.after or "", decision.after),
            "event": decision.event,
            "batch": self.batch_of.get(photo_id),
            "life": [life.name for life in self._lives_of(photo_id)],
            "offers": self._offers(photo_id),
            "tag": decision.tag,
            "tagOffer": asdict(offer) if offer else None,
            "helps": self.helped.get(photo_id, 0),
            "faces": self.face_counts[photo_id],
            "person": decision.person,
            "proposed": self.proposed.get(photo_id, (0, None))[1],
            "scene": len(self.matches.get(photo_id, {})),
            "comparable": photo_id in self.comparable,
            "thumb": thumbnail_path(self.directory, photo_id).exists(),
            "evidence": [
                f"{e.source} {e.tag}: {e.raw}"
                for e in photo.evidence
                if e.kind != "filesystem"
            ]
            + [f"maybe cut from {path}" for path in photo.maybe_scans],
        }

    def listing(self, query: Mapping[str, str]) -> dict:
        with self.lock:
            found = self.matching(query)
            pages = max(1, -(-len(found) // PAGE_SIZE))
            raw = query.get("page", "1")
            number = min(max(int(raw) if raw.isdecimal() else 1, 1), pages)
            start = (number - 1) * PAGE_SIZE
            state = query.get("state", "open")
            totals = Counter(
                self.assessments[p].group
                for p in self.photos
                if state in ("all", self._state(p))
            )
            return {
                "revision": self.revision,
                "total": len(found),
                "dated": sum(self._has_date(p) for p in found),
                "page": number,
                "pages": pages,
                "groups": [
                    {"key": key, "title": title, "count": totals[key]}
                    for key, title in GROUPS.items()
                ],
                "cameras": sorted({p.camera for p in self.photos.values() if p.camera}),
                "decided": sum(self._state(p) == "done" for p in self.photos),
                "all": len(self.photos),
                "faces": len(self.faces.owners),
                "canUndo": bool(self.history),
                "lives": self._list_lives(),
                "tags": sorted(self.tags, key=_folded),
                "photos": [self._describe(p) for p in found[start : start + PAGE_SIZE]],
            }

    def _list_lives(self) -> list[dict]:
        counts = Counter(
            life.id for key in self._decided_here() for life in self._lives_of(key)
        )
        return [
            {
                "id": life.id,
                "name": life.name,
                "kind": life.kind,
                "dates": life.dates or "",
                "where": "{}, {}".format(*life.point) if life.point else "",
                "followed": life.followed,
                "photos": counts[life.id],
            }
            for life in sorted(self.lives.values(), key=lambda x: _folded(x.name))
        ]

    def change_life(self, request: dict) -> dict:
        """Add, correct or remove a life event."""
        with self.lock:
            self._check_revision(request)
            key = request.get("id") or secrets.token_hex(8)
            if request.get("id") and key not in self.lives:
                raise ReviewError("That life event is gone.")
            lives = dict(self.lives)
            before = lives.pop(key, None)
            if request.get("remove") is True and before:
                used = sum(key in self.decisions[p].life for p in self._decided_here())
                if used:
                    raise ReviewError(f"Take its {used} photo(s) out of it first.")
                what = f"removing {before.name}"
            else:
                try:
                    life = make_life(request, key, self.today)
                except ValueError as error:
                    raise ReviewError(str(error)) from error
                if any(
                    _folded(other.name) == _folded(life.name) and other.id != key
                    for other in self.lives.values()
                ):
                    raise ReviewError("There is one with that name already.")
                if life.followed:
                    lives = {k: replace(x, followed=False) for k, x in lives.items()}
                lives[key] = life
                what = (
                    f"the change to {before.name}" if before else f"adding {life.name}"
                )
            self._check_followed(lives)
            step = Step(what, {}, self.lives)
            save_lives(self.db, lives)
            self.history.append(step)
            self.lives = lives
            self._changed()
            return {"changed": 1, "id": key}

    def _decided_here(self) -> set[str]:
        return self.decisions.keys() & self.photos.keys()

    def _check_followed(self, lives: Mapping[str, Life]) -> None:
        """Confirmed faces are of one person; don't hand them to someone else."""
        followed = next((x for x in self.lives.values() if x.followed), None)
        if not followed or (followed.id in lives and lives[followed.id].followed):
            return
        marked = [p for p in self._decided_here() if self._person(p) in ("yes", "no")]
        if marked:
            raise ReviewError(
                f"{len(marked)} photo(s) are marked as showing {followed.name} or not. "
                'Set Person to "Confirmed", then "Not them", and press "Forget face".'
            )

    def decide(self, request: dict) -> dict:
        with self.lock:
            self._check_revision(request)
            if "filter" in request:
                excepted = set(request.get("except", []))
                ids = [
                    key
                    for key in self.matching(request["filter"])
                    if key not in excepted
                ]
            else:
                ids = list(dict.fromkeys(request.get("ids", [])))
            if not ids or any(photo_id not in self.photos for photo_id in ids):
                raise ReviewError("Select at least one photo.")

            changes = self._changes(request, ids)
            changes = {
                key: value
                for key, value in changes.items()
                if value != self.decisions.get(key, Decision())
            }
            if changes:
                self._apply(changes)
            return {"changed": len(changes), "skipped": len(ids) - len(changes)}

    def _check_revision(self, request: dict) -> None:
        # A filter names photos the page may not show, so there it's required.
        assumed = None if "filter" in request else self.revision
        if request.get("revision", assumed) != self.revision:
            raise StaleError("The list had changed, so nothing was saved. Try again.")

    def _basis(self, photo_id: str, text: str) -> str | None:
        """The guess a date on offer comes from; None if the photo itself says it."""
        shown, own = self.assessments[photo_id], self.evidence[photo_id]
        limit = self.limits.get(photo_id)
        inside = limit.span if limit else None
        # What the photo and the reviewer say without any help from other photos.
        alone = narrow(own, limit) if limit and inside else own
        if text == alone.suggested or (inside and text == format_range(inside)):
            return None
        own_days = [day for day in (own.suggested, *own.options) if day]
        if inside:
            own_days += clip(own_days, inside)
        if text in own_days:
            if own.group == "name":
                return "name"
            # Choosing between readings is the person's call, unless a guess did.
            if text != shown.suggested:
                return None
        return shown.group if shown.group in GUESSES else "event"

    def _accept(
        self, current: Mapping[str, Decision], shown: Mapping[str, str] | None
    ) -> dict[str, Decision]:
        """
        Approve suggestions, without replacing a decision someone looked at.

        With a filter (``shown``) most photos weren't on screen, so anything that
        needs a look is left out.
        """
        if shown is None and len(current) > PAGE_SIZE:
            raise ReviewError("Approve one page at a time.")
        changes = {}
        for key, old in current.items():
            result = self.assessments[key]
            span = parse_date(result.suggested or "")
            seen = shown is None  # the only way to replace a doubted date
            if not span or (old.decided and not (seen and key in self.doubted)):
                continue
            if shown is not None and (
                result.group not in BULK_GROUPS
                or old.after
                or (
                    old.status == "deferred"
                    # "Similar to" shows photos of every state.
                    and (shown.get("like") or shown.get("state") != "deferred")
                )
            ):
                continue
            if is_plausible(span, self.today):
                text = format_range(span)
                changes[key] = replace(
                    old,
                    status="dated",
                    date=text,
                    basis=self._basis(key, text),
                    bulk=not seen,
                )
        if not changes:
            raise ReviewError(
                "None of these can be approved together. Go through them page by page."
                if shown is not None
                else "These are already decided, or have no usable suggestion."
            )
        return changes

    def _accept_tags(
        self, current: Mapping[str, Decision], unseen: bool
    ) -> dict[str, Decision]:
        """Approve suggested tags; those from folders only if they were on screen."""
        if not unseen and len(current) > PAGE_SIZE:
            raise ReviewError("Approve one page at a time.")
        changes = {
            key: replace(old, tag=offer.tag)
            for key, old in current.items()
            if (offer := self._tag_offer(key)) and (offer.sure or not unseen)
        }
        if not changes:
            raise ReviewError(
                "None of these can be approved together. Tags from folder names are "
                "approved page by page."
                if unseen
                else "These already have a tag, or have none suggested."
            )
        return changes

    def _changes(self, request: dict, ids: list[str]) -> dict[str, Decision]:
        action = request.get("action")
        current = {key: self.decisions.get(key, Decision()) for key in ids}
        if action == "date":
            span = parse_date(str(request.get("date", "")))
            if not span:
                raise ReviewError("Use a date like 1994, 1994-08-28 or 1993/1996.")
            if not is_plausible(span, self.today):
                raise ReviewError(f"No photo can be from {request['date']}.")
            text = format_range(span)
            offered = request.get("offered") is True
            return {
                key: replace(
                    old,
                    status="dated",
                    date=text,
                    basis=self._basis(key, text) if offered else None,
                    bulk=False,
                )
                for key, old in current.items()
            }
        if action == "accept":
            return self._accept(current, request.get("filter"))
        if action in ("unknown", "deferred"):
            return {
                key: replace(old, status=action, date=None, basis=None, bulk=False)
                for key, old in current.items()
            }
        if action == "event":
            if len(ids) < 2:
                raise ReviewError("Select at least two photos of the event.")
            # Joining photos that already have an event extends it.
            known = {old.event for old in current.values() if old.event}
            if len(known) > 1:
                raise ReviewError("These belong to different events. Split one first.")
            event = known.pop() if known else secrets.token_hex(8)
            return {key: replace(old, event=event) for key, old in current.items()}
        if action == "split":
            return {key: replace(old, event=None) for key, old in current.items()}
        if action == "person":
            if len(ids) > PAGE_SIZE:
                raise ReviewError("Confirm faces one page at a time.")
            number = request.get("face")
            changes = {}
            for key, old in current.items():
                face = self.proposed[key][1] if key in self.proposed else None
                face = number if number is not None else face
                if type(face) is int and 0 <= face < self.face_counts[key]:
                    changes[key] = replace(old, person=face)
            if not changes:
                raise ReviewError("No face is proposed here. Open a photo to pick one.")
            return changes
        if action == "absent":
            return {key: replace(old, person=ABSENT) for key, old in current.items()}
        if action == "forget":
            return {key: replace(old, person=None) for key, old in current.items()}
        if action in ("attach", "detach"):
            life = request.get("life")
            if life not in self.lives:
                raise ReviewError("Pick a life event first.")
            if action == "attach":
                return {
                    key: replace(old, life=tuple(dict.fromkeys((*old.life, life))))
                    for key, old in current.items()
                }
            return {
                key: replace(old, life=tuple(x for x in old.life if x != life))
                for key, old in current.items()
            }
        if action == "tag":
            tag = clean_tag(str(request.get("tag", "")))
            if not tag:
                raise ReviewError("Type a tag, such as House in Laval.")
            return {key: replace(old, tag=tag) for key, old in current.items()}
        if action == "accepttag":
            return self._accept_tags(current, "filter" in request)
        if action == "untag":
            return {key: replace(old, tag=None) for key, old in current.items()}
        if action == "clear":
            return dict.fromkeys(ids, Decision())
        if action == "place":
            anchor = request.get("after")
            if anchor not in self.photos or anchor in ids:
                raise ReviewError("Pick a photo outside the selection.")
            changes = {key: replace(old, after=anchor) for key, old in current.items()}
            merged = {**self.decisions, **changes}
            if find_cycle({key: value.after for key, value in merged.items()}):
                raise ReviewError("That photo is itself placed after one of these.")
            return changes
        raise ReviewError("Unknown action.")

    def _apply(self, changes: Mapping[str, Decision]) -> None:
        previous = {key: self.decisions.get(key, Decision()) for key in changes}
        save_decisions(self.db, changes)
        # Right after saving: whatever fails next, this can still be undone.
        self.history.append(Step(f"the last change ({len(changes)} photos)", previous))
        self.decisions.update(changes)
        self._changed()

    def _changed(self) -> None:
        self.revision += 1
        self._reassess()

    def undo(self, request: dict) -> dict:
        with self.lock:
            self._check_revision(request)
            if not self.history:
                raise ReviewError("Nothing to undo.")
            step = self.history[-1]
            if step.lives is not None:
                save_lives(self.db, step.lives)
                self.lives = step.lives
            save_decisions(self.db, step.decisions)
            self.history.pop()
            self.decisions.update(step.decisions)
            self._changed()
            return {"changed": len(step.decisions), "what": step.what}


def make_server(review: Review, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    """Return a loopback-only server and its URL, which holds a secret."""
    token = secrets.token_urlsafe(24)
    template = PAGE.read_text(encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass  # requests carry the secret and photo names

        def reply(
            self, body: bytes, kind: str, status: int = 200, policy: str = ""
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                f"default-src 'none'; frame-ancestors 'none'; {policy}",
            )
            self.end_headers()
            self.wfile.write(body)

        def json(self, value: object, status: int = 200) -> None:
            self.reply(json.dumps(value).encode(), "application/json", status)

        def route(self) -> str | None:
            """Path below the secret, or None when the request isn't ours."""
            # A foreign Host means another site's name was pointed at us.
            if self.headers.get("Host") not in (
                f"127.0.0.1:{bound_port}",
                f"localhost:{bound_port}",
            ):
                return None
            match = re.match(r"/([^/]+)/(.*)$", urlsplit(self.path).path)
            if not match or not secrets.compare_digest(
                match[1].encode(), token.encode()
            ):
                return None
            return unquote(match[2])

        def do_GET(self) -> None:
            route = self.route()
            if route == "":
                nonce = secrets.token_urlsafe(16)
                policy = (
                    f"img-src 'self' data:; connect-src 'self'; "
                    f"style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'"
                )
                html = template.replace("__NONCE__", nonce)
                self.reply(html.encode(), "text/html; charset=utf-8", 200, policy)
            elif route == "api/photos":
                query = dict(parse_qsl(urlsplit(self.path).query))
                self.json(review.listing(query))
            elif route and route.startswith(("thumb/", "image/", "stamp/", "face/")):
                kind, _, photo_id = route.partition("/")
                self.send_picture(kind, photo_id)
            else:
                self.json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def send_picture(self, kind: str, photo_id: str) -> None:
            try:
                if kind == "face":
                    photo_id, _, number = photo_id.rpartition("/")
                if photo_id not in review.photos:
                    raise FileNotFoundError(photo_id)
                if kind == "thumb":
                    data = thumbnail_path(review.directory, photo_id).read_bytes()
                elif kind == "face":
                    with review.lock:
                        picture = face_picture(review.db, photo_id, int(number))
                    if picture is None:
                        raise FileNotFoundError(photo_id)
                    data = picture
                elif kind == "stamp":
                    data = stamp_path(review.directory, photo_id).read_bytes()
                else:
                    data = review.large(photo_id)
            except Exception:  # missing or undecodable: the page shows a note
                self.json({"error": "No preview"}, HTTPStatus.NOT_FOUND)
                return
            self.reply(data, "image/jpeg")

        def do_POST(self) -> None:
            route = self.route()
            size = self.headers.get("Content-Length", "")
            actions = {
                "api/decide": review.decide,
                "api/undo": review.undo,
                "api/life": review.change_life,
            }
            if route not in actions:
                self.json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return
            if (
                self.headers.get("Content-Type") != "application/json"
                or not size.isdecimal()
                or int(size) > MAX_BODY
            ):
                self.json({"error": "Bad request"}, HTTPStatus.BAD_REQUEST)
                return
            try:
                request = json.loads(self.rfile.read(int(size)))
                self.json(actions[route](request))
            except StaleError as error:
                self.json({"error": str(error), "stale": True}, HTTPStatus.CONFLICT)
            except ReviewError as error:
                self.json({"error": str(error)}, HTTPStatus.CONFLICT)
            except (ValueError, TypeError, AttributeError, RecursionError):
                self.json({"error": "Bad request"}, HTTPStatus.BAD_REQUEST)
            except sqlite3.Error as error:
                logging.error("Could not save: %s", error)
                self.json(
                    {"error": f"Could not save: {error}"},
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                )

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    bound_port = server.server_port
    return server, f"http://127.0.0.1:{bound_port}/{token}/"
