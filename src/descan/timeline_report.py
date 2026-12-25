"""``descan timeline report``: static contact sheets of the date evidence."""

from __future__ import annotations

import os
import sqlite3
from datetime import date
from html import escape
from itertools import groupby
from pathlib import Path

from descan.timeline_evidence import (
    GROUPS,
    Assessment,
    Photo,
    assess,
    load_photos,
    with_guess,
)
from descan.timeline_index import stamp_path, thumbnail_path
from descan.timeline_names import name_dates

PAGE_SIZE = 120

STYLE = """
:root { color-scheme: light dark; --line: light-dark(#d9d9d4, #3a3a38);
  --muted: light-dark(#5f5f5a, #a3a39d); --warn: light-dark(#8a4b00, #f0b060);
  --card: light-dark(#fff, #232322); }
* { box-sizing: border-box; }
body { margin: 0 auto; max-width: 1500px; padding: 20px;
  font: 15px/1.45 system-ui, sans-serif;
  background: light-dark(#f6f6f3, #191918); color: light-dark(#1d1d1b, #ecece8); }
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 28px 0 10px; }
a { color: light-dark(#1f5fa8, #8dbdf5); }
nav { display: flex; flex-wrap: wrap; gap: 6px 16px; margin: 12px 0 20px; }
nav [aria-current] { font-weight: 650; }
.muted { color: var(--muted); }
.grid { display: grid; gap: 14px;
  grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 6px;
  padding: 10px; min-width: 0; overflow-wrap: anywhere; font-size: 13px; }
.card img, .noimage { width: 100%; height: 170px; object-fit: contain;
  display: grid; place-items: center; }
.card img.stamp { height: 44px; }
.card strong { display: block; font-size: 15px; margin-top: 6px; }
.reason { color: var(--warn); margin: 4px 0; }
details { margin-top: 4px; }
details div { font: 11px/1.5 ui-monospace, monospace; }
"""


def page(title: str, body: str) -> str:
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(title)}</title><style>{STYLE}</style></head>"
        f"<body>{body}</body></html>\n"
    )


def card(photo: Photo, assessment: Assessment, directory: Path, output: Path) -> str:
    path = photo.paths[0]
    thumbnail = thumbnail_path(directory, photo.id)
    if thumbnail.exists():
        source = escape(Path(os.path.relpath(thumbnail, output)).as_posix())
        image = f'<img loading="lazy" src="{source}" alt="{escape(path.name)}">'
    else:
        image = '<div class="noimage muted">No preview</div>'
    if photo.stamp:
        crop = Path(os.path.relpath(stamp_path(directory, photo.id), output)).as_posix()
        image += f'<img class="stamp" src="{escape(crop)}" alt="Printed date">'
    parts = [
        f'<article class="card"><a href="{escape(path.as_uri())}">{image}</a>',
        f"<strong>{assessment.suggested or 'No date'}</strong>",
        f"<div>{escape(path.name)}</div>",
    ]
    if any(option != assessment.suggested for option in assessment.options):
        parts.append(f"<div>Could be {' or '.join(assessment.options)}</div>")
    if len(photo.paths) > 1:
        parts.append(f'<div class="muted">{len(photo.paths)} exact copies</div>')
    if photo.camera:
        parts.append(f'<div class="muted">{escape(photo.camera)}</div>')
    if photo.scan:
        parts.append(f'<div class="muted">From {escape(photo.scan.name)}</div>')
    if photo.maybe_scans:
        names = ", ".join(path.name for path in photo.maybe_scans)
        parts.append(f'<div class="muted">Maybe from {escape(names)}</div>')
    parts += [
        f'<div class="reason">{escape(text)}</div>' for text in assessment.reasons
    ]
    evidence = [e for e in photo.evidence if e.kind != "filesystem"]
    if evidence:
        rows = "".join(
            f"<div>{escape(f'{e.source} {e.tag}: {e.raw}')}</div>" for e in evidence
        )
        parts.append(f"<details><summary>Evidence</summary>{rows}</details>")
    return "".join(parts) + "</article>"


def navigation(counts: dict[str, int], current: str) -> str:
    links = [("index", "Summary", "")] + [
        (group, title, f" ({counts[group]})") for group, title in GROUPS.items()
    ]
    items = []
    for key, title, count in links:
        target = "index.html" if key == "index" else f"{key}-1.html"
        mark = ' aria-current="page"' if key == current else ""
        items.append(f'<a href="{target}"{mark}>{title}{count}</a>')
    return f"<nav>{''.join(items)}</nav>"


def write_report(
    db: sqlite3.Connection, directory: Path, root: Path, today: date
) -> Path:
    """Write the report into the index directory and return its first page."""
    output = directory / "report"
    output.mkdir(exist_ok=True)
    for stale in output.glob("*.html"):
        stale.unlink()

    photos = {photo.id: photo for photo in load_photos(db)}
    found = {key: assess(photo, today) for key, photo in photos.items()}
    for key, hint in name_dates(photos, found, root, today).items():
        found[key] = with_guess(found[key], hint)
    judged = [(photo, found[key]) for key, photo in photos.items()]
    grouped = {
        group: sorted(
            (item for item in judged if item[1].group == group),
            key=lambda item: (item[1].suggested or "", str(item[0].paths[0])),
        )
        for group in GROUPS
    }
    counts = {group: len(items) for group, items in grouped.items()}

    for group, items in grouped.items():
        pages = max(1, -(-len(items) // PAGE_SIZE))
        for number in range(1, pages + 1):
            shown = items[(number - 1) * PAGE_SIZE : number * PAGE_SIZE]
            body = [f"<h1>{GROUPS[group]}</h1>", navigation(counts, group)]
            for year, members in groupby(
                shown, key=lambda item: (item[1].suggested or "")[:4]
            ):
                cards = "".join(card(p, a, directory, output) for p, a in members)
                heading = f"<h2>{year}</h2>" if year else ""
                body.append(f'{heading}<div class="grid">{cards}</div>')
            if not shown:
                body.append('<p class="muted">Nothing here.</p>')
            if pages > 1:
                links = "".join(
                    f'<a href="{group}-{n}.html"'
                    f"{' aria-current="page"' if n == number else ''}>{n}</a>"
                    for n in range(1, pages + 1)
                )
                body.append(f'<nav aria-label="Pages">{links}</nav>')
            html = page(f"{GROUPS[group]} {number}", "".join(body))
            (output / f"{group}-{number}.html").write_text(html, encoding="utf-8")

    explain = {
        "camera": "Consistent dates, with camera settings to back them up.",
        "sidecar": "The image has no date; probably typed in by hand.",
        "stamp": "Read from the print by OCR; compare with the picture of it.",
        "event": "Appear in review, once a matching photo is dated.",
        "batch": "Appear in review, between prints of the same size you dated.",
        "life": "Appear in review, once photos are added to a life event.",
        "face": "Appear in review, once photos of one person are dated.",
        "clock": "Appear in review, once a few of a camera's photos are dated.",
        "check": "Conflicts, scanner dates and other doubtful values.",
        "name": "Only a name suggests when: often right, sometimes not.",
        "undated": "No usable date in the image, sidecar or any name.",
    }
    rows = "".join(
        f'<p><a href="{g}-1.html">{GROUPS[g]}</a>: <b>{counts[g]}</b><br>'
        f'<span class="muted">{explain[g]}</span></p>'
        for g in GROUPS
    )
    first = output / "index.html"
    first.write_text(
        page(
            "Photo timeline",
            f"<h1>Photo timeline</h1>{navigation(counts, 'index')}"
            f"<p>{len(judged)} distinct photos.</p>{rows}",
        ),
        encoding="utf-8",
    )
    return first
