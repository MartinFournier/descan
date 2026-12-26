"""
Read the date a camera or lab printed on a photo.

Text is found and read by two PP-OCR networks run through OpenCV, then kept only
if the whole line parses as a date. Ambiguous stamps (``03/04/94``) give every
reading; choosing between them is left to a person.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, replace
from datetime import date
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from descan.dates import parse_date
from descan.models import TEXT_DETECTOR, TEXT_READER, model_path, network
from descan.orient import rotate_right_angle

# TEXT_READER class -> ASCII character
CHARSET = Path(__file__).resolve().parent / "assets" / "ppocr_ascii.json"

DETECT_SIZE = 1280
READ_SIZE = 2600  # larger images are reduced to this before reading lines
LINE_HEIGHT = 48
MIN_TEXT = 0.3  # detector probability
MIN_SCORE = 0.6  # mean character probability
EDGE = 0.3  # stamps sit within this fraction of the photo's edge
CENTURY_PIVOT = 40  # '40-'99 are 19xx, '00-'39 are 20xx
FIRST_DATE_BACK = 1975  # cameras printed no numeric dates before
RIVAL = 0.5  # readings with this share of the best one's support are offered too

MONTHS = [
    "JANUARY",
    "FEBRUARY",
    "MARCH",
    "APRIL",
    "MAY",
    "JUNE",
    "JULY",
    "AUGUST",
    "SEPTEMBER",
    "OCTOBER",
    "NOVEMBER",
    "DECEMBER",
]
MONTH_NAME = re.compile("|".join(f"{m}|{m[:3]}(?![A-Z])" for m in MONTHS))


@dataclass(frozen=True)
class Stamp:
    text: str
    score: float
    dates: tuple[str, ...]  # every plausible reading, as in descan.dates
    box: tuple[int, int, int, int]  # x, y, width, height in the given image
    turns: int  # clockwise quarter turns that make the text upright


def _digits(token: str) -> str:
    """Undo common misreadings, where only a number makes sense."""
    return token.translate(str.maketrans("OQDILSBZ", "00011582"))


def _year(token: str) -> int | None:
    if len(token) == 4:
        return int(token) if 1900 <= int(token) <= 2099 else None
    if len(token) == 2:
        return int(token) + (1900 if int(token) >= CENTURY_PIVOT else 2000)
    return None


def _without_time(text: str) -> str:
    """The date's own text; a time of day may follow it on the print."""
    line = text.upper().replace("`", "'").replace("’", "'").strip(" .-*'\"")
    return re.sub(
        r"\s*\b[\dOI]{1,2}\s?:\s?[\dO]{2}(\s?:\s?[\dO]{2})?\s*([AP]M)?$", "", line
    )


def _marked_year(text: str) -> str | None:
    marked = re.search(r"'\s*(\d{2})(?!\d)", text.replace("`", "'").replace("’", "'"))
    return marked[1] if marked else None


def _numeric_tokens(line: str) -> list[str]:
    tokens = [_digits(t) for t in re.split(r"[^0-9A-Z]+", line) if t]
    if len(tokens) == 3 and all(re.fullmatch(r"\d{1,2}|\d{4}", t) for t in tokens):
        return tokens
    return []


def year_is_inferred(text: str) -> bool:
    """Whether this uses the review-only unmarked, mixed-padding numeric rule."""
    line = _without_time(text)
    return _marked_year(text) is None and bool(
        _padded_year(line, _numeric_tokens(line))
    )


def parse_stamp(text: str, today: date | None = None) -> list[str]:
    """Every date the whole line could mean, or [] when it isn't a date."""
    latest = today or date.today()
    line = _without_time(text)
    marked_year = _marked_year(text)

    named = MONTH_NAME.search(line)
    if named:
        month = [m[:3] for m in MONTHS].index(named[0][:3]) + 1
        before, after = line[: named.start()], line[named.end() :]
        if re.search(r"[A-Z]", before + after):
            return []
        numbers = re.findall(r"\d+", before), re.findall(r"\d+", after)
        found = _with_month_name(*numbers, month, marked_year)
    else:
        if not (tokens := _numeric_tokens(line)):
            return []
        found = _numeric(tokens, marked_year or _padded_year(line, tokens))

    results = []
    for year, month, day in found:
        if day == 0:
            continue
        text_date = f"{year:04d}-{month:02d}" + (f"-{day:02d}" if day else "-XX")
        span = parse_date(text_date)
        if span and span.earliest <= latest and text_date not in results:
            results.append(text_date)
    return results


def year_is_sure(text: str) -> bool:
    """False for ``DEC 25`` or ``AUG 12``: that could be a day, without a year."""
    line = _without_time(text)
    numbers = re.findall(r"'?\s*\d+", line)
    if not MONTH_NAME.search(line) or len(numbers) != 1:
        return True
    return numbers[0].startswith("'") or int(numbers[0]) > 31


def _with_month_name(
    before: list[str], after: list[str], month: int, marked_year: str | None
) -> list[tuple[int, int, int | None]]:
    numbers = before + after
    if len(numbers) == 1 and (year := _year(numbers[0])):
        return [(year, month, None)]
    if len(numbers) != 2:
        return []
    first, second = numbers
    found: list[tuple[int, int, int | None]] = []
    if marked_year not in (first, second):
        marked_year = None
    # Year last: 28 AUG 94, AUG 28 94. Year first: 94 AUG 28, 1994 AUG 28.
    if marked_year in (None, second) and (year := _year(second)):
        found.append((year, month, int(first)))
    if (
        marked_year in (None, first)
        and (len(before) == 1 or len(first) == 4 or marked_year)
        and (year := _year(first))
    ):
        found.append((year, month, int(second)))
    return found


def _padded_year(line: str, tokens: list[str]) -> str | None:
    """
    The year in ``01 8 3``, whose apostrophe was missed: the 8 isn't padded, so the
    01 isn't a day or month. Not with slashes, where 02/11/2 can be a cut-off date.
    """
    if not tokens:
        return None
    padded = [t for t in tokens if t[0] == "0"]
    if (
        len(padded) == 1
        and len(padded[0]) == 2
        and padded[0] != tokens[1]
        and any(len(t) == 1 for t in tokens)
        and not re.search(r"[^0-9A-Z\s]", line)
    ):
        return padded[0]
    return None


def _numeric(
    tokens: list[str], marked_year: str | None
) -> list[tuple[int, int, int | None]]:
    a, b, c = tokens
    # 02/04/2 is a cut-off 02/04/2006: padded numbers are padded throughout. Not the
    # year of '01 8 3, which always has two digits.
    others = list(tokens)
    if marked_year in others:
        others.remove(marked_year)
    if any(t[0] == "0" for t in others) and any(len(t) == 1 for t in others):
        return []
    long = [len(t) == 4 for t in tokens]
    if sum(long) > 1 or long[1]:
        return []
    year_first = long[0] or (marked_year is not None and a == marked_year)
    year_last = long[2] or (marked_year is not None and c == marked_year)
    if year_first and year_last and not any(long):
        year_first = year_last = False
    found: list[tuple[int, int, int | None]] = []
    if not year_last and (year := _year(a)):
        found.append((year, int(b), int(c)))
    if not year_first and (year := _year(c)):
        found.append((year, int(a), int(b)))  # month first
        found.append((year, int(b), int(a)))  # day first
    return [item for item in found if item[0] >= FIRST_DATE_BACK]


@cache
def _charset() -> tuple[np.ndarray, str]:
    table = json.loads(CHARSET.read_text(encoding="utf-8"))
    return np.array([0, *map(int, table)]), "".join(table.values())


def find_text(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Boxes (x0, y0, x1, y1) around text, including whole lines of words."""
    height, width = image.shape[:2]
    scale = min(1.0, DETECT_SIZE / max(height, width))
    size = [max(32, round(side * scale / 32) * 32) for side in (width, height)]
    work = cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    normal = (work / 255 - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
    net = network(model_path(TEXT_DETECTOR))
    net.setInput(normal.transpose(2, 0, 1)[None].astype(np.float32))
    mask = (net.forward()[0, 0] > MIN_TEXT).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)

    boxes = []
    for x, y, w, h, area in stats[1:]:
        if area < 12 or min(w, h) < 4:
            continue
        grow = 0.8 * w * h / (w + h)  # the network marks a shrunken core
        boxes.append((x - grow, y - grow, x + w + grow, y + h + grow))
    boxes += _joined(boxes, 0) + _joined(boxes, 1)
    x_scale, y_scale = width / size[0], height / size[1]
    return [
        (
            max(0, int(x0 * x_scale)),
            max(0, int(y0 * y_scale)),
            min(width, int(np.ceil(x1 * x_scale))),
            min(height, int(np.ceil(y1 * y_scale))),
        )
        for x0, y0, x1, y1 in boxes
    ]


def _joined(boxes: list[tuple], axis: int) -> list[tuple]:
    """Join words of one line: stamps like ``94  8 28`` have wide gaps."""
    across = 1 - axis
    lines: list[list[tuple]] = []
    for box in sorted(boxes, key=lambda b: b[axis]):
        size = box[across + 2] - box[across]
        for line in lines:
            last = line[-1]
            last_size = last[across + 2] - last[across]
            overlap = min(box[across + 2], last[across + 2]) - max(
                box[across], last[across]
            )
            if (
                box[axis] - last[axis + 2] < 2 * max(size, last_size)
                and overlap > 0.6 * min(size, last_size)
                and max(size, last_size) < 1.8 * min(size, last_size)
            ):
                line.append(box)
                break
        else:
            lines.append([box])
    return [
        (*np.min(line, axis=0)[:2], *np.max(line, axis=0)[2:])
        for line in lines
        if len(line) > 1
    ]


@dataclass(frozen=True)
class Reading:
    text: str
    score: float
    digits: tuple[tuple[str, float], ...] = ()  # digit, centre as share of width


def read_line(line: np.ndarray) -> Reading:
    """Read one upright line of ASCII text."""
    height, width = line.shape[:2]
    target = max(16, round(width * LINE_HEIGHT / height))
    work = cv2.resize(line, (target, LINE_HEIGHT)).astype(np.float32) / 127.5 - 1
    padded = np.zeros((LINE_HEIGHT, max(320, (target + 31) // 32 * 32), 3), np.float32)
    padded[:, :target] = work
    net = network(model_path(TEXT_READER))
    net.setInput(padded.transpose(2, 0, 1)[None])
    classes, characters = _charset()
    chances = net.forward()[0][:, classes]
    best = chances.argmax(axis=1)
    read: list[tuple[str, float, float]] = []  # character, position, confidence
    start = 0
    for end in range(1, len(best) + 1):
        if end == len(best) or best[end] != best[start]:
            if best[start]:
                sure = float(chances[start:end, best[start]].max())
                read.append((characters[best[start] - 1], (start + end - 1) / 2, sure))
            start = end
    if not read:
        return Reading("", 0.0)
    text = "".join(character for character, _, _ in read).strip()
    share = padded.shape[1] / target / len(best)
    return Reading(
        _spaced(read) or text,
        float(np.mean([sure for _, _, sure in read])),
        tuple((c, (at + 0.5) * share) for c, at, _ in read if _digits(c).isdigit()),
    )


def _spaced(read: list[tuple[str, float, float]]) -> str | None:
    """
    Restore lost gaps in digits like ``121792``, from where each digit sits.

    Only when two gaps clearly stand out and leave three numbers of a date.
    """
    shown = [item for item in read if item[0] != " "]
    digits = [(_digits(character), at) for character, at, _ in shown]
    digits = [item for item in digits if item[0].isdigit()]
    others = len(shown) - len(digits)
    tokens = re.findall(r"\d+", "".join(character for character, _, _ in read))
    if not 4 <= len(digits) <= 6 or others > 2 or len(tokens) == 3:
        return None
    gaps = np.diff([at for _, at in digits])
    first, second = sorted(np.argsort(gaps)[-2:])
    inner = np.delete(gaps, [first, second])
    if len(inner) and gaps[[first, second]].min() < 1.12 * inner.max():
        return None
    text = "".join(character for character, _ in digits)
    groups = text[: first + 1], text[first + 1 : second + 1], text[second + 1 :]
    return " ".join(groups) if all(len(group) <= 2 for group in groups) else None


def _with_missed_ones(reading: Reading, orange: np.ndarray) -> str | None:
    """
    Put back a thin 1 the network skipped: ``7 14 89`` tends to read ``7 4 89``.

    Looks for a stroke one digit's width before each single digit.
    """
    tokens = re.findall(r"\d+", _digits(reading.text))
    digits = reading.digits
    if len(tokens) != 3 or sum(map(len, tokens)) != len(digits):
        return None
    if any(len(token) > 2 for token in tokens):
        return None
    at = [position for _, position in digits]
    starts = np.cumsum([0, *map(len, tokens)])[:3]
    pairs = [
        at[i + 1] - at[i] for i, t in zip(starts, tokens, strict=True) if len(t) == 2
    ]
    if not pairs:
        return None
    pitch, width = min(pairs), orange.shape[1]
    columns = orange[..., 0].astype(np.float32).mean(axis=0)

    def stroke(centre: float) -> float:
        cell = columns[
            max(0, round((centre - pitch * 0.45) * width)) : max(
                0, round((centre + pitch * 0.45) * width)
            )
        ]
        return float(np.ptp(cell)) if len(cell) > 2 else 0.0

    typical = float(np.median([stroke(position) for position in at]))
    fixed = [
        "1" + token
        if len(token) == 1 and stroke(at[start] - pitch) > 0.6 * typical
        else token
        for token, start in zip(tokens, starts, strict=True)
    ]
    return " ".join(fixed) if fixed != tokens else None


def _versions(line: np.ndarray) -> list[np.ndarray]:
    """The line as is, without its margins, and with orange lettering isolated."""
    height = line.shape[0]
    tight = line[round(height * 0.17) : max(1, round(height * 0.83))]
    red, blue = tight[..., 2].astype(np.int16), tight[..., 0].astype(np.int16)
    orange = np.clip(red - blue, 0, 255).astype(np.uint8)
    orange = cv2.normalize(orange, np.empty_like(orange), 0, 255, cv2.NORM_MINMAX)
    return [line, tight, cv2.cvtColor(orange, cv2.COLOR_GRAY2BGR)]


def find_stamp(image: np.ndarray) -> Stamp | None:
    """Return the most convincing date stamp in a BGR photo, any way up."""
    scale = min(1.0, READ_SIZE / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
    height, width = image.shape[:2]
    # Readings of the same date support each other, whatever the version.
    support: dict[tuple[str, ...], float] = {}
    found: list[Stamp] = []
    for x0, y0, x1, y1 in find_text(image):
        upright = x1 - x0 >= y1 - y0
        across, extent = ((y0 + y1) / 2, height) if upright else ((x0 + x1) / 2, width)
        if EDGE * extent < across < (1 - EDGE) * extent:
            continue
        low = across > extent / 2  # bottom or right side
        pad = round((y1 - y0 if upright else x1 - x0) * 0.3)  # outer 1s get clipped
        if upright:
            x0, x1 = max(0, x0 - pad), min(width, x1 + pad)
        else:
            y0, y1 = max(0, y0 - pad), min(height, y1 + pad)
        for turns in (0, 2) if upright else (1, 3):
            at_bottom = low == (turns in (0, 1))
            line = rotate_right_angle(image[y0:y1, x0:x1], turns)
            versions = _versions(line)
            for version in versions:
                reading = read_line(version)
                text, score = reading.text, reading.score
                dates = tuple(parse_stamp(text)) if score >= MIN_SCORE else ()
                fixed = _with_missed_ones(reading, versions[-1]) if dates else None
                if fixed:
                    dates = tuple(dict.fromkeys([*parse_stamp(fixed), *dates]))
                # Cameras print along the bottom. Digits alone can also read as
                # another date upside down: 99 8 20 is 02 8 66.
                if not dates or not (
                    at_bottom or re.search(r"[A-Za-z]{3}|\d{4}", text)
                ):
                    continue
                support[dates] = support.get(dates, 0) + score
                x, y, w, h = (round(v / scale) for v in (x0, y0, x1 - x0, y1 - y0))
                found.append(Stamp(text, score, dates, (x, y, w, h), turns))
    if not found:
        return None
    ranked = sorted(support, key=lambda dates: -support[dates])
    best = max(
        (stamp for stamp in found if stamp.dates == ranked[0]),
        key=lambda stamp: stamp.score,
    )
    offered = [
        day
        for dates in ranked
        if support[dates] >= RIVAL * support[ranked[0]]
        for day in dates
    ]
    return replace(best, dates=tuple(dict.fromkeys(offered)))
