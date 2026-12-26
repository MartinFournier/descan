"""Pick the crops of a run that most need a look."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

SAME = 0.06  # prints of one size are cut this much alike
LONG = 1.9  # times as long as wide; 10 x 18 cm is 1.8


@dataclass(frozen=True)
class Crop:
    name: str
    width: float  # in one unit for the whole run
    height: float
    edges: tuple[str, ...] = ()  # of the scan that it reaches

    @property
    def sides(self) -> tuple[float, float]:
        return min(self.width, self.height), max(self.width, self.height)


# Half-open bounds in the sorted distinct short- and long-side coordinates.
Rectangle = tuple[int, int, int, int]
Size = tuple[float, float]


def _window(values: list[float], size: float, below: float = SAME) -> tuple[int, int]:
    # Use the original ratio comparison, including its rounding at the bounds.
    def distance(value: float) -> float:
        return value / size - 1

    return (
        bisect_left(values, -below, key=distance),
        bisect_right(values, SAME, key=distance),
    )


def _intersection(first: Rectangle, other: Rectangle) -> Rectangle:
    return (
        max(first[0], other[0]),
        min(first[1], other[1]),
        max(first[2], other[2]),
        min(first[3], other[3]),
    )


def _nonempty(rectangle: Rectangle) -> bool:
    x0, x1, y0, y1 = rectangle
    return x0 < x1 and y0 < y1


def _union(rectangles: list[Rectangle]) -> Counter[Rectangle]:
    """Count an overlapping set of four candidate windows only once."""
    terms: Counter[Rectangle] = Counter()
    for rectangle in dict.fromkeys(rectangles):
        if not _nonempty(rectangle):
            continue
        for earlier, count in list(terms.items()):
            overlap = _intersection(earlier, rectangle)
            if _nonempty(overlap):
                terms[overlap] -= count
        terms[rectangle] += 1
    return terms


def _query(
    points: list[tuple[int, int, int]], rectangles: set[Rectangle], height: int
) -> dict[Rectangle, int]:
    """Count points in every rectangle with one sweep and a prefix-sum tree."""
    edges = sorted(
        (x, sign, box)
        for box in rectangles
        if _nonempty(box)
        for x, sign in ((box[0], -1), (box[1], 1))
    )
    prefix_tree = [0] * (height + 1)

    def prefix(stop: int) -> int:
        result = 0
        while stop:
            result += prefix_tree[stop]
            stop -= stop & -stop
        return result

    sums: dict[Rectangle, int] = dict.fromkeys(rectangles, 0)
    index = 0
    for stop, sign, box in edges:
        while index < len(points) and points[index][0] < stop:
            _, y, weight = points[index]
            position = y + 1
            while position <= height:
                prefix_tree[position] += weight
                position += position & -position
            index += 1
        sums[box] += sign * (prefix(box[3]) - prefix(box[2]))
    return sums


def _counts(crops: Sequence[Crop]) -> dict[Size, tuple[int, int]]:
    """For each size, count matching sizes and possible halves in O(n log n)."""
    freq = Counter(crop.sides for crop in crops)
    shorts = sorted({width for width, _ in freq})
    longs = sorted({height for _, height in freq})
    x = {value: i for i, value in enumerate(shorts)}
    y = {value: i for i, value in enumerate(longs)}
    points = sorted((x[w], y[h], count) for (w, h), count in freq.items())
    requests: dict[Size, tuple[Rectangle, Counter[Rectangle]]] = {}
    rectangles = set()
    for short, long in freq:
        same = (*_window(shorts, short), *_window(longs, long))
        halves = _union(
            [
                box
                for wide, length in ((short, long), (long, short))
                for box in (
                    (*_window(shorts, wide), *_window(longs, length / 2, 0.15)),
                    (*_window(shorts, length / 2, 0.15), *_window(longs, wide)),
                )
            ]
        )
        requests[short, long] = same, halves
        rectangles.add(same)
        rectangles.update(halves)
    sums = _query(points, rectangles, len(longs))
    return {
        size: (sums[same], sum(sums[box] * sign for box, sign in halves.items()))
        for size, (same, halves) in requests.items()
    }


def suspects(crops: Sequence[Crop]) -> list[tuple[str, str]]:
    """Names of crops to look at, with the reason, the likeliest mistakes first."""
    outcomes = _counts(crops)
    instances = Counter(map(id, crops))
    found: dict[str, str] = {}
    for crop in crops:
        alike, halves = outcomes[crop.sides]
        # A print cannot be its own half. Exclude its identity from equals.
        alike -= instances[id(crop)]
        # 13 x 18 is twice 9 x 13, but then there tend to be several.
        if halves >= max(2, 4 * alike):
            found[crop.name] = "twice the size of others: two prints?"
    for crop in crops:
        short, long = crop.sides
        if long > LONG * short:
            found.setdefault(crop.name, "long and narrow: part of a photo, or two?")
    reaching = [crop for crop in crops if crop.edges]
    if len(reaching) > max(3, len(crops) / 4):
        why = "reach the edge of their scan. Fine if you lay prints against it"
        return [*found.items(), (f"{len(reaching)} crops", why)]
    for crop in reaching:
        where = " and ".join(crop.edges)
        found.setdefault(crop.name, f"reaches the {where} edge of the scan: cut off?")
    return list(found.items())
