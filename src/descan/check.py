"""Pick the crops of a run that most need a look."""

from __future__ import annotations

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


def _alike(a: float, b: float, less: float = SAME) -> bool:
    return -less <= a / b - 1 <= SAME


def _same_size(crop: Crop, other: Crop) -> bool:
    return all(map(_alike, other.sides, crop.sides))


def _is_half(crop: Crop, other: Crop) -> bool:
    """Whether two of ``other`` with a gap between them would give ``crop``."""
    return any(
        _alike(across, wide) and _alike(along, long / 2, less=0.15)
        for wide, long in (crop.sides, crop.sides[::-1])
        for across, along in (other.sides, other.sides[::-1])
    )


def suspects(crops: Sequence[Crop]) -> list[tuple[str, str]]:
    """Names of crops to look at, with the reason, the likeliest mistakes first."""
    found: dict[str, str] = {}
    for crop in crops:
        others = [other for other in crops if other is not crop]
        alike = sum(_same_size(crop, other) for other in others)
        halves = sum(_is_half(crop, other) for other in others)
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
