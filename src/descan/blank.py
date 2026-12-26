"""A scan of the empty bed, to tell the scanner's own faults from photos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from descan.imageio import Look, read_image, read_look, resize_for_detection

SAME_SIZE = 0.015  # scanners round the area they scan


@dataclass(frozen=True)
class Blank:
    image: np.ndarray  # small
    shape: tuple[int, ...]  # of the file
    dpi: float | None

    @property
    def lid(self) -> tuple[float, float, float]:
        """The usual colour of the lid, as OpenCV's Lab."""
        lab = cv2.cvtColor(self.image, cv2.COLOR_BGR2LAB).reshape(-1, 3)
        lightness, a, b = np.median(lab, axis=0)
        return float(lightness), float(a), float(b)

    def covers(self, scan: np.ndarray, look: Look) -> bool:
        """Whether the scan is of the same area, as far as the files say."""
        ratios = [
            ours / its for ours, its in zip(self.shape, scan.shape[:2], strict=True)
        ]
        # Without both resolutions, only the proportions can be compared.
        wanted = self.dpi / look.dpi if self.dpi and look.dpi else ratios[0]
        return all(abs(ratio / wanted - 1) < SAME_SIZE for ratio in ratios)


def read_blank(path: Path, size: int) -> Blank:
    """Raises ValueError if the bed wasn't empty, or the file isn't an image."""
    image = read_image(path)
    small, _ = resize_for_detection(image, size)
    lightness = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    lid = float(np.median(lightness))
    if lid < 128:
        raise ValueError("it is dark: scan the empty bed with the lid closed")
    # Marks on the glass are fine; a forgotten photo covers more than that.
    if float((lightness < lid - 60).mean()) > 0.03:
        raise ValueError("the bed isn't empty")
    return Blank(small, image.shape[:2], read_look(path).dpi)
