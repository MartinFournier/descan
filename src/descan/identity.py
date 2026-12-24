"""Photo identity that survives renames and metadata edits."""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from descan.exiftool import read_metadata

BATCH_SIZE = 64


def photo_id(image: Path, data_hash: str | None) -> str:
    """Key from exiftool's ImageDataHash, else (e.g. BMP) the whole file."""
    if data_hash:
        return f"data:{data_hash}"
    return f"file:{hashlib.sha256(image.read_bytes()).hexdigest()}"


def read_photo_ids(images: list[Path]) -> dict[Path, str]:
    def read(batch: list[Path]) -> dict[Path, str]:
        records = read_metadata(batch, "-ImageDataHash")
        return {
            image: photo_id(image, records.get(image, {}).get("ImageDataHash"))
            for image in batch
        }

    batches = [images[i : i + BATCH_SIZE] for i in range(0, len(images), BATCH_SIZE)]
    ids: dict[Path, str] = {}
    with ThreadPoolExecutor(max_workers=os.cpu_count()) as pool:
        for found in pool.map(read, batches):
            ids.update(found)
    return ids
