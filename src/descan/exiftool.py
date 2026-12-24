"""Read metadata with exiftool. Read-only, whatever the files are called."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
from pathlib import Path

RETRIES = 100  # more missing answers than this isn't about odd names
PIXEL = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGNgAAAAAgABSK+kcQAA"
    "AABJRU5ErkJggg=="
)


class ExiftoolError(RuntimeError):
    pass


def read_metadata(paths: list[Path], *options: str) -> dict[Path, dict]:
    """
    Return exiftool's record for each absolute path that exists.

    Files it can't read have a record without tags. Raises ExiftoolError rather
    than let a failure pass for missing metadata.
    """
    plain = [path for path in paths if _is_plain(path)]
    found: dict[Path, dict] = {}
    if plain:
        # Paths go on stdin, one per line: large folders exceed the argv limit.
        names = b"\n".join(os.fsencode(path) for path in plain)
        for record in _run([*options, "-@", "-"], names):
            found[Path(record["SourceFile"])] = record
    # Some names come back changed or not at all, so those files are read alone.
    alone = [path for path in paths if path not in found and os.path.lexists(path)]
    if len([path for path in alone if _is_plain(path)]) <= RETRIES:
        for path in alone:
            records = _run([*options, path])
            if len(records) == 1:
                found[path] = records[0]
    missing = [path for path in paths if path not in found and path.exists()]
    if missing:
        raise ExiftoolError(
            f"exiftool gave no answer for {len(missing)} file(s), first: {missing[0]}"
        )
    return found


def require_image_hash() -> None:
    """Photos are recognised by ImageDataHash, which old versions don't have."""
    with tempfile.TemporaryDirectory() as folder:
        sample = Path(folder, "sample.png")
        sample.write_bytes(PIXEL)
        if "ImageDataHash" not in read_metadata([sample], "-ImageDataHash")[sample]:
            raise ExiftoolError("This exiftool doesn't know ImageDataHash: update it.")


def _is_plain(path: Path) -> bool:
    """
    Whether a path survives the trip through stdin and back.

    A line break would turn the rest of the name into an exiftool option, and
    names that aren't UTF-8 come back altered.
    """
    text = str(path)
    return not any(c in "\n\r" or "\ud800" <= c <= "\udfff" for c in text)


def _run(arguments: list, names: bytes = b"") -> list[dict]:
    try:
        result = subprocess.run(
            ["exiftool", "-json", *arguments],
            input=names,
            capture_output=True,
            check=False,
        )
        return json.loads(result.stdout.decode(errors="replace") or "[]")
    except FileNotFoundError as error:
        raise ExiftoolError("exiftool not found on PATH") from error
    except ValueError as error:
        raise ExiftoolError(f"exiftool's answer can't be read: {error}") from error
