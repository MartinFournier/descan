"""
Read metadata with exiftool, whatever the files are called.

Never writes to a file it is given: edited sidecars are returned as bytes.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree

EMPTY: tuple = ("", [], {})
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


def edit_sidecars(
    items: list[tuple[bytes | None, dict[str, str]]],
) -> list[bytes | ExiftoolError]:
    """
    Set XMP tags in copies of sidecars; None makes a new one.

    An error takes the place of a sidecar that can't be edited, or where anything but
    those tags would change.
    """
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        before = [folder / f"{number}.xmp" for number in range(len(items))]
        after = [folder / f"{number}-new.xmp" for number in range(len(items))]
        commands: list[str] = []
        for source, target, (data, tags) in zip(before, after, items, strict=True):
            if data is not None:
                source.write_bytes(data)
                target.write_bytes(data)
            values = [f"-{tag}={value}" for tag, value in tags.items()]
            commands += ["-overwrite_original", *values, str(target), "-execute"]
        _call(["-@", "-"], "\n".join(commands).encode())
        every = ("-G1", "-a", "-struct", "-XMP:all")
        old, new = read_metadata(before, *every), read_metadata(after, *every)
        # Numbers as numbers: the same position can be written in several ways.
        plain = read_metadata(after, "-G1", "-n", "-XMP:all")
        results: list[bytes | ExiftoolError] = []
        for source, target, (_, tags) in zip(before, after, items, strict=True):
            ignored = {"SourceFile", "XMP-x:XMPToolkit", *tags}
            kept, now = (
                {key: value for key, value in record.items() if key not in ignored}
                for record in (old.get(source, {}), new.get(target, {}))
            )
            # exiftool drops empty lists, which darktable writes. They say nothing.
            kept = {k: v for k, v in kept.items() if k in now or v not in EMPTY}
            if not _holds(plain.get(target, {}), tags):
                results.append(ExiftoolError("exiftool couldn't edit it"))
            elif not _is_xml(target.read_bytes()):
                results.append(ExiftoolError("the result couldn't be read back"))
            elif kept != now:
                results.append(ExiftoolError("something else in it would change"))
            else:
                results.append(target.read_bytes())
        return results


def _is_xml(data: bytes) -> bool:
    try:
        ElementTree.fromstring(data)
    except (ElementTree.ParseError, ValueError, LookupError):
        return False
    return True


def _holds(record: dict, tags: dict[str, str]) -> bool:
    def same(tag: str, value: str) -> bool:
        found = record.get(tag)
        if "GPS" in tag:
            return found is not None and abs(float(found) - float(value)) < 1e-5
        return str(found) == value

    return all(same(tag, value) for tag, value in tags.items())


def _is_plain(path: Path) -> bool:
    """
    Whether a path survives the trip through stdin and back.

    A line break would turn the rest of the name into an exiftool option, and
    names that aren't UTF-8 come back altered.
    """
    text = str(path)
    return not any(c in "\n\r" or "\ud800" <= c <= "\udfff" for c in text)


def _call(arguments: list, given: bytes = b"") -> bytes:
    try:
        return subprocess.run(
            ["exiftool", *arguments], input=given, capture_output=True, check=False
        ).stdout
    except FileNotFoundError as error:
        raise ExiftoolError("exiftool not found on PATH") from error


def _run(arguments: list, names: bytes = b"") -> list[dict]:
    answer = _call(["-json", *arguments], names)
    try:
        return json.loads(answer.decode(errors="replace") or "[]")
    except ValueError as error:
        raise ExiftoolError(f"exiftool's answer can't be read: {error}") from error
