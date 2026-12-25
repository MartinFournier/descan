"""
Rename photos and their sidecars together, without ever overwriting a file.

A record of every move is saved first, so an interrupted run can be undone with
``descan-rename FOLDER --recover``.
"""

from __future__ import annotations

import ctypes
import errno
import json
import os
import re
import secrets
import sys
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows: two runs at once aren't noticed there
    fcntl = None  # type: ignore[assignment]

JOURNAL = ".descan_rename.json"
TEMPORARY = ".rename_tmp_"
MAX_NAME = 255  # bytes, on every common filesystem
VIDEOS = {".mov", ".mp4"}  # beside a Live Photo; they don't own its sidecar

Move = tuple[Path, Path]
Entry = tuple[Path, Path, Path]  # source, temporary, target


class RenameError(RuntimeError):
    """The message says what to do. No file was lost."""


DUPLICATE = re.compile(r"(.+)_\d{2}(\.[^.]+)", re.DOTALL)  # foo_01.png, for foo.png


def _folded(name: str) -> str:
    """The same for names that some filesystems don't tell apart."""
    return unicodedata.normalize("NFC", name).casefold()


class _Names:
    """Finds a file by name, else by the only one that differs just in form."""

    def __init__(self, names: Iterable[str]) -> None:
        self.exact = set(names)
        self.similar: dict[str, list[str]] = defaultdict(list)
        for name in self.exact:
            self.similar[_folded(name)].append(name)

    def find(self, name: str) -> str | None:
        if name in self.exact:
            return name
        similar = self.similar.get(_folded(name), [])
        return similar[0] if len(similar) == 1 else None


def describes(sidecar: Path, image: Path) -> bool:
    """Whether it is the photo's own sidecar, not that of a darktable duplicate."""
    body = _folded(sidecar.name[:-4])
    return body in (_folded(image.name), _folded(image.stem))


@dataclass
class Sidecars:
    of: dict[Path, list[Path]]  # each image's, the one with its own edits first
    shared: dict[Path, Path]  # images whose foo.xmp may be another file's
    loose: list[Path]  # sidecars that follow no image
    behind: list[Path]  # other files named like an image


def find_sidecars(images: list[Path], start: str = "") -> Sidecars:
    """
    Match ``.xmp`` files to images.

    Handles ``foo.png.xmp`` (darktable), ``foo_01.png.xmp`` (its duplicates) and
    ``foo.xmp``. Files whose folded name doesn't begin with ``start`` are ignored.
    """
    chosen = set(images)
    sidecars: dict[Path, list[Path]] = {image: [] for image in images}
    shared: dict[Path, Path] = {}
    loose: list[Path] = []
    behind: list[Path] = []
    folders: dict[Path, list[Path]] = defaultdict(list)
    for image in images:
        folders[image.parent].append(image)
    for folder, here in folders.items():
        names = {
            entry.name
            for entry in os.scandir(folder)
            if (not start or _folded(entry.name).startswith(start)) and entry.is_file()
        }
        others = [name for name in names if Path(name).suffix.lower() != ".xmp"]
        known = _Names(others)
        stems: dict[str, list[str]] = defaultdict(list)
        for name in others:
            stems[Path(name).stem].append(name)
        known_stems = _Names(stems)
        by_stem = []
        for name in sorted(names):
            if Path(name).suffix.lower() != ".xmp":
                continue
            body = name[:-4]
            copy = DUPLICATE.fullmatch(body)
            owner = known.find(body)
            if owner is None and copy:
                owner = known.find(copy[1] + copy[2])
            if owner is None:
                by_stem.append(name)
                continue
            if folder / owner in chosen:
                sidecars[folder / owner].append(folder / name)
            else:
                loose.append(folder / name)
        for image in here:
            # foo.png.xmp before foo_01.png.xmp
            own = [path for path in sidecars[image] if describes(path, image)]
            copies = [path for path in sidecars[image] if path not in own]
            sidecars[image] = sorted(own) + sorted(copies)
        for name in by_stem:
            users = [
                user
                for user in stems.get(known_stems.find(name[:-4]) or "", [])
                if Path(user).suffix.lower() not in VIDEOS
            ]
            ours = [folder / user for user in users if folder / user in chosen]
            if len(users) == 1 and ours:
                sidecars[ours[0]].append(folder / name)
                continue
            loose.append(folder / name)
            shared |= {image: folder / name for image in ours if not sidecars[image]}
        for image in here:
            behind += [
                folder / name
                for name in stems[image.stem]
                if folder / name not in chosen
            ]
    return Sidecars(sidecars, shared, loose, sorted(set(behind)))


def current_sidecar(image: Path) -> tuple[Path | None, bool]:
    """What ``main_sidecars`` says of one image, and if another file may own it."""
    found = find_sidecars([image], _folded(image.stem))
    own = next((path for path in found.of[image] if describes(path, image)), None)
    return own or found.shared.get(image), image in found.shared


def main_sidecars(images: list[Path]) -> dict[Path, Path | None]:
    """The sidecar that describes each image, shared ones included."""
    found = find_sidecars(images)
    return {
        image: next(
            (sidecar for sidecar in found.of[image] if describes(sidecar, image)),
            found.shared.get(image),
        )
        for image in images
    }


def target_sidecar(sidecar: Path, image: Path, new_image: Path) -> Path:
    """Map a sidecar to the renamed image, preserving its naming form."""
    body, extension = sidecar.name[:-4], sidecar.name[-4:]
    if _folded(body) == _folded(image.name):  # foo.png.xmp
        name = new_image.name
    elif _folded(body) == _folded(image.stem):  # foo.xmp
        name = new_image.stem
    elif copy := DUPLICATE.fullmatch(body):  # foo_01.png.xmp
        number = body[len(copy[1]) : -len(copy[2])]
        name = f"{new_image.stem}{number}{new_image.suffix}"
    else:
        raise ValueError(f"{sidecar} isn't a sidecar of {image}")
    return new_image.with_name(name + extension)


def plan_moves(
    groups: Mapping[Path, list[Move]], loose: list[Path]
) -> tuple[list[Move], dict[Path, Path]]:
    """
    Moves that can't collide, and the images left alone with the name in the way.

    Each group is an image, then its sidecars; they move together or not at all.
    When a group stays, its names stay taken, so whatever was to be moved there stays
    too. No image takes a name that a sidecar it doesn't own would then apply to.
    """
    claimed: dict[tuple[Path, str], Path] = {}  # folder, folded name -> sidecar
    for sidecar in loose:
        body = sidecar.name[:-4]
        claimed[sidecar.parent, _folded(body)] = sidecar
        if copy := DUPLICATE.fullmatch(body):
            claimed[sidecar.parent, _folded(copy[1] + copy[2])] = sidecar
    owner = {source: image for image, moves in groups.items() for source, _ in moves}
    wanted: dict[Path, Path] = {}
    skipped: dict[Path, Path] = {}
    for image, moves in groups.items():
        new_image = moves[0][1]
        blocker = next(
            (
                claimed[new_image.parent, _folded(name)]
                for name in (new_image.name, new_image.stem)
                if (new_image.parent, _folded(name)) in claimed
            ),
            None,
        )
        if blocker and new_image != image:
            skipped[image] = blocker
            continue
        for source, target in moves:
            if target in wanted or (
                target not in owner
                and os.path.lexists(target)
                and not _same_name(source, target)
            ):
                skipped[image] = target
                break
        else:
            wanted |= {target: image for _, target in moves}
            wanted[new_image.with_suffix(".xmp")] = image
    waiting = list(skipped)
    while waiting:
        for source, _ in groups[waiting.pop()]:
            rival = wanted.get(source)
            if rival is not None and rival not in skipped:
                skipped[rival] = source
                waiting.append(rival)
    moves = [
        (source, target)
        for image, group in groups.items()
        if image not in skipped
        for source, target in group
        if source != target
    ]
    return moves, skipped


def _same_name(source: Path, target: Path) -> bool:
    """A change of case only, where the filesystem ignores case."""
    return (
        source.name.casefold() == target.name.casefold()
        and source.parent == target.parent
        and target.name not in os.listdir(target.parent)
    )


@contextmanager
def only_run(folder: Path) -> Iterator[None]:
    """
    Refuse to work on a folder while another run is changing it.

    Holds the folder, and shares its parents so that they can't be held. The system
    lets go when the program ends, however it ends.
    """
    held: list[int] = []
    try:
        for path in (folder, *folder.parents) if fcntl else ():
            mode = fcntl.LOCK_EX if path == folder else fcntl.LOCK_SH
            try:
                held.append(os.open(path, os.O_RDONLY))
                fcntl.flock(held[-1], mode | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RenameError(
                    f"Another descan-rename is working in {path}. "
                    "Wait for it to finish, then run this again."
                ) from error
            except OSError:  # some network drives have no locks
                continue
        yield
    finally:
        for number in held:
            os.close(number)


def apply_moves(folder: Path, moves: list[Move]) -> None:
    """Move everything, or put everything back and raise."""
    if not moves:
        return
    for _, target in moves:
        if len(os.fsencode(target.name)) > MAX_NAME:
            raise RenameError(f"Nothing renamed: the new name is too long: {target}")
    for parent in {source.parent for source, _ in moves}:
        if not os.access(parent, os.W_OK | os.X_OK):
            raise RenameError(f"Nothing renamed: can't write in {parent}")
    run = secrets.token_hex(4)
    entries: list[Entry] = [
        (source, source.with_name(f"{TEMPORARY}{run}_{number}"), target)
        for number, (source, target) in enumerate(moves)
    ]
    if os.path.lexists(folder / JOURNAL):
        raise RenameError(f"Nothing renamed: {folder / JOURNAL} is in the way")
    try:
        _save_journal(folder, "staging", entries)
    except OSError as error:
        raise RenameError(f"Nothing renamed: can't save the record: {error}") from error
    try:
        # Everything steps aside first, so a renumber can't meet a file that
        # hasn't moved yet (seq084 -> seq351 while seq351 still has its old name).
        for source, temporary, _ in entries:
            _move(source, temporary)
        _save_journal(folder, "placing", entries)
        for _, temporary, target in entries:
            _move(temporary, target)
    except BaseException as error:
        try:
            recover(folder)
        except (OSError, RenameError) as problem:
            raise RenameError(
                f"Stopped ({error!r}) and couldn't put every file back: {problem}. "
                "No file was lost. Fix that, then run again with --recover."
            ) from error
        if isinstance(error, (OSError, RenameError)):
            raise RenameError(
                f"Nothing renamed, all files put back: {error}"
            ) from error
        raise
    (folder / JOURNAL).unlink()


def recover(folder: Path) -> int:
    """Undo an unfinished rename from its record. Returns the number of files."""
    try:
        record = json.loads((folder / JOURNAL).read_text(encoding="ascii"))
        entries = [
            (folder / source, folder / temporary, folder / target)
            for source, temporary, target in record["moves"]
        ]
        placing = {"staging": False, "placing": True}[record["phase"]]
    except (ValueError, KeyError, TypeError) as error:
        raise RenameError(f"{folder / JOURNAL} can't be read: {error!r}") from error

    if placing:
        missing = [
            target
            for _, temporary, target in entries
            if not os.path.lexists(temporary) and not os.path.lexists(target)
        ]
        if missing:
            raise RenameError(f"{len(missing)} file(s) are gone, first: {missing[0]}")
        for _, temporary, target in entries:
            if not os.path.lexists(temporary):
                _move(target, temporary)
        _save_journal(folder, "staging", entries)
    for source, temporary, _ in entries:
        if os.path.lexists(temporary):
            _move(temporary, source)
        elif not os.path.lexists(source):
            raise RenameError(f"{source} is gone")
    (folder / JOURNAL).unlink()
    return len(entries)


def unfinished(folder: Path, recursive: bool) -> str | None:
    """Why a new run would be unsafe: an earlier one was cut short."""
    if (folder / JOURNAL).exists():
        return (
            "An earlier rename was interrupted. Run again with --recover "
            "to put the files back first."
        )
    for parent in folder.parents:
        if os.path.lexists(parent / JOURNAL):
            return (
                f"A rename of {parent} was interrupted. "
                "Run descan-rename on that folder with --recover first."
            )
    for path in _walk(folder, recursive):
        if path.name == JOURNAL:
            return (
                f"A rename of {path.parent} was interrupted. "
                f"Run descan-rename on that folder with --recover first."
            )
        if path.name.startswith(TEMPORARY):
            return (
                f"{path} was left by an interrupted rename: it is one of your photos "
                "or sidecars. If a parent folder was being renamed, run descan-rename "
                "on it with --recover. Otherwise move the .rename_tmp_ files "
                "elsewhere and give them back their names first."
            )
    return None


def _walk(folder: Path, recursive: bool) -> Iterator[Path]:
    for root, folders, files in os.walk(folder):
        yield from (Path(root, name) for name in files)
        if not recursive:
            folders.clear()


def rename_new(source: Path, target: Path) -> None:
    """
    Rename in one step that fails if the target exists, even if it just appeared.

    Raises FileExistsError, or RenameError where the system can't promise that.
    """
    if sys.platform == "win32":
        os.rename(source, target)  # never replaces a file there
        return
    names = os.fsencode(source), os.fsencode(target)
    library = ctypes.CDLL(None, use_errno=True)
    try:
        if sys.platform == "darwin":
            failed = library.renamex_np(*names, ctypes.c_uint(4))  # RENAME_EXCL
        else:
            here = ctypes.c_int(-100)  # AT_FDCWD
            flag = ctypes.c_uint(1)  # RENAME_NOREPLACE
            failed = library.renameat2(here, names[0], here, names[1], flag)
        number = ctypes.get_errno() if failed else 0
    except AttributeError:  # an old system
        number = errno.ENOSYS
    if number in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP):
        raise RenameError(
            f"{source} was left alone: this drive or system can't rename without "
            "the risk of overwriting a file. Copy the folder to a local drive first"
        )
    if number:
        raise OSError(number, os.strerror(number), str(source), None, str(target))


def _move(source: Path, target: Path) -> None:
    try:
        rename_new(source, target)
    except FileExistsError as error:
        raise RenameError(f"{target} already exists") from error


def _save_journal(folder: Path, phase: str, entries: list[Entry]) -> None:
    moves = [[str(path.relative_to(folder)) for path in entry] for entry in entries]
    temporary = folder / f"{JOURNAL}.tmp"
    # ASCII escapes also keep file names that aren't valid UTF-8.
    try:
        with temporary.open("w", encoding="ascii") as file:
            json.dump({"phase": phase, "moves": moves}, file)
            file.flush()
            os.fsync(file.fileno())
        temporary.replace(folder / JOURNAL)
    finally:
        temporary.unlink(missing_ok=True)
