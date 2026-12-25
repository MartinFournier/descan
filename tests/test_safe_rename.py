"""Whatever goes wrong, every photo and every edit must still exist."""

import contextlib
import ctypes
import errno
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from descan import rename_photos as R
from descan import safe_rename as M

needs_exiftool = pytest.mark.skipif(
    shutil.which("exiftool") is None, reason="needs exiftool"
)
PLACED = "1994-08-28__Person_{}00{}__beach.jpg"


@pytest.fixture(autouse=True)
def no_metadata(request, monkeypatch):
    if "exif" not in request.keywords:
        monkeypatch.setattr(R, "read_dates", lambda *_: {})


def rename(monkeypatch, folder, *args):
    monkeypatch.setattr(sys, "argv", ["descan-rename", str(folder), *args])
    return R.main()


def contents(folder):
    return sorted(
        path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file() and path.name != M.JOURNAL
    )


def tree(folder):
    return {
        str(path.relative_to(folder)): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file()
    }


def write(folder, *names):
    for name in names:
        (folder / name).write_bytes(name.encode())


def prefix():
    """``p`` or ``seq``, whichever this version writes."""
    return (
        "seq"
        if R.split_applied_prefix(PLACED.format("seq", 1)[:-4], "Person")[0]
        else "p"
    )


class Stop(Exception):
    """Like a crash: not an error the code expects."""


@pytest.mark.parametrize("moment", range(1, 13))
@pytest.mark.parametrize("error", [KeyboardInterrupt, OSError, Stop])
def test_failure_at_any_moment_puts_everything_back(
    tmp_path, monkeypatch, moment, error
):
    write(tmp_path, *(f"p{i}.jpg" for i in range(5)), "p0.jpg.xmp")
    before = tree(tmp_path)
    calls = 0
    real = M.rename_new

    def failing(source, target):
        nonlocal calls
        calls += 1
        if calls == moment:
            raise error("now")
        return real(source, target)

    monkeypatch.setattr(M, "rename_new", failing)
    if error is OSError:
        assert rename(monkeypatch, tmp_path, "--apply") == 2
    else:
        with pytest.raises(error):
            rename(monkeypatch, tmp_path, "--apply")
    assert tree(tmp_path) == before


@pytest.mark.parametrize("moment", range(1, 13))
def test_killed_run_blocks_the_next_until_recovered(tmp_path, monkeypatch, moment):
    write(tmp_path, *(f"p{i}.jpg" for i in range(5)), "p0.jpg.xmp")
    before = tree(tmp_path)
    script = f"""
import os, sys
from pathlib import Path
from descan import rename_photos as R, safe_rename as M
R.read_dates = lambda *_: {{}}
real, calls = M.rename_new, [0]
def rename(source, target):
    calls[0] += 1
    if calls[0] == {moment}:
        os._exit(9)  # power cut
    return real(source, target)
M.rename_new = rename
sys.argv = ["x", {str(tmp_path)!r}, "--apply"]
R.main()
"""
    paths = os.pathsep.join(sys.path)
    done = subprocess.run(
        [sys.executable, "-c", script], env={**os.environ, "PYTHONPATH": paths}
    )
    assert done.returncode == 9
    for args in ([], ["--apply"]):
        stuck = tree(tmp_path)
        assert rename(monkeypatch, tmp_path, *args) == 2
        assert tree(tmp_path) == stuck
    assert rename(monkeypatch, tmp_path, "--recover") == 0
    assert tree(tmp_path) == before
    assert rename(monkeypatch, tmp_path, "--apply") == 0
    assert contents(tmp_path) == sorted(before.values())


def test_files_from_an_older_interrupted_run_are_not_touched(
    tmp_path, monkeypatch, caplog
):
    write(tmp_path, ".rename_tmp_0", "a.jpg")
    before = tree(tmp_path)
    assert rename(monkeypatch, tmp_path, "--apply") == 2
    assert "one of your photos" in caplog.text
    assert tree(tmp_path) == before


def test_leftover_sidecar_keeps_its_name_and_edits(tmp_path, monkeypatch):
    names = [PLACED.format(prefix(), i) for i in (1, 2, 3)]
    write(tmp_path, *names, *(f"{name}.xmp" for name in names))
    (tmp_path / names[0]).unlink()
    before = tree(tmp_path)
    assert rename(monkeypatch, tmp_path, "--apply") == 0
    assert tree(tmp_path) == before  # seq001 is taken, so nobody can shift


@pytest.mark.parametrize("ending", [".jpg.xmp", ".xmp", "_01.jpg.xmp"])
def test_photo_never_picks_up_edits_of_a_deleted_one(tmp_path, monkeypatch, ending):
    names = [PLACED.format(prefix(), i) for i in (1, 2)]
    orphan = names[0][:-4] + ending
    write(tmp_path, names[1], orphan)
    before = tree(tmp_path)
    assert rename(monkeypatch, tmp_path, "--apply") == 0
    assert tree(tmp_path) == before


def test_shared_sidecar_does_not_push_a_photo_over_another(tmp_path, monkeypatch):
    names = [PLACED.format(prefix(), i) for i in (1, 2, 3)]
    stem = names[0][:-4]
    write(tmp_path, *names, f"{stem}.png", f"{stem}.xmp")
    before = contents(tmp_path)
    assert rename(monkeypatch, tmp_path, "--apply") == 0
    assert contents(tmp_path) == before
    assert (tmp_path / names[0]).read_bytes() == names[0].encode()


def test_name_too_long_or_read_only_folder_changes_nothing(tmp_path, monkeypatch):
    write(tmp_path, "a.jpg", "b" * 240 + ".jpg")
    before = tree(tmp_path)
    assert rename(monkeypatch, tmp_path, "--apply") == 2
    assert tree(tmp_path) == before

    (tmp_path / ("b" * 240 + ".jpg")).unlink()
    locked = tmp_path / "locked"
    locked.mkdir()
    write(locked, "c.jpg")
    before = tree(tmp_path)
    monkeypatch.setattr(os, "access", lambda path, mode: Path(path) != locked)
    assert rename(monkeypatch, tmp_path, "--apply", "--recursive") == 2
    assert tree(tmp_path) == before


def test_every_sidecar_follows_its_photo(tmp_path, monkeypatch):
    write(tmp_path, "a.jpg", "a.jpg.xmp", "a_01.jpg.xmp", "b.jpg", "b.jpg.XMP")
    write(tmp_path, "c.jpg", "c.xmp", "c.MOV", "d.jpg", "d_01.jpg", "d_01.jpg.xmp")
    assert rename(monkeypatch, tmp_path, "--apply") == 0
    found = {
        value.decode(): Path(name).name.split("__", 2)[-1]
        for name, value in tree(tmp_path).items()
    }
    stem = {path.read_bytes().decode(): path.stem for path in tmp_path.glob("*.jpg")}
    names = {value.decode(): name for name, value in tree(tmp_path).items()}
    assert names["a.jpg.xmp"] == stem["a.jpg"] + ".jpg.xmp"
    assert names["a_01.jpg.xmp"] == stem["a.jpg"] + "_01.jpg.xmp"
    assert names["b.jpg.XMP"] == stem["b.jpg"] + ".jpg.XMP"
    assert names["c.xmp"] == stem["c.jpg"] + ".xmp"
    assert names["d_01.jpg.xmp"] == stem["d_01.jpg"] + ".jpg.xmp"
    assert found["c.MOV"] == "c.MOV"
    before = tree(tmp_path)
    assert rename(monkeypatch, tmp_path, "--apply") == 0
    assert tree(tmp_path) == before


def test_sidecar_of_a_raw_file_stays_with_it(tmp_path, monkeypatch, caplog):
    write(tmp_path, "a.jpg", "a.CR2", "a.xmp")
    before = tree(tmp_path)
    assert rename(monkeypatch, tmp_path, "--apply") == 0
    assert tree(tmp_path) == before
    assert "skip a.jpg (shares sidecar a.xmp)" in caplog.text


def test_links_are_left_alone(tmp_path, monkeypatch):
    write(tmp_path, "real.jpg")
    (tmp_path / "link.jpg").symlink_to("real.jpg")
    assert rename(monkeypatch, tmp_path, "--apply") == 0
    assert (tmp_path / "link.jpg").is_symlink()


def test_recovers_names_that_are_not_utf8(tmp_path):
    source = Path(os.fsdecode(os.fsencode(tmp_path) + b"/ann\xe9e.jpg"))
    moved, target = tmp_path / ".rename_tmp_x_0", tmp_path / "new.jpg"
    moved.write_bytes(b"photo")
    M._save_journal(tmp_path, "staging", [(source, moved, target)])
    assert M.recover(tmp_path) == 1
    assert source.read_bytes() == b"photo"


def test_random_folders_lose_nothing(tmp_path, monkeypatch):
    rng = random.Random(1)
    parts = [PLACED.format(prefix(), i)[:-4] for i in range(1, 7)]
    parts += ["a", "a_01", "b", "3x_b_p02"]
    for number in range(400):
        folder = tmp_path / str(number)
        folder.mkdir()
        for _ in range(rng.randint(2, 14)):
            stem = rng.choice(parts)
            ends = [".jpg", ".png", ".xmp", ".jpg.xmp", "_01.jpg.xmp", ".CR2", ".MOV"]
            name = stem + rng.choice(ends)
            (folder / name).write_bytes(f"{number} {name}".encode())
        before = contents(folder)
        for _ in range(3):
            assert rename(monkeypatch, folder, "--apply") in (0, 1)  # 1: no photos
            assert contents(folder) == before
            for photo in folder.glob("*.jpg"):
                edits = photo.with_name(photo.name + ".xmp")
                if edits.exists():
                    assert edits.read_bytes() == photo.read_bytes() + b".xmp"


@pytest.mark.exif
@needs_exiftool
def test_capture_date_used_when_the_sidecar_has_none(tmp_path, monkeypatch):
    image = cv2.imencode(".jpg", np.zeros((16, 16, 3), np.uint8))[1].tobytes()
    for name, tag in (("own", "DateTimeOriginal"), ("scan", "CreateDate")):
        path = tmp_path / f"{name}.jpg"
        path.write_bytes(image)
        subprocess.run(
            ["exiftool", "-q", "-overwrite_original"]
            + [f"-{tag}=2015:06:07 10:00:00", str(path)],
            check=True,
        )
        subprocess.run(
            ["exiftool", "-q", "-XMP-xmp:Rating=3", f"{path}.xmp"], check=True
        )
    assert rename(monkeypatch, tmp_path, "--apply") == 0
    dated = [path.name for path in tmp_path.glob("2015-06-07*.jpg")]
    assert len(dated) == 1
    assert dated[0].endswith("__own.jpg")


@pytest.mark.exif
def test_missing_exiftool_renames_nothing(tmp_path, monkeypatch):
    write(tmp_path, "a.jpg")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert rename(monkeypatch, tmp_path, "--apply") == 2
    assert (tmp_path / "a.jpg").exists()


def hold(folder):
    """Another run, busy with this folder until it is told to stop."""
    script = f"""
import sys
from pathlib import Path
from descan.safe_rename import only_run
with only_run(Path({str(folder)!r})):
    print("held", flush=True)
    sys.stdin.read()
"""
    run = subprocess.Popen(
        [sys.executable, "-c", script],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert run.stdout.readline() == "held\n"
    return run


@pytest.mark.skipif(M.fcntl is None, reason="no locks here")
@pytest.mark.parametrize("busy", [".", "sub", ".."])
def test_two_runs_never_work_on_the_same_files(tmp_path, monkeypatch, caplog, busy):
    folder = tmp_path / "photos"
    (folder / "sub").mkdir(parents=True)
    write(folder, "a.jpg")
    before = tree(folder)
    run = hold((folder / busy).resolve())
    try:
        assert rename(monkeypatch, folder, "--apply") == 2
        assert rename(monkeypatch, folder, "--recover") == 2
        assert "Another descan-rename" in caplog.text
        assert tree(folder) == before
        assert rename(monkeypatch, folder) == 0  # a dry run may look
        write(tmp_path, "b.jpg")
        beside = tmp_path / "beside"
        beside.mkdir()
        write(beside, "c.jpg")
        assert rename(monkeypatch, beside, "--apply") == (2 if busy == ".." else 0)
    finally:
        run.kill()
        run.communicate()
    assert rename(monkeypatch, folder, "--apply") == 0


def test_an_earlier_record_is_never_replaced(tmp_path):
    write(tmp_path, "a.jpg", M.JOURNAL)
    before = tree(tmp_path)
    with pytest.raises(M.RenameError, match="in the way"):
        M.apply_moves(tmp_path, [(tmp_path / "a.jpg", tmp_path / "b.jpg")])
    assert tree(tmp_path) == before


def test_an_unsaved_record_stops_the_run(tmp_path, monkeypatch):
    write(tmp_path, "a.jpg")

    def full(*_):
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", full)
    assert rename(monkeypatch, tmp_path, "--apply") == 2
    assert tree(tmp_path) == {"a.jpg": b"a.jpg"}


def test_interrupted_parent_blocks_a_subfolder(tmp_path, monkeypatch, caplog):
    folder = tmp_path / "sub"
    folder.mkdir()
    write(folder, "a.jpg")
    write(tmp_path, M.JOURNAL)
    assert rename(monkeypatch, folder, "--apply") == 2
    assert f"A rename of {tmp_path} was interrupted" in caplog.text
    assert (folder / "a.jpg").exists()


@pytest.mark.parametrize("moment", range(1, 25))
def test_recovery_can_be_cut_short_too(tmp_path, monkeypatch, moment):
    write(tmp_path, *(f"p{i}.jpg" for i in range(5)), "p0.jpg.xmp")
    before = tree(tmp_path)
    calls = 0
    real = M.rename_new

    def stopping(limit):
        def step(source, target):
            nonlocal calls
            calls += 1
            if calls >= limit:
                raise Stop
            return real(source, target)

        return step

    with monkeypatch.context() as patched:
        patched.setattr(M, "rename_new", stopping(9))
        with pytest.raises(Stop):  # it can't put the files back either
            rename(patched, tmp_path, "--apply")
    calls = 0
    with monkeypatch.context() as patched:
        patched.setattr(M, "rename_new", stopping(moment))
        with contextlib.suppress(Stop):
            rename(patched, tmp_path, "--recover")
    if (tmp_path / M.JOURNAL).exists():
        assert rename(monkeypatch, tmp_path, "--recover") == 0
    assert tree(tmp_path) == before


def test_a_name_taken_at_the_last_moment_is_not_overwritten(tmp_path, monkeypatch):
    write(tmp_path, "a.jpg")
    real = M._save_journal

    def late(folder, phase, entries):
        real(folder, phase, entries)
        if phase == "placing":
            entries[0][2].write_bytes(b"new")

    monkeypatch.setattr(M, "_save_journal", late)
    assert rename(monkeypatch, tmp_path, "--apply") == 2
    assert (tmp_path / "a.jpg").read_bytes() == b"a.jpg"
    assert b"new" in contents(tmp_path)


def appears(monkeypatch, wanted):
    """Another program makes a file just before one is moved to that name."""
    real = M.rename_new

    def late(source, target):
        if wanted(source, target) and not target.exists():
            target.write_bytes(b"competitor")
        return real(source, target)

    monkeypatch.setattr(M, "rename_new", late)


def test_a_file_that_appears_just_before_the_move_survives(tmp_path, monkeypatch):
    write(tmp_path, "a.jpg", "a.jpg.xmp", "b.jpg")
    before = tree(tmp_path)
    with monkeypatch.context() as patched:
        appears(patched, lambda _, target: target.name.endswith("__b.jpg"))
        assert rename(patched, tmp_path, "--apply") == 2
    after = tree(tmp_path)
    (rival,) = after.keys() - before.keys()
    assert after.pop(rival) == b"competitor"
    assert after == before
    assert not (tmp_path / M.JOURNAL).exists()


@pytest.mark.parametrize("phase", ["staging", "placing"])
def test_a_file_that_appears_during_recovery_survives(tmp_path, monkeypatch, phase):
    write(tmp_path, "a.jpg", "a.jpg.xmp", "b.jpg")
    before = tree(tmp_path)

    def stop(*_):
        raise Stop

    with monkeypatch.context() as patched:
        real = M.rename_new
        limit = {"staging": 2, "placing": 5}[phase]
        calls = iter(range(limit))
        patched.setattr(
            M,
            "rename_new",
            lambda *a: real(*a) if next(calls, None) is not None else stop(),
        )
        with pytest.raises(Stop):
            M.apply_moves(
                tmp_path,
                [
                    (tmp_path / name, tmp_path / f"new_{name}")
                    for name in sorted(before)
                ],
            )
    with monkeypatch.context() as patched:
        appears(patched, lambda _, target: target.name == "a.jpg")
        assert rename(patched, tmp_path, "--recover") == 2
    assert (tmp_path / "a.jpg").read_bytes() == b"competitor"
    assert contents(tmp_path) == sorted([*before.values(), b"competitor"])
    # Once it is out of the way, nothing is lost.
    (tmp_path / "a.jpg").rename(tmp_path / "rival")
    assert rename(monkeypatch, tmp_path, "--recover") == 0
    assert tree(tmp_path) == {**before, "rival": b"competitor"}


@pytest.mark.parametrize("number", [errno.EINVAL, errno.ENOSYS, errno.ENOTSUP])
@pytest.mark.skipif(sys.platform != "linux", reason="replaces a Linux call")
def test_a_drive_without_safe_renames_is_refused(tmp_path, monkeypatch, caplog, number):
    write(tmp_path, "a.jpg", "b.jpg")
    before = tree(tmp_path)

    class Library:
        def renameat2(self, *_):
            ctypes.set_errno(number)
            return -1

    monkeypatch.setattr(M.ctypes, "CDLL", lambda *_, **__: Library())
    assert rename(monkeypatch, tmp_path, "--apply") == 2
    assert "can't rename without" in caplog.text
    assert tree(tmp_path) == before


@pytest.mark.parametrize("cut", [False, True])
def test_a_change_of_case_only(tmp_path, monkeypatch, cut):
    """Also on drives that ignore case: set DESCAN_CASEFOLD to a folder on one."""
    folder = Path(os.environ.get("DESCAN_CASEFOLD", tmp_path)) / f"case{cut}"
    folder.mkdir()
    write(folder, "Beach.jpg", "Beach.jpg.xmp")
    before = tree(folder)
    moves = [(folder / name, folder / name.lower()) for name in before]
    if cut:
        real, calls = M.rename_new, iter(range(3))

        def stop(*arguments):
            if next(calls, None) is None:
                raise Stop
            return real(*arguments)

        with monkeypatch.context() as patched:
            patched.setattr(M, "rename_new", stop)
            with pytest.raises(Stop):
                M.apply_moves(folder, moves)
        assert M.recover(folder) == 2
        assert tree(folder) == before
    M.apply_moves(folder, moves)
    assert tree(folder) == {name.lower(): data for name, data in before.items()}


def test_a_sidecar_added_while_planning_stops_the_run(tmp_path, monkeypatch, caplog):
    write(tmp_path, "a.jpg")

    def slow(*_):
        write(tmp_path, "a.jpg.xmp")
        return {}

    monkeypatch.setattr(R, "read_dates", slow)
    assert rename(monkeypatch, tmp_path, "--apply") == 2
    assert "changed meanwhile" in caplog.text
    assert set(tree(tmp_path)) == {"a.jpg", "a.jpg.xmp"}


@pytest.mark.parametrize(
    ("photo", "sidecar"),
    [
        ("IMG.JPG", "IMG.jpg.xmp"),
        ("IMG.JPG", "img.xmp"),
        ("IMG.JPG", "IMG_01.jpg.xmp"),
        ("été.jpg", "été.jpg.xmp"),
    ],
)
def test_sidecar_written_differently_still_follows(
    tmp_path, monkeypatch, photo, sidecar
):
    write(tmp_path, photo, sidecar)
    assert rename(monkeypatch, tmp_path, "--apply") == 0
    names = {value.decode(): name for name, value in tree(tmp_path).items()}
    stem = Path(names[photo]).stem
    assert stem != Path(photo).stem
    assert names[sidecar].startswith(stem)


def test_unclear_and_leftover_sidecars_stay_and_are_named(
    tmp_path, monkeypatch, caplog
):
    write(tmp_path, "b.jpg", "beach.jpg", "beach_2001.jpg.xmp")
    images = [tmp_path / "b.jpg", tmp_path / "beach.jpg"]
    found = M.find_sidecars(images)
    assert found.loose == [tmp_path / "beach_2001.jpg.xmp"]
    assert rename(monkeypatch, tmp_path, "--apply") == 0
    assert (tmp_path / "beach_2001.jpg.xmp").exists()
    assert "e.g. beach_2001.jpg.xmp" in caplog.text


def test_date_never_comes_from_a_duplicates_sidecar(tmp_path, monkeypatch):
    write(tmp_path, "a.jpg", "a_01.jpg.xmp")
    asked = []
    monkeypatch.setattr(R, "read_dates", lambda paths, *_: asked.extend(paths) or {})
    assert rename(monkeypatch, tmp_path) == 0
    assert asked == [tmp_path / "a.jpg"]


def test_unreadable_sidecar_and_bad_name_change_nothing(tmp_path, monkeypatch):
    write(tmp_path, "a.jpg", "a.jpg.xmp")
    before = tree(tmp_path)
    assert rename(monkeypatch, tmp_path, "--apply", "--name", "A/B") == 2
    real = os.access
    monkeypatch.setattr(
        os, "access", lambda path, mode: "xmp" not in str(path) and real(path, mode)
    )
    assert rename(monkeypatch, tmp_path, "--apply") == 2
    assert tree(tmp_path) == before


def test_no_sidecar_lands_where_it_would_apply_to_two_photos():
    a, b, edits = Path("/p/a.jpg"), Path("/p/b.png"), Path("/p/b.xmp")
    groups = {
        a: [(a, Path("/p/new.jpg"))],
        b: [(b, Path("/p/new.png")), (edits, Path("/p/new.xmp"))],
    }
    moves, skipped = M.plan_moves(groups, [])
    assert moves == groups[a]
    assert list(skipped) == [b]


@pytest.mark.parametrize("orphan", ["NEW.JPG.xmp", "New_01.JPG.xmp", "NEW.xmp"])
def test_orphan_sidecars_are_not_adopted_whatever_their_case(orphan):
    a = Path("/p/a.jpg")
    groups = {a: [(a, Path("/p/new.jpg"))]}
    assert M.plan_moves(groups, [Path("/p", orphan)]) == ([], {a: Path("/p", orphan)})
    elsewhere = Path("/other", orphan)
    assert M.plan_moves(groups, [elsewhere]) == (groups[a], {})
