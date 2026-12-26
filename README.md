# descan

[![CI](https://github.com/MartinFournier/descan/actions/workflows/ci.yml/badge.svg)](https://github.com/MartinFournier/descan/actions/workflows/ci.yml)

Split the individual photos out of flatbed scans into one auto-oriented PNG per
photo. One scan usually holds several loose prints; `descan` writes each to its
own file.

## Pipeline

Run in order. The first step is automatic, the others are quick manual passes:

1. **`descan-split`** splits each scan into one PNG per photo. For better results, first
   [scan the empty bed](#blank-scan).
2. **`descan-trim`** trims leftover lid margins.
3. **`descan-crop`** hand-fixes misses and bad splits.
4. **`descan-turn`** turns photos that are still sideways. Do it before dating.
5. **`descan-timeline`** (optional) finds dates and lets you choose them.
6. **`descan-rename`** writes dated, ordered filenames.

This example assumes flat scan and photo folders. Finish re-splitting flagged crops
or move unresolved files out of the photo folder before dating: the timeline scans
subfolders, including `to-split/`, but the rename shown here does not. For a finished
collection in subfolders, add `--recursive` to the rename.

```bash
descan-fetch-models                                   # once, to read and match photos
descan-split ~/Scans ~/Photos --blank ~/Scans/blank.png
descan-trim ~/Photos --blank ~/Scans/blank.png
descan-crop ~/Photos/to-split ~/Photos --replace      # what you flagged in descan-trim
descan-turn ~/Photos
descan-timeline build ~/Photos --scans ~/Scans        # ends with the review
descan-timeline export ~/Photos --output ~/plan.json
descan-rename ~/Photos --timeline ~/plan.json         # lists; add --apply to do it
descan-timeline scan ~/Photos                         # learn the new names
descan-timeline write ~/Photos                        # optional: dates in sidecars
```

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -e .
```

Installs the `descan-split`, `descan-trim`, `descan-crop`, `descan-turn`,
`descan-rename`, `descan-montage`, `descan-timeline` and `descan-fetch-models`
commands, plus a unified `descan <command>` dispatcher (`descan --version`,
`descan --help`). Python 3.12 or later; the YuNet model ships inside the package.
`descan-rename` and `descan-timeline` also need the `exiftool` system package on PATH.

## `descan-split`

```bash
descan-split ~/Scans ~/Out --dry-run --debug   # preview, overlays in Out/debug
descan-split ~/Scans ~/Out                     # write crops
```

Each photo is written whole (not cropped or deskewed) as `<scan>_pNN.png`, with the
scan's colour profile and DPI, then auto-oriented via face detection.

Look at the `--debug` overlays before a real run; `descan-montage ~/Out/debug` tiles them
into one grid. The run ends with the crops most worth a look: those twice the size of
others (two prints?), long and narrow ones, and those that reach the scan's edge. Good
crops can be listed, and bad ones missed.

Nothing is split if two scans have the same name, in two folders for example: their crops
would share names. After an earlier run, a scan is refused, even with `--overwrite`, if:

- a crop there came from another scan of that name;
- a crop there can't be recognised, because it was edited or cut differently by hand.
  Turned and trimmed ones are fine, unless they are too plain to compare;
- a crop it would write already has a sidecar.

Move those crops and their sidecars away, rename the scan, or use another output folder.

| Flag | Purpose |
|------|---------|
| `--dry-run` | Report only, write nothing. |
| `--debug` | Detection overlays to `<out>/debug/`. |
| `--min-area F` | Smallest photo, fraction of scan (`0.012`). Lower catches tiny prints. |
| `--max-photos N` | Cap per scan (`8`). |
| `--margin F` | Border kept around each crop (`0.003`). |
| `--blank FILE` | Scan of the empty bed (see below). |
| `--no-auto-orient` | Skip rotation. |
| `--always-landscape` | Portrait to landscape when no face decides. |
| `--processing-size PX` | Detection resolution (`1200`); output is full-res. |
| `--overwrite` / `--recursive` / `--verbose` | As named. |

### Blank scan

Clean the glass, close the lid on the empty bed, and scan it with the settings and area
you use for photos. Then pass it on every run:

```bash
descan-split ~/Scans ~/Out --blank ~/Scans/blank.png
```

- Uneven light, a tinted lid and marks on the glass no longer hide photos or pass for
  them. Crops keep the scan's own pixels.
- Anything on the bed that is in no crop, such as a nearly white print, is reported, and
  outlined in red with `--debug`. Prints that match the lid almost exactly are still
  missed.
- The blank may be in the scans folder; it isn't split. A scan of another area is split
  without it, with a warning.
- Turn off automatic exposure and colour if you can. Scan a new blank when you change
  settings or the glass gets marked.

## `descan-trim`

```bash
descan-trim ~/Out
```

Shows only PNG crops it would change, original beside trim. **y** accept, **n**
skip, **f** flag, **q** quit. Flagged files move to `to-split/` for the next step,
unless one of the same name is already there: re-split that one first.

If your lid isn't white, add `--blank` with your [blank scan](#blank-scan). A crop that
can't be saved is left as it was.

## `descan-crop`

```bash
descan-crop ~/Scans/one.png ~/Out              # draw boxes on a scan
descan-crop ~/Out/to-split ~/Out --replace     # re-split bad crops in place
```

Drag boxes; a full-window crosshair gives precise corners. **u** undo, **c**
clear, **ENTER**/**ESC** done. Saves `<stem>_pNN.png`, auto-oriented, numbered
after existing crops. A directory argument walks each image; no box means skip.

`--replace` deletes the original once its `_pNN` pieces are written; skipped files stay.
`--overwrite` numbers from `_p01` again, over existing crops. They can't be combined. An
image is left alone if a piece would replace one of the images you are cropping, or if a
sidecar belongs to a piece's name or to the original that `--replace` would delete.

## `descan-turn`

```bash
descan-turn ~/Out
```

Shows nine PNG crops a page. **1**-**9** turns that photo a quarter turn, **ENTER**
saves the page and goes on, **b** goes back, **q** quits and says how to go on from
there. Photos with an orange label are shown turned already, because of a face or, after
`descan-fetch-models stamps`, the date printed on them. That can be wrong: a camera held
upright prints the date sideways.

Do this before dating. A turned photo is a new one to `descan-timeline`, so those with a
sidecar or a decision are left out. If you keep the timeline index elsewhere, pass the
same `--index DIR` here.

## `descan-rename`

```bash
descan-rename ~/Out                                   # dry run
descan-rename ~/Out --apply --name Grandma            # do it
descan-rename ~/Out --apply --fallback-date 1994-XX-XX
descan-rename ~/Out --timeline plan.json              # approved dates
```

Renames to `YYYY-MM-DD__<Name>_seqNNN__<clean>.ext` (a tag approved in `descan-timeline
review` takes the place of `<Name>`), numbered `seqNNN` in ascending capture-date order.
Date comes from each photo's `.xmp` sidecar (or EXIF) via `exiftool`, and the sidecar is
renamed alongside. The name is cleaned: crop suffixes (`_pNN`), sheet markers (`2x/3x`),
and trailing `_1` are stripped, so `3x_beach_p02` becomes `beach`; `--strip TOKEN`
removes extra tokens (e.g. `--strip nickname`). Unknown date digits are written as `X`
(`1994-08-XX`, `1994-XX-XX`) and sort after exact dates. Undated files use
`--fallback-date` (or `XXXX-XX-XX`) and are reported. Re-running is idempotent and
re-sequences after adds or deletes; a date found only in the filename is kept but
reported as unverified. HEIC/HEIF files are renamed too (`descan-timeline` also reads
them; the other commands skip them). `seqNNN` widens past 999 photos; older `_pNNN__`
prefixes are converted.

No file is ever overwritten, even one that appears during the run. Drives that can't
promise that, such as most NFS shares, are refused: work on a local copy. If a rename is
interrupted, `descan-rename ~/Out --recover` puts every file back under its old name. A
photo that shares a sidecar with another file, or whose date the plan marks as doubtful,
is skipped and reported. Only one rename of a folder can run at a time (not checked on
Windows).

## `descan-timeline`

```bash
descan-fetch-models                                 # once
descan-timeline build ~/Photos --scans ~/Scans      # everything, then review
descan-timeline export ~/Photos                     # save decisions as plan.json
descan-timeline write ~/Photos                      # or list dates to put in sidecars
```

`build` can take a long time at first. Stop it whenever you like: the same command
resumes, and later only looks at what is new. It runs these steps, which also work on
their own:

```bash
descan-timeline scan ~/Photos        # index dates and thumbnails; re-run to update
descan-timeline link ~/Photos ~/Scans    # optional: find each crop's scan
descan-timeline stamps ~/Photos          # optional: read dates printed on photos
descan-timeline events ~/Photos          # optional: match photos of one scene
descan-timeline faces ~/Photos           # optional: follow one person
descan-timeline report ~/Photos --open   # contact sheets
descan-timeline review ~/Photos          # decide dates in a browser
```

`report` isn't part of `build`.

Collects every date each photo and its sidecar carry, keeping conflicting values
apart. Photos are never modified, nothing leaves your machine, and only
`write --apply` changes sidecars. The index lives in `~/.local/share/descan/` (or
`--index DIR`). Photos are recognised by their image data, so renaming or editing
metadata is fine. Interrupted scans resume. Needs `exiftool`. If you move the photo
folder, run `scan` once with `--moved-from OLD` to keep its index and decisions.

The report sorts photos into camera dates, dates found only in a sidecar,
dates printed on the photo, dates to check (conflicts, scanner dates, reset clocks),
photos dated only by a name, and undated.

`link` finds crops in the original scans by exact pixels, even if renamed, trimmed
or rotated (not if edited or saved as JPEG). Review can then show one scan at a
time, and dates copied from the scan file are flagged. A crop that fits several scans,
such as two scans of one page saved twice, belongs to none of them until you delete the
extra ones and run `link` again. A date that one of them has is only marked for checking.
If a scan cannot be read, scan links stay uncertain until you fix or remove it and rerun.

`stamps` reads printed dates (`'94 8 28`, `28/08/1994`, `AUG 94`) on your machine,
with OCR models that `descan-fetch-models` downloads once (31 MB). It misses some and
misreads a few, so review shows each reading beside a picture of the print, and offers
both dates when `3 4 '94` could be March or April. Nothing is approved for you.
When the apostrophe of `'01 8 3` isn't read, 2001 is only a guess: the date is offered,
but isn't evidence until you choose it.

`events` finds photos of the same scene, including second scans of one print. In
review, "Similar" shows a photo's look-alikes with their dates; select those taken
together and press "Same event". Undated photos are then offered the event's date.
Photos that only look like the same place are never put in one event for you, and
near-identical ones can still be from different days: check before you approve. Its
88 MB model also comes from `descan-fetch-models`; photos never leave your machine.

`faces` helps follow one person. In review, View a photo and click their face, then
set Person to "Might be them" and confirm or reject the proposals, best first. Each
confirmed face improves the next ones. A child is rarely matched to the adult
directly, so confirm photos from ages in between. Once you have dated 8 of their
photos, undated ones are offered a range of years around the most alike. That is a
rough guess, only useful for ages near those you dated: with only childhood photos
dated, adult ones get childhood years. It is never suggested or applied in bulk. Its
models (56 MB) also come from `descan-fetch-models`. Face data stays in the index
directory; delete that directory to remove it, along with your decisions and the
sidecars `write` saved.

Names such as `Noël 1994`, `été 89`, `28 août 1994` or `1993-96`, in French or English,
are offered as dates too: from the file, else its folders, else the scan it was cut
from. A folder can add the year (`1994/Noël/beach.jpg`). Names are often wrong, so they
are never suggested, approved in bulk or used to date other photos, and one that
disagrees doesn't stop bulk approval of a good camera date. This includes a full date
found only in the filename. Seasons are northern, and the name of the photo folder
itself is ignored.

In review, "Life events…" holds what you know: a move, a trip, a house, or a person's
birth and death (`1931/2004`), each with dates, coordinates, both or neither. Add
photos to one and their dates are narrowed to it: `199X` in a house you left in 1994
becomes `1990/1994`, a reading of `3 4 '94` that doesn't fit drops out, and a date that
contradicts it is flagged. A photo can be in several. Spans over 15 years only rule
dates out. If one person is marked as the one `faces` follows, their life limits every
photo you confirmed them in; to follow someone else, first press "Forget face" on those
photos. With their birth, undated ones are also offered the years they looked that old.
That held the real age for 91% of faces, but on the same test photos it was tuned on, so
expect less. It spans about 10 years for children and often 30 for adults, and is weakest
for teenagers. Nobody else's age is estimated.

Photos are offered a life event when another photo of their event or scan is in it, when
they were taken within 1 km of it, or when their date fits a dated one with coordinates.
That is only an offer.

`scan` reads GPS positions already in photos and sidecars, and camera serial numbers; run
it again on an older index. No map service is used. Places stay in the index unless you use
`write --places`. The report lists each photo's coordinates, so mind who you send it to.

Prints of the same size on scans that follow each other may be one batch of film. When
the nearest dated ones before and after an undated print are within a year of each
other, that period is offered, never suggested. This needs `link`, and scan files named
in the order you scanned them; a gap in their numbers ends a batch. "Same-size prints" on
a card shows its batch.

If a camera's clock was wrong, date one of the first and one of the last photos it
affected. When both are off by the same amount, "Camera clock corrections" offers the
shifted date for that camera's photos in between, never for any before or after. This
needs a serial number in the photos, since two cameras of one model have two clocks. Many
compact cameras and phones write none, so nothing is offered for theirs.

Photos you approved with "Select all" come back to be reviewed if a correction says their
date is wrong. Until you choose:

- they keep it, but it doesn't help to date others;
- `export` and `write` leave it out and list the photos. One already in a sidecar stays;
- the plan marks them, and `descan-rename` leaves them alone.

The same goes for camera dates in an older index, which doesn't say how they were
approved.

In review, select photos (Shift for a run) and set a date or range (`1994`,
`1994-08`, `1993/1996`), use the suggested date, mark it unknown, or place them
after another photo. Decisions save immediately, can be undone while review is
open, and survive renames and rescans. The page is served only to this machine, and
only one review of a folder can be open.

Photos whose date would help others most come first: those that share a confirmed event
or a scene with photos that have no date. Set Order to "By date" to go through them in
time instead.

To decide a whole scan, event or folder at once, press its name on a card, then
"Select all", and click the photos that don't belong to leave them out, on any page.

"Select all" with "Use suggested date" approves only consistent dates: photos already
decided and dates to check are left alone. Go through those page by page.

Review also suggests a tag for each file name, such as
`1994-08-XX__House-in-Laval_seq012__beach.jpg`. It comes from the photo's life event
(the shortest, if several), else from the tag you gave other photos of the same event,
else from its folder without the date (`Noël 1994` gives `Noël`), which may be wrong.
Use it, edit it, or type your own for everything selected. "Select all" with "Use
suggested tag" leaves out tags from folders: approve those page by page. A photo has
one tag, only approved ones reach file names, and renaming a life event later doesn't
change them.

File names travel with the photos you share, so nothing containing the name of a person
in "Life events…" is suggested unless you open review with `--tag-people`. Names you
haven't added there can't be recognised, in a folder name for example.

Then `descan-rename ~/Photos --recursive --timeline <plan.json>` applies the plan to
filenames (dry run first). Photos without a tag get the `--name` word. Approved dates
win over metadata, `seqNNN` follows the placements, and ranges widen to what a name can
hold (`1993/1996` becomes `199X-XX-XX`). Pass the plan on every run: it changes names,
not metadata. Clearing a decision doesn't take its date out of a name; the run lists
dates that have only the name behind them.

`write` saves approved dates in `.xmp` sidecars, which most photo software reads. It
only lists them until you add `--apply`. Existing sidecars keep everything else, such as
darktable edits, and photos without one get `photo.jpg.xmp`. `--places` also saves the
coordinates of a photo's life event if it has none of its own.

- Only a day, month or year is written. Ranges and decades are left out: the format has
  no way to say them.
- `write --undo --apply` puts sidecars back as they were before, and removes those it
  made, even after a rename. One you edited after the last write is left alone, and one
  you edited between two writes goes back to that edit. It lists what it couldn't undo.
  Exact copies of a photo are told apart by their sidecars' modification times, so keep
  those when you move the files to another disk.
- Everything a sidecar held before each write is kept in the index directory, so
  deleting that directory also ends the way back. `write --originals DIR` copies it all
  to an empty folder.
- After renaming, run `scan` first, so that `write` knows the new names.
- Just before each change it checks that the photo is still the file that was scanned, and
  the sidecar still that photo's and as it was read. If not, it leaves the sidecar alone,
  says why, and exits with an error.
- If you change a decision to a range or unknown, or clear it, the next `write` takes the
  date out again, unless you edited the sidecar since: then it is listed. Coordinates
  already written aren't updated.
- If you trim or replace a photo that has a written date, run `scan`: the date still
  isn't taken for evidence, and is listed until you decide the new picture's.
- XML comments in a sidecar are dropped. Undo brings them back.
- Close darktable first. It only notices changed sidecars at startup, if "look for
  updated XMP files on startup" is on. It takes `1994` for January 1, 1994, and may
  save that if you edit the photo there. `scan` still won't take it for evidence.
- Try it on a copy first.

## Development

With [uv](https://docs.astral.sh/uv/), which installs the versions in `uv.lock`:

```bash
uv sync --locked --extra dev
source .venv/bin/activate
./scripts/gate.sh            # ruff and mypy (run before pushing)
descan-fetch-models          # optional: without it, OCR tests are skipped
pytest                       # tests
python tests/synthetic.py    # how often review is wrong, on an invented collection
```

Detection is classical CV tuned for light prints on a light lid. Tuning and the
full engineering rationale live in [AGENTS.md](AGENTS.md).

## Credits

Ages come from [face-lens](https://huggingface.co/snakajima/face-lens) by snakajima
(CC BY 4.0), trained on [FairFace](https://github.com/joojs/fairface) (CC BY 4.0).
`descan-fetch-models` downloads it unchanged.

Face detection uses the YuNet model
(`src/descan/assets/face_detection_yunet_2023mar.onnx`) from
[opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet),
MIT licensed, copyright Shiqi Yu (full text in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

`stamps` downloads the PP-OCRv6 models from
[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), converted by
[RapidOCR](https://github.com/RapidAI/RapidOCR), Apache 2.0 licensed.
`events` downloads [DINOv2](https://github.com/facebookresearch/dinov2) small
([ONNX version](https://huggingface.co/Xenova/dinov2-small)), Apache 2.0. `faces`
downloads [SFace](https://huggingface.co/opencv/face_recognition_sface), Apache 2.0.

## Use at your own risk

Vibe coded, tuned against one person's scans, provided as-is (see
[LICENSE](LICENSE)). It can crop wrong, miss photos, or mis-orient them. Keep
your originals and review output before deleting anything. Input scans are never
modified, but `descan-crop --replace`, `descan-trim` and `descan-turn` overwrite or delete
*crops* on purpose.
