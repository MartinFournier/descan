# AGENTS.md

Working notes for `descan`. Read before touching detection or orientation.
History and rejected approaches live in [docs/findings.md](docs/findings.md).

## Before pushing

Run `./scripts/gate.sh` (ruff format check + lint, mypy); it must pass. Skip only for
docs-only changes (`*.md`). CI runs the same checks, and the tests.

## Conventions

- Commit messages: terse, no `Co-Authored-By` trailer.
- Keep all docs (README, AGENTS, docstrings) concise and terse.

## Layout

Installable package `descan` under `src/descan/` (`uv sync --locked --extra dev`).
The YuNet model is package data at `src/descan/assets/`.

Core split into small modules (the split pipeline is `imageio` -> `detect` ->
`orient`, orchestrated by `ingest`):

- `imageio.py` — read/write/resize, `find_input_files`, `output_path_for`. `write_png`
  swaps files in; `sidecar_claims` says if an `.xmp` belongs to an output name.
- `detect.py` — mask + boxes: `build_detection_mask`, `find_photo_detections`,
  the box merges, `expand_boxes_to_lid`, `crop_bounding_box`, `make_debug_image`.
  With a blank scan: `even_out`, `find_leftovers`.
- `blank.py` — reads and checks the blank scan (`--blank` of split and trim).
- `orient.py` — YuNet: `load_face_detector`, `auto_orient_photo`.
- `check.py` — picks odd crops by size and position, for a list only.
- `ingest.py` — the `descan-split` CLI (`parse_arguments`, `process_scan`, `main`).
  `cut_from` checks by exact pixels that an existing crop is of the same print.

`cli.py` is the unified `descan <command>` dispatcher (and `--version`).
`[project.scripts]` also maps each module's `main()` to a direct command:

- `descan-split` = `ingest.py` — auto detect + split + orient (the core; the
  notes below are it).
- `descan-trim` = `autocrop_review.py` — GUI, trim lid margins.
- `descan-crop` = `manualcrop.py` — GUI, draw boxes for missed/mis-split photos.
- `descan-turn` = `turn_photos.py` — GUI, turn sideways crops. Faces, then printed dates
  suggest a turn; nothing is saved unseen. Changes the photo id, so never after dating.
- `descan-rename` = `rename_photos.py` — dated renaming from `.xmp`/EXIF.
  Every move goes through `safe_rename.py`: never overwrite, and keep a record so
  an interrupted run can be undone. Never call `Path.rename` on photos: it overwrites;
  `rename_new` can't.
- `descan-montage` = `montage.py` — tile a directory of images into one grid.
- `descan-timeline` = `timeline.py` — date a collection. `dates.py` (partial
  dates), `identity.py` (photo ids), `timeline_index.py` (SQLite schema),
  `timeline_scan.py` (evidence), `timeline_evidence.py` (trust rules),
  `timeline_link.py` (crop to scan, by exact pixels),
  `stamps.py` + `timeline_stamps.py` (printed-date OCR),
  `models.py` (`descan-fetch-models`; large networks are never committed),
  `timeline_events.py` (same scene, events), `timeline_faces.py` (one person's faces),
  `timeline_clock.py` (camera clock corrections),
  `timeline_names.py` (dates in file and folder names: offered, never trusted),
  `timeline_batches.py` (same-size prints on consecutive scans: offered, untuned),
  `timeline_ages.py` (apparent age of the followed person only: offered),
  `timeline_life.py` (life events, people, places: what the reviewer says, so they
  limit dates instead of guessing them),
  `timeline_tags.py` (suggested file name tags; only approved ones reach a plan),
  `timeline_report.py` (HTML),
  `timeline_plan.py` (decisions, plan file), `timeline_review.py` (local server),
  `timeline_write.py` (approved dates into sidecars, on request).
  Nothing may write to photos; only `timeline_write.py` may write sidecars, adding what
  they held to the index first. Those rows are never deleted: they are the only way back.
  Dates it wrote are never evidence (`written_values`).
- `exiftool.py` — the only way to call exiftool: file names can't become options. It
  edits copies of sidecars and refuses an edit that changes anything else.

## Environment gotchas

- Python 3.14, venv at `.venv/`.
- After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock` too:
  CI installs with `--locked` and fails if they differ.
- `opencv-python` 5.x: `cv2.CascadeClassifier` is **gone** (`cv2/data/` ships no
  Haar XMLs). Orientation uses `cv2.FaceDetectorYN` (YuNet), model vendored at
  `assets/face_detection_yunet_2023mar.onnx`. Loading prints a harmless
  `setPreferableTarget ... not supported` warning.

## The data

Loose white-bordered prints on a near-white scanner lid (corner LAB L≈243):
scattered, various sizes, slight skew (not a grid). Scans can carry faint
horizontal banding; adjacent prints are separated only by thin white gaps.

## Detection (`build_detection_mask` + `find_photo_detections`)

With `--blank`, `even_out` first divides the working image by the scan of the empty bed.
Never apply that to crops: `link` needs the scan's exact pixels.

Separate first, then recover extent:

1. `bilateralFilter` (suppresses banding).
2. Foreground = not-background: `(background_L - L) > 12` OR `chroma > 10`;
   `background_L` = median lightness of the 3px border.
3. `MORPH_CLOSE` (~1%), then `fill_holes` (flood bg from a **padded** frame — the
   seed must be background) to solidify each photo, pale interior included.
4. `MORPH_OPEN` (~1.2%) to sever thin links between prints.
5. `connectedComponentsWithStats` → axis-aligned `boundingRect` per component
   (never `minAreaRect`).
6. Accept: `min_area < area_frac < 0.94`, `aspect < 6.5`.
7. `merge_overlapping_boxes`: union pairs overlapping >0.12 of the smaller.
8. `expand_boxes_to_lid`: grow each box outward until the strip beyond is mostly
   white lid (`is_lid = L>p92-12 & chroma<7`, >80%), a neighbour, or the edge.
   Recovers clipped borders/sky; stops at the gap so it can't merge.
9. `merge_content_bridged_boxes`: rejoin adjacent boxes only if the whole union
   is almost all non-lid (`mean(is_lid) < 0.10`) and no bare lid (within 6 L of the
   scan's border) leads all the way between them. Strict, biased to abstain —
   losing a photo is worse than an over-split.

Output is not cropped/deskewed: `crop_bounding_box` returns `image[y0:y1, x0:x1]`
padded by `--margin`. Orientation runs afterward per split.

With `--blank`, `find_leftovers` then warns of what differs from the bed outside every
box. It is far more sensitive than the detection: use it to warn, never to cut.

## Do NOT

- Use `minAreaRect` (rotated slivers) or `RETR_EXTERNAL` contours (swallow the
  page when foreground bridges). Use connected components + `boundingRect`.
- `fill_holes` from `(0,0)` without a padded background frame, or after a large
  `MORPH_CLOSE` that rings the page — both weld the whole scan.
- Use flatness as a positive foreground signal — banding reads as texture and
  welds everything.
- Push detection resolution up; `--processing-size 1200` is tuned (absolute
  L/chroma thresholds calibrated there).

## Orientation

YuNet on all 4 rotations; best score (face count + area + confidence) wins only
if clearly better than the rest. `score_threshold=0.9` (lower hallucinates faces
in texture and flips wrongly).

## Verifying

`tests/test_pipeline.py` runs every command in turn on invented scans. It needs the
`stamps` models, and doesn't cover faces or events.

Visual. `descan-split <scans> <out> --dry-run --debug`, then `descan-montage
<out>/debug` to tile the `*_detections.png` overlays into one grid and look —
faster than logs. Log sanity: max `faces=` small; spread of `orientation +N`.

Timeline rules: run `python tests/synthetic.py` before and after a change. Its photos
have known dates and made-up faults, so it shows what got better or worse, not how
good review is on real photos. It doesn't cover OCR, picture matching or faces.

## Known gaps

- A camera date approved on screen counts as proof that the clock was right, even if
  nobody could tell. Those approved with "Select all" don't (`Decision.bulk`), nor do
  older ones that agree with the camera (`bulk` is None: nobody knows how).
- Two genuinely touching prints can merge into one box.
- Very light / low-detail prints under-detect; lower `--min-area`. `--blank` doesn't cut
  nearly white ones either, but reports those about 5 L or more off the lid.
- `--blank`, the lid gap rule and `check.py` were only tried on invented scans.
- Not 100%; expect a small manual pass.
