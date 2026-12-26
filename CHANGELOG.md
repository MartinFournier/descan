# Changelog

Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this
project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `descan-rename`: HEIC/HEIF support.
- `descan-split --blank FILE`: calibrate detection with a scan of the empty bed, and report
  anything on the bed that no crop contains.
- `descan-trim --blank FILE`: trims margins of a lid that isn't white.
- `descan-split` lists the crops most worth a second look.
- `descan-turn`: turn sideways crops, with suggestions from faces and printed dates.
  Leaves photos with a sidecar or a timeline decision alone.
- `descan-timeline build`: run every step, then open the review.
- `descan-timeline scan`: read-only, resumable index of date evidence and
  thumbnails. Adds the `pillow-heif` dependency.
- `descan-timeline report`: HTML contact sheets grouped by how far each date can
  be trusted.
- `descan-timeline link`: find which scan each crop was cut from.
- `descan-timeline stamps`: read dates printed on photos (OCR). If the year is a guess,
  the date is only offered.
- `descan-fetch-models`: download the models that are too large to ship.
- `descan-timeline events`: find photos of the same scene and date them together.
- `descan-timeline faces`: follow one person and narrow undated photos to a few years.
- `descan-timeline review` and `export`: decide dates, ranges and placements in a
  local browser page and save them as a plan file.
- `descan-timeline review`: suggests corrections for cameras with a wrong clock. Dates
  approved with "Select all", or in an index that doesn't say how, come back for review
  if one contradicts them. Meanwhile `export` and `write` leave them out, and
  `descan-rename` skips the photos.
- `descan-timeline review` and `report`: offer dates found in file and folder names
  (`Noël 1994`, `été 89`).
- `descan-timeline review`: life events, people and places, which narrow the dates of
  the photos added to them. `scan` now reads GPS positions.
- `descan-timeline review`: starts with the photos whose date would help others most.
- `descan-timeline review`: decide a scan, event or folder at once, with exceptions.
- `descan-timeline write`: save approved dates, and places if asked, in `.xmp`
  sidecars. Lists them first, and can be undone.
- `descan-timeline review`: offers dates between same-size prints scanned together.
- `descan-timeline review`: offers years from the apparent age of the person you follow,
  once their birth is known. `descan-fetch-models faces` has one more model to download.
- `descan-timeline review`: suggests a tag for each file name, from life events, events
  and folders. People's names only with `--tag-people`.
- `descan-rename --timeline PLAN`: use the plan's dates, placements and tags.

### Changed

- `descan-split`, `descan-crop` and `descan-trim` keep the scan's colour profile and
  resolution (DPI) in each crop.
- `descan-rename`: undated files get `XXXX-XX-XX` (sorts last) instead of
  `0000-00-00`; existing `0000-00-00` prefixes migrate on the next `--apply`.
- `descan-rename`: numbers are written `seqNNN`, not `pNNN` (which `descan-split`
  uses for crops); older prefixes convert on the next `--apply`.
- `descan-rename`: `seqNNN` widens past 999 photos so names sort in order.
- `descan-rename`: `--fallback-date` accepts partial dates (`1994-XX-XX`).

### Fixed

- `descan-rename`: year- or month-only metadata no longer gets an invented day.
- `descan-rename`: `--fallback-date` now applies to files previously renamed
  with a placeholder date.
- `descan-rename`: dates known only from the filename are reported as unverified.
- `descan-rename`: large folders no longer fail with "Argument list too long".
- `descan-rename` could overwrite photos or darktable edits: when run again after an
  interruption, or when a deleted photo's sidecar was left behind. It now never
  overwrites a file, undoes a failed run, and refuses to start after an interrupted
  one until `--recover` has put the files back.
  Drives that can't guarantee this, such as most NFS shares, are refused.
- `descan-rename` moves a photo and all its sidecars together, including darktable
  duplicates (`photo_01.jpg.xmp`), and leaves both files alone when it can't tell
  which one a sidecar belongs to.
- `descan-rename` uses the photo's own capture date when its sidecar has none, stops
  if exiftool is missing, and skips symbolic links.
- `descan-rename` refuses to run twice at once on the same files, and finds sidecars
  whose name differs only in case or accent encoding.
- `descan-split` joined separate dark prints up to 15 mm apart into one crop.
- `descan-split` lost the photos of one of two scans with the same name, such as
  `box1/scan001.png` and `box2/scan001.png`. It now refuses to start. It also refuses a
  scan if the output folder has crops of another one of that name, or that it can't
  recognise, even with `--overwrite`.
- `descan-split` and `descan-crop` no longer write a crop under a name that already has a
  sidecar.
- `descan-crop --replace` deleted crops of other photos whose name began the same
  (`beach_party_p01.png` when splitting `beach.png`), or that came from another file of
  the same name. It now keeps every crop and numbers new ones after them. `--overwrite`
  refuses files of the same name in several folders, and can't be used with `--replace`.
- `descan-crop` exits with an error if an image failed.
- `descan-trim` could lose a crop if saving it failed, on a full disk for example. Crops
  are now saved to a new file first.
- `descan-trim` overwrote a flagged crop in `to-split/` with another of the same name.
  The second now stays where it is.
- `descan-trim` wrote PNG data into JPEG and other files, losing their metadata. It now
  only takes PNGs, which is what `descan-split` and `descan-crop` write.
- `descan-crop` skipped boxes drawn on a scan with `[` in its name if it had crops.

## [0.1.0] - 2026-07-28

Initial release.

### Added

- `descan-split`: detect and split each flatbed scan into one whole,
  auto-oriented PNG per photo (YuNet face orientation).
- `descan-trim`: review/apply auto-trim of leftover white scanner-lid margins.
- `descan-crop`: GUI to hand-draw crop boxes for missed or mis-split photos,
  with an in-place `--replace` re-split mode.
- `descan-rename`: date-prefixed, capture-date-ordered renaming from `.xmp`/EXIF
  via exiftool; idempotent and renumber-safe.
- `descan-montage`: tile a directory of images into one labelled grid.
- Unified `descan <command>` dispatcher and `descan --version`.
- Packaging, ruff lint/format gate, pytest suite, and CI.

[Unreleased]: https://github.com/MartinFournier/descan/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/MartinFournier/descan/releases/tag/v0.1.0
