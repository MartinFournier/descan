# Changelog

Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this
project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed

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
