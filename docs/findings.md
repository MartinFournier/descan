# Findings & rejected approaches

The "why" behind `descan`'s detection, kept out of `AGENTS.md`. AGENTS has the
current design; this is history and dead ends.

## Iteration history

- **v1 (original, ChatGPT-generated):** background-colour subtraction. On white
  prints against a near-white lid the colour difference is ~zero, so it detected
  almost nothing (31 photos across 84 scans; 53 scans returned nothing).
- **v2:** foreground from Canny edges + interior gradient, dilate/close/open,
  then `minAreaRect` + perspective warp. On irregular/partial components
  `minAreaRect` produced skewed diamonds over sub-regions of one photo (a face,
  a patch of water) → 2–3 rotated slivers per print. Dropped: flatbed prints are
  near axis-aligned, so upright `boundingRect` is correct and simpler.
- **v3 (current):** not-background mask → `fill_holes` → `boundingRect` →
  overlap-merge → expand-to-lid → content-bridge merge. ~220 photos across the
  84 scans.

## fill_holes seed bug

v2 avoided `fill_holes` for fear of welding pages. The real welds came from (a)
an over-aggressive `MORPH_CLOSE` ringing the whole page before filling, and (b)
flooding from `(0,0)` when a photo touches that corner. Fix: pad a background
frame and seed the flood there. Inter-photo gaps run to the border, so the flood
reaches them and they stay open.

## Why expand + content-merge are separate from the mask

The mask separates and counts photos well but hugs content, clipping white
borders and pale regions (it cut pale-walled interior shots and bright-sky beach
shots in half). `expand_boxes_to_lid` recovers the true extent using whiteness
only as a *stop* signal: it stops at the white gap, so it can never merge.

Using flatness as a *positive* foreground signal instead welds everything,
because lid banding reads as texture (tried it: whole scan → 1 box).

`merge_content_bridged_boxes` is deliberately strict (union `mean(is_lid) <
0.10`). It fires on clearly dark over-splits (a dark indoor shot split by a pale
wall) but abstains when a photo has large bright regions that mimic a gap (a
big-sky shot stays split), and never welds pale/faded prints (welding faded sepia
prints to one box lost photos). Bias to abstain: losing a photo is worse than an
over-split, which is just an extra file to discard.

The 0.10 alone welded separate borderless prints up to 15 mm apart: the gap was under a
tenth of the pair. So bare lid all the way between two boxes now keeps them apart. "Bare"
is within 6 L of the lid; at 12, pale walls pass too. On invented scans prints stay apart
from 3 mm (5 mm at 1° skew each way), and walls 6 L or more below the lid are rejoined as
before. A band whiter than that leaves two crops. Not tried on real scans.

## Blank scan

Only tried on invented scans. Prints found, of 24 per case:

| Fault | Without `--blank` | With |
|---|---|---|
| Tinted lid | 0 | 24 |
| Strong uneven light | 8 | 24 |
| Marks on the glass | 24, and 6 false ones | 24, none false |

- `even_out` compares each pixel with the bed within two pixels of it. With the same pixel
  only, the outline of a mark was left, and `fill_holes` made a photo of it.
- The detection thresholds are the same with a blank. Lower ones may find paler prints,
  but need real scans.
- `find_leftovers` averages over 9 px, then flags 3 L or 4 chroma off the lid. It caught
  flat prints 5 to 12 L off, which the detection misses, but not 3 to 4 L. Light that
  drifts 4% across the bed after the blank gives false warnings; 2% didn't.

## Crops worth a second look

The limits in `check.py` are guesses from common print sizes: 6% for "the same size", 1.9
times as long as wide for "narrow" (10 x 18 cm is 1.8). 13 x 18 is exactly twice 9 x 13,
so a size is only suspect if its half is far more common. Prints laid against the edge are
normal, so if over a quarter of the crops reach one, they are only counted.

## Dead code removed in the rewrite

`sample_background_colour`, `contour_to_quad`, `points_are_reasonable`,
`polygon_iou`, and the `--background-threshold` flag / `background_threshold`
param (a leftover of the v1 colour-subtraction mask).
