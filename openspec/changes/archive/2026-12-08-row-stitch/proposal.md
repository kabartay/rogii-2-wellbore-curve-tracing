## Why

RowNet curves are stitched across 1,024-row crops: a track joins the next crop's track when their median x distance
over the shared rows is at most `max_dx` (6 native px, never screened). A refused join splits a curve into two
fragments the metric may leave unpaired (IDEAS R3).

## What Changes

- `scripts/analysis/stitch_diagnose.py`: counts the track ends that reach a crop boundary, those joined, and why the
  others are not (no counterpart with enough shared rows; best counterpart within `max_dx` but taken by the
  one-to-one assignment; best counterpart's distance band).
- A screen of `decode-rows --max-dx` (an existing option) unfiltered, then the best value through the D24 pipeline.

## Non-goals

Changing the join rule itself (min_shared, the assignment); joining across more than one crop.

## Falsified by

No `max_dx` through the D24 pipeline beats D24 (b12 0.7847) by the D5 rule.

## Cost

Local CPU only: the diagnosis 12 s, an unfiltered decode a few minutes, the D24 pipeline about 1.5 h.
