## Why

D39's `other` term (0.0210 of the recall oracle's loss): annotated curves a single candidate recalls at least half of,
yet left unpaired. D42 showed that where two output curves overlap, two annotated curves usually overlap too; the
metric pairs one to one, so a stroke shared by two annotated curves may need two predicted copies. Owner,
2026-12-10: diagnose these misses before a fix.

## What Changes

- `scripts/analysis/covered_misses.py`: on the cached oracle prediction, each covered miss is `taken` (a candidate
  pairs with it at F 0.5 or more, but its stroke is already paired with another annotated curve) or `imprecise` (no
  candidate reaches F 0.5), with the annotated curves' overlap, the best candidate's precision, and the oracle score
  if every taken curve got a duplicate.

## Non-goals

The fix; it gets its own change.

## Falsified by

The script's oracle score differs from D39's 0.8863.

## Cost

Local CPU on the cache, under an hour at 3 workers.
