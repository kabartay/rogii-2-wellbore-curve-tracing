## Why

D38 added dropped candidates' parts at chance 0.40 on top of D34's cut at 0.50, each threshold tuned with the other
fixed. Adding parts back changes what the cut should keep: a lower cut may now cost less, a higher one may let
additions fill its windows. The two thresholds were never tuned together (owner, 2026-12-10: go ahead with the joint
re-tune).

## What Changes

- `scripts/analysis/window_add.py`: D34's cut and the addition of parts move into `D34Cut` and `added_parts`, reused
  by the new script; its output is unchanged.
- `scripts/analysis/joint_tune.py`: for cuts 0.40-0.60 the rival features of the dropped parts are recomputed against
  that cut's output; the addition chance stays out of fold by well (models trained on the cut-0.50 table and
  new-recall labels); every (cut, addition threshold) pair is rescored with per-well memo; the pair is chosen on the
  tune wells and stored for `compare`.

## Non-goals

Retraining D34's or D38's classifiers; new features.

## Falsified by

(0.50, 0.40) does not reproduce D38's b12 0.8134, or (0.50, none) D34's 0.8044.

## Cost

Local CPU: selection about 25 min, then about 30 rescorings, fewer with the memo; 1-2 h at 3 workers.
