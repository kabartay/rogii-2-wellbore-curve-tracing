## Why

D37: every union candidate cut to its paired windows scores 0.8863 on b12, against 0.8409 when only D33's kept
curves are cut and 0.8044 for D34. Of the candidates D33 drops, 3,601 are paired in some window (13,563 paired
against 74,903 unpaired windows). Adding the right parts of dropped candidates per window is the largest open
headroom (IDEAS K3).

## What Changes

- `wct.tracing.window_features.rival_features`: a candidate part against the selection's output parts in the same
  window: their number and summed chance, the nearest one's x distance and chance, and the share of the part lying
  within 8 px of an output part (a twin of something already kept).
- `scripts/analysis/window_add.py`: on D34's out-of-fold output for b12, every dropped candidate's part per window gets
  D34's part features, evidence, density and rival features, and a label from the metric's pairing with D34's output
  and all dropped candidates present. An addition classifier, out of fold by well (GroupKFold(5)); parts at or above a
  threshold chosen outside val60 are added to D34's output; D5 against `union_ft_dx16__b12__wc_t050`.
- If adopted: a `WindowAdd` step after `WindowCut` in `SelectJob`, its adapter and `select-submit` options; tests.

## Non-goals

New candidates; changes to D33's selection or D34's cut.

## Falsified by

No threshold beats D34 on b12 with a paired bootstrap 95% CI above zero.

## Cost

Local CPU only: labels and features about 1 h at 3 workers, each rescoring pass about 4 min; a day including the
port if adopted.
