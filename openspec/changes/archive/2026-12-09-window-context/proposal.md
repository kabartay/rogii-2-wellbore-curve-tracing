# REJECTED: window-context (DESIGN D35)

## Why

D34's part classifier sees each (kept curve, window) part on its own: the part's extent, its curve's features and
the kept curves in the window. Cutting every kept curve to exactly its paired windows scores 0.8409 on b12 against
D34's 0.8044, so about 0.036 of the cut's ceiling is still open (IDEAS K2c). Three kinds of evidence are unused:
how the same curve does in its other windows, what the networks say along the part itself, and how many candidates
competed for the window before selection.

## What Changes

- `RowCurve` keeps the native rows and presence of its present output rows (decoded curves unchanged).
- `wct.tracing.window_features`: context features per part. (b) Evidence: mean and 10th-percentile mask-network
  probability along the part, mean RowNet presence over the part's present rows and their share of its rows (NaN
  for mask curves). (c) Density: union candidates with a part in the window, their summed chance, candidates
  within 16 px of the part's mean x and the best chance among them. (a) Stacking: the first-stage chances of the
  same curve's previous and next windows, the curve's min, mean and max part chance and its number of parts.
- `scripts/analysis/window_context.py`: screens D34's features, +(b)(c), and +(b)(c)+(a). Stacking is nested: per
  outer GroupKFold(5) fold by well, the second stage is trained on first-stage out-of-fold chances of the training
  wells (inner GroupKFold(5)) and applied to first-stage chances from a model trained on all training wells, as
  `select-submit` would apply it. Threshold chosen outside val60; D5 against `union_ft_dx16__b12__wc_t050`.
- If adopted: `WindowCut` gets the well's candidates; `BoostedWindowCut` computes the context features (probability
  source and RowNet tracks injected) and applies the stages; `select-submit` builds it; tests.

## Non-goals

New candidates; changes to the curve classifier, the thresholds or twin suppression of D33.

## Falsified by

No variant beats D34 on b12 with a paired bootstrap 95% CI above zero.

## Cost

Local CPU only: features about 1 h at 3 workers, each rescoring pass minutes; a day including the port if adopted.
