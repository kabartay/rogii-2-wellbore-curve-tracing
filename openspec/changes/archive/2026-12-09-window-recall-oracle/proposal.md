## Why

D34 cuts kept curves per window; its oracle (every kept curve cut to its paired windows) is 0.8409 on b12 and D35
found no feature of the kept parts that closes the gap. The other side of the selection is untested at window level:
dropped candidates that the metric would pair in some windows. If perfect per-window selection over every union
candidate is well above 0.8409, the next step is a per-window addition of dropped candidates; if not, the candidate
pool is the limit and the next gains need new candidates (IDEAS K3).

## What Changes

- `scripts/analysis/window_recall_oracle.py`: labels every union candidate per window with all candidates present
  (`spurious.curve_window_labels`) and rescores every candidate cut to its paired windows (`all_cut`); counts the
  paired windows of candidates D33 drops; stores the scores for `compare` against `union_ft_dx16__b12__wo_cut`.

## Non-goals

A classifier; new candidates.

## Falsified by

`all_cut` is no better than the kept-curve cut oracle (0.8409): the dropped candidates hold no recall worth adding.

## Cost

Local CPU only, about 1-2 h at 3 workers.
