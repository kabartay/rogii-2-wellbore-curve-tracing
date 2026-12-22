## Why

D38 scores 0.8134 on b12 (public 0.7780); the public leaderboard's top is above 0.90. D37's recall oracle (every
union candidate cut to its paired windows) reaches 0.8863 on b12, about 0.84-0.85 public: even a perfect selection
from the current candidates stays below 0.87. The rest is lost in the candidates themselves. Before spending GPU hours
on a new tracing network (owner, 2026-12-10: check first, then GPU), the oracle's loss has to be split into what a
better tracer can win back and what it cannot.

## What Changes

- `scripts/analysis/oracle_budget.py`: on the recall oracle's prediction, per scored window, the metric's terms
  (pairs, summed F, missed, spurious) and each missed annotated curve's cause against the whole candidate pool:
  `untraced` (under half its points within 4 px of any candidate point), `fragmented` (covered, but no single
  candidate recalls half of it), `other` (one candidate recalls it, yet the oracle leaves it unpaired). The loss
  1 - score splits exactly into shape `(pairs - sum F) / D`, `0.5 missed / D` per cause and `0.5 spurious / D`, with
  `D = pairs + 0.5 missed + 0.5 spurious`, averaged as the metric averages (windows, then wells).

## Non-goals

Any change to the pipeline; a new tracer.

## Falsified by

The per-well score the script computes differs from the metric's stored score for the oracle run
(`union_ft_dx16__b12__wr_all_cut`) by more than 1e-6 on any well.

## Cost

Local CPU only: the oracle labels about 20 min at 3 workers, the budget a few minutes.
