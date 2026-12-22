## Why

D33 keeps or drops whole curves. The metric scores each 1,600-row window on its own (a well is the mean of its
windows with an annotated curve), and D32 found the cost of a wrong keep concentrated in a few windows. A selection
that keeps a curve only in the windows where it is likely paired could remove those costs without losing the curve's
good windows (IDEAS K2b).

## What Changes

- `Curve.within_windows`: a curve cut down to a set of depth windows (split at the boundaries, parts in kept windows
  unchanged).
- `spurious.curve_window_labels`: per curve, the window index and pairing of every scored window it enters
  (`curve_windows` now derives its counts from it; same output).
- `scripts/analysis/window_oracle.py`: on D33's selection, the oracle that removes never-paired curves against the
  oracle that cuts every curve to its paired windows. Decides whether a per-window classifier is worth building.
- If the window oracle is clearly above the curve oracle: a per-window classifier (features of a curve's part in a
  window plus the curve's own chance), out of fold on b12, then a cut at a chosen threshold; D5 against D33.

## Non-goals

New candidates; a change to the network.

## Falsified by

The window oracle is no better than the curve oracle, or the per-window classifier does not beat D33 by D5.

## Cost

Local CPU only: the oracle about 1 h; a per-window classifier about a day.
