## ADDED Requirements

### Requirement: Window-level selection oracle
`scripts/analysis/window_oracle.py` SHALL rescore a selection of a union run three ways: as it is, without its curves that the metric pairs in no window, and with every curve cut down to the depth windows in which the metric pairs it; and SHALL store each for `compare`.

#### Scenario: Selection reproduced
- **WHEN** the script runs with D33's thresholds and overlap
- **THEN** its `kept` scores equal D33's stored per-well scores

### Requirement: Curves cut to depth windows
`Curve.within_windows` SHALL return the parts of a curve inside the given 1,600-row windows, splitting segments at window boundaries with interpolated points so that the parts inside kept windows are unchanged, and SHALL return nothing when no part is left.

#### Scenario: Middle window kept
- **WHEN** a straight curve across three windows is cut to the middle window
- **THEN** the result runs from the first boundary to the second, with x interpolated at both
