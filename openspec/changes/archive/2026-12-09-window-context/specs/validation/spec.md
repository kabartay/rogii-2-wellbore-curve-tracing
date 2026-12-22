## ADDED Requirements

### Requirement: Context screen of the per-window cut
`scripts/analysis/window_context.py` SHALL score per-window cuts of a union run's selection with D34's part features, with evidence and density features added, and with stacked neighbour-window chances added; stacked chances SHALL be out of fold by well at both stages; and SHALL store the chosen variant's per-well scores for `compare`.

#### Scenario: D34 reproduced
- **WHEN** the script runs with D33's thresholds and overlap and D34's features only
- **THEN** its b12 score at a cut of 0.50 equals D34's 0.8044

#### Scenario: Nested stacking
- **WHEN** the second stage scores the parts of an outer test fold
- **THEN** neither stage was trained on a part of that fold's wells
