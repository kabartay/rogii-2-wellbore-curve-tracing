## ADDED Requirements

### Requirement: Per-window addition screen
`scripts/analysis/window_add.py` SHALL score, out of fold by well, every part of the candidates a union run's selection drops in every depth window, SHALL add the parts at or above a threshold to the per-window cut output, and SHALL store the chosen threshold's per-well scores for `compare`.

#### Scenario: Nothing added
- **WHEN** no part reaches the threshold
- **THEN** the scores equal those of the per-window cut alone
