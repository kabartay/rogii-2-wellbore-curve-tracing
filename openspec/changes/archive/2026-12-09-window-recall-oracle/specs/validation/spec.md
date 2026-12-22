## ADDED Requirements

### Requirement: Window-level recall oracle
`scripts/analysis/window_recall_oracle.py` SHALL label every candidate of a union run per scored window with all candidates present, SHALL rescore every candidate cut to the windows in which it is paired, and SHALL store those per-well scores for `compare`.

#### Scenario: Ceiling of the candidate pool
- **WHEN** the script runs on a union run
- **THEN** it prints the b12 score of every candidate cut to its paired windows and the paired windows of the candidates the selection drops
