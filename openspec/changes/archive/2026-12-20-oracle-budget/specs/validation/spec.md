## ADDED Requirements

### Requirement: Loss budget of the recall oracle
`scripts/analysis/oracle_budget.py` SHALL split one minus the recall oracle's score per scored window into shape, spurious and missed terms that sum to it exactly, SHALL classify every missed annotated curve as untraced, fragmented or other against the whole candidate pool, and SHALL average the terms as the metric averages its windows and wells.

#### Scenario: Budget matches the metric
- **WHEN** the script runs on a union run
- **THEN** the per-well score it computes equals the metric's score of the same prediction
