## ADDED Requirements

### Requirement: Per-source threshold screen
`scripts/analysis/source_thresholds.py` SHALL select a union run's curves with one chance threshold for RowNet curves and another for mask curves, followed by the pipeline's twin suppression, SHALL rescore every threshold pair with the official metric, and SHALL choose the pair on the b12 wells outside val60.

#### Scenario: Equal thresholds
- **WHEN** both thresholds equal the pipeline's threshold
- **THEN** the kept curves and scores equal the pipeline's
