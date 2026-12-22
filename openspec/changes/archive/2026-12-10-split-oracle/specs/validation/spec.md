## ADDED Requirements

### Requirement: Split-pool recall oracle
`scripts/analysis/split_oracle.py` SHALL add to the cached candidate pool every candidate's pieces split at its shared stretches, SHALL rebuild the window-level recall oracle on that pool and SHALL store its per-well scores for `compare`.

#### Scenario: No shared stretch
- **WHEN** no candidate of a well shares a stretch with another
- **THEN** the well's pool and oracle are unchanged
