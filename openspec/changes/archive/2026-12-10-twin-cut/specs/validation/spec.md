## ADDED Requirements

### Requirement: Shared-stretch cut screen
`scripts/analysis/twin_cut.py` SHALL rebuild the adopted selection's output as per-window pieces with their chances, SHALL cut from each piece the stretches it shares with a likelier piece of the same window, and SHALL store the setting chosen on the wells outside val60 for `compare`.

#### Scenario: No shared stretch
- **WHEN** no two pieces of a window run within the tolerance for the minimum run
- **THEN** the pieces are scored unchanged
