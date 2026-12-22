## ADDED Requirements

### Requirement: Wrong-keep diagnosis
`scripts/analysis/wrong_keeps.py` SHALL, for a union run and the pipeline's threshold and overlap, count the kept curves the metric pairs in no window, break them down by source, scan kind, chance, length, twin cover and scored windows, and report how the gain of removing them spreads over wells.

#### Scenario: Counts match the oracle run
- **WHEN** the script runs with the setting `oracle_select.py` used
- **THEN** its kept and wrong-keep counts equal that script's
