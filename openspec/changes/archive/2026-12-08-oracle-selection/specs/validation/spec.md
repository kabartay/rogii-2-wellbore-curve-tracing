## ADDED Requirements

### Requirement: Oracle selection headroom
`scripts/analysis/oracle_select.py` SHALL rescore a union run's candidates under the pipeline's own selection, the same selection with its wrong drops undone, with its wrong keeps undone, and under two oracles built from the metric's per-window pairing of each curve, and SHALL store each as a run that `compare` reads.

#### Scenario: Pipeline selection reproduced
- **WHEN** the script runs with the threshold and overlap the pipeline chose for the run
- **THEN** its `pipe` scores equal the stored twin-suppression run's scores
