## ADDED Requirements

### Requirement: Covered-miss diagnosis of the recall oracle
`scripts/analysis/covered_misses.py` SHALL classify every annotated curve the recall oracle leaves unpaired although one candidate recalls at least half of it as taken or imprecise, and SHALL report the oracle score with a duplicate for every taken curve.

#### Scenario: No covered miss
- **WHEN** every unpaired annotated curve of a window is recalled below one half by every candidate
- **THEN** the window's score with duplicates equals its oracle score
