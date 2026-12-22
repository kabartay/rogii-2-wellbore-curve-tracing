## ADDED Requirements

### Requirement: Joint cut and addition re-tune
`scripts/analysis/joint_tune.py` SHALL rescore every pair of per-window cut threshold and addition threshold, with the dropped parts' rival features recomputed against each cut's output and the addition chance out of fold by well, SHALL choose the pair on the wells outside val60 and SHALL store its per-well scores for `compare`.

#### Scenario: Adopted thresholds
- **WHEN** the pair is cut 0.50 and addition 0.40
- **THEN** the b12 score equals D38's
