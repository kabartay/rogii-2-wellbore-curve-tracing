# validation Specification

## Purpose
TBD - created by archiving change establish-pipeline. Update Purpose after archive.

## Requirements

### Requirement: Validation sets
Batch 12 SHALL be held out from training. `b12` (every well of batch 12) SHALL be the decision set and `val60` (the host baseline's sample: `DataFrame.sample(60, random_state=0)` of `train_curves_b12.csv`) the screen set.

#### Scenario: Host comparison
- **WHEN** a tracer is run on `val60`
- **THEN** its score is on the same wells as the host's published 0.44

### Requirement: Adoption rule
A tracer or model SHALL be adopted only when the paired bootstrap 95% interval of its per-well delta against the current best lies above zero on `b12`; the outcome SHALL be recorded in `docs/DESIGN.md` either way.

#### Scenario: Screen only
- **WHEN** a change wins on `val60` but its `b12` interval spans zero
- **THEN** it is not adopted

### Requirement: Resumable runs
A run SHALL record its settings and each traced well as it finishes; re-running resumes without tracing a well twice, and a run started with different settings SHALL be refused with `RunConflictError`.

#### Scenario: Interrupted run
- **WHEN** a run is stopped after 30 of 60 wells and started again
- **THEN** only the remaining 30 wells are traced

### Requirement: Test-weighted comparison
A comparison of two runs SHALL also report the paired difference with every validation well weighted so that the validation set has the test set's mix of scan kinds.

#### Scenario: Different mixes
- **WHEN** palette scans are 6% of b12 and 18% of test
- **THEN** a b12 palette well weighs about three times an average well in the weighted comparison

### Requirement: Oracle selection headroom
`scripts/analysis/oracle_select.py` SHALL rescore a union run's candidates under the pipeline's own selection, the same selection with its wrong drops undone, with its wrong keeps undone, and under two oracles built from the metric's per-window pairing of each curve, and SHALL store each as a run that `compare` reads.

#### Scenario: Pipeline selection reproduced
- **WHEN** the script runs with the threshold and overlap the pipeline chose for the run
- **THEN** its `pipe` scores equal the stored twin-suppression run's scores

### Requirement: Wrong-keep diagnosis
`scripts/analysis/wrong_keeps.py` SHALL, for a union run and the pipeline's threshold and overlap, count the kept curves the metric pairs in no window, break them down by source, scan kind, chance, length, twin cover and scored windows, and report how the gain of removing them spreads over wells.

#### Scenario: Counts match the oracle run
- **WHEN** the script runs with the setting `oracle_select.py` used
- **THEN** its kept and wrong-keep counts equal that script's

### Requirement: Per-source threshold screen
`scripts/analysis/source_thresholds.py` SHALL select a union run's curves with one chance threshold for RowNet curves and another for mask curves, followed by the pipeline's twin suppression, SHALL rescore every threshold pair with the official metric, and SHALL choose the pair on the b12 wells outside val60.

#### Scenario: Equal thresholds
- **WHEN** both thresholds equal the pipeline's threshold
- **THEN** the kept curves and scores equal the pipeline's

### Requirement: Window-level selection oracle
`scripts/analysis/window_oracle.py` SHALL rescore a selection of a union run three ways: as it is, without its curves that the metric pairs in no window, and with every curve cut down to the depth windows in which the metric pairs it; and SHALL store each for `compare`.

#### Scenario: Selection reproduced
- **WHEN** the script runs with D33's thresholds and overlap
- **THEN** its `kept` scores equal D33's stored per-well scores

### Requirement: Curves cut to depth windows
`Curve.within_windows` SHALL return the parts of a curve inside the given 1,600-row windows, splitting segments at window boundaries with interpolated points so that the parts inside kept windows are unchanged, and SHALL return nothing when no part is left.

#### Scenario: Middle window kept
- **WHEN** a straight curve across three windows is cut to the middle window
- **THEN** the result runs from the first boundary to the second, with x interpolated at both

### Requirement: Window-level recall oracle
`scripts/analysis/window_recall_oracle.py` SHALL label every candidate of a union run per scored window with all candidates present, SHALL rescore every candidate cut to the windows in which it is paired, and SHALL store those per-well scores for `compare`.

#### Scenario: Ceiling of the candidate pool
- **WHEN** the script runs on a union run
- **THEN** it prints the b12 score of every candidate cut to its paired windows and the paired windows of the candidates the selection drops

### Requirement: Per-window addition screen
`scripts/analysis/window_add.py` SHALL score, out of fold by well, every part of the candidates a union run's selection drops in every depth window, SHALL add the parts at or above a threshold to the per-window cut output, and SHALL store the chosen threshold's per-well scores for `compare`.

#### Scenario: Nothing added
- **WHEN** no part reaches the threshold
- **THEN** the scores equal those of the per-window cut alone

### Requirement: Joint cut and addition re-tune
`scripts/analysis/joint_tune.py` SHALL rescore every pair of per-window cut threshold and addition threshold, with the dropped parts' rival features recomputed against each cut's output and the addition chance out of fold by well, SHALL choose the pair on the wells outside val60 and SHALL store its per-well scores for `compare`.

#### Scenario: Adopted thresholds
- **WHEN** the pair is cut 0.50 and addition 0.40
- **THEN** the b12 score equals D38's

### Requirement: Far-offset diagnosis of the recall oracle
`scripts/analysis/stroke_jumps.py` SHALL report, over the recall oracle's pairs, the predicted curves' far-offset points by run length and by whether they lie on another annotated curve, and the share of the annotated curves' far-offset points that another candidate of the pool covers.

#### Scenario: Pair without far offsets
- **WHEN** every point of a pair lies within 8 px of its partner or at a depth the partner does not trace
- **THEN** the pair adds only to the point totals

### Requirement: Shared-stretch cut screen
`scripts/analysis/twin_cut.py` SHALL rebuild the adopted selection's output as per-window pieces with their chances, SHALL cut from each piece the stretches it shares with a likelier piece of the same window, and SHALL store the setting chosen on the wells outside val60 for `compare`.

#### Scenario: No shared stretch
- **WHEN** no two pieces of a window run within the tolerance for the minimum run
- **THEN** the pieces are scored unchanged

### Requirement: Covered-miss diagnosis of the recall oracle
`scripts/analysis/covered_misses.py` SHALL classify every annotated curve the recall oracle leaves unpaired although one candidate recalls at least half of it as taken or imprecise, and SHALL report the oracle score with a duplicate for every taken curve.

#### Scenario: No covered miss
- **WHEN** every unpaired annotated curve of a window is recalled below one half by every candidate
- **THEN** the window's score with duplicates equals its oracle score

### Requirement: Split-pool recall oracle
`scripts/analysis/split_oracle.py` SHALL add to the cached candidate pool every candidate's pieces split at its shared stretches, SHALL rebuild the window-level recall oracle on that pool and SHALL store its per-well scores for `compare`.

#### Scenario: No shared stretch
- **WHEN** no candidate of a well shares a stretch with another
- **THEN** the well's pool and oracle are unchanged

### Requirement: Loss budget of the recall oracle
`scripts/analysis/oracle_budget.py` SHALL split one minus the recall oracle's score per scored window into shape, spurious and missed terms that sum to it exactly, SHALL classify every missed annotated curve as untraced, fragmented or other against the whole candidate pool, and SHALL average the terms as the metric averages its windows and wells.

#### Scenario: Budget matches the metric
- **WHEN** the script runs on a union run
- **THEN** the per-well score it computes equals the metric's score of the same prediction
