## ADDED Requirements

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
