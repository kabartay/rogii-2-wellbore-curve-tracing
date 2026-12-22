## ADDED Requirements

### Requirement: Per-row curve model
The per-row model SHALL output, for each of a fixed number of curve slots and each output row of a crop, a distribution over the row's columns and an absent state; its training SHALL match slots to the crop's annotated curves and SHALL NOT penalise slot mass on columns outside the evaluation zone.

#### Scenario: Curve outside the zone
- **WHEN** an unmatched slot puts its mass on a column outside every zone rectangle of that row
- **THEN** its loss on that row is the same as if it predicted absent

### Requirement: Row decoding
Slot tracks SHALL be decoded to curves whose pieces are runs of present rows, and tracks of overlapping crops SHALL be joined when their x positions agree in the overlap.

#### Scenario: Annotation round trip
- **WHEN** annotated curves are encoded as targets and decoded from logits equal to those targets
- **THEN** the decoded curves score at least 0.97 on val60
