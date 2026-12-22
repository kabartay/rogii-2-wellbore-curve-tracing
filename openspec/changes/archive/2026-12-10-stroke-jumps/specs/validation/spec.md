## ADDED Requirements

### Requirement: Far-offset diagnosis of the recall oracle
`scripts/analysis/stroke_jumps.py` SHALL report, over the recall oracle's pairs, the predicted curves' far-offset points by run length and by whether they lie on another annotated curve, and the share of the annotated curves' far-offset points that another candidate of the pool covers.

#### Scenario: Pair without far offsets
- **WHEN** every point of a pair lies within 8 px of its partner or at a depth the partner does not trace
- **THEN** the pair adds only to the point totals
