## ADDED Requirements

### Requirement: Reference tracer
The reference tracer SHALL be `component_paths`: one curve per skeleton component (as `baseline`), linked across vertical gaps as `baseline` links, with the component's chains joined through its junctions into continuous pieces (straightest continuation first). New tracers SHALL be compared against it, on the mask oracle and on network maps.

#### Scenario: Spiky curve
- **WHEN** a curve's spikes touch the curve itself and create junctions
- **THEN** it is still returned as one curve, written as few long pieces rather than one piece per chain

### Requirement: Miss diagnosis
Every tracer change SHALL report the per-window causes of unmatched annotated curves on the mask oracle (uncovered, merged, fragmented, low precision) next to its score.

#### Scenario: New tracer
- **WHEN** a tracer is proposed for adoption
- **THEN** its `miss_causes.py` breakdown is recorded with its b12 score
