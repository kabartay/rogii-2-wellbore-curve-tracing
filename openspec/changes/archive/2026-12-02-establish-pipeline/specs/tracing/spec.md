## ADDED Requirements

### Requirement: Baseline tracer
The `baseline` tracer SHALL reproduce the host baseline's post-processing: threshold at 0.15, skeleton, chains between junctions simplified with a 1 px Douglas-Peucker tolerance, one curve per skeleton component of at least 20 pixels, components linked downwards (gap up to 1,500 rows, horizontal tolerance 12 + 0.06 x gap px, colour distance up to 110, cheapest links first, one successor and one predecessor each), tracks of at least 100 skeleton pixels, at most 300 curves, longest first.

#### Scenario: Gap in a curve
- **WHEN** a mask holds one curve interrupted by a 120-row gap and another curve of a different colour
- **THEN** the tracer returns two curves, the first with two pieces

#### Scenario: Colour change across a gap
- **WHEN** the two sides of the gap differ in colour by more than 110
- **THEN** they are returned as separate curves
