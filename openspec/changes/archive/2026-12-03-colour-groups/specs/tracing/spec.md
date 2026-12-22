## MODIFIED Requirements

### Requirement: Reference tracer
The reference tracer SHALL be `colour_agglo_100_m1000`: each skeleton component's chains merged into colour groups (ink colour, closest first, size-weighted group colour, stopping at an RGB distance of 100; groups under 1,000 pixels always merge into their closest-coloured neighbour), each group one curve written as long pieces joined through its junctions, groups linked across vertical gaps as `baseline` links. New tracers SHALL be compared against it, on the mask oracle and on network maps.

#### Scenario: Two colours in one component
- **WHEN** a red and a black curve touch and form one skeleton component, each longer than 1,000 pixels
- **THEN** they are returned as two curves

#### Scenario: Colour noise
- **WHEN** a short stretch of a black curve reads as a different colour (a fill or grid behind it)
- **THEN** it stays part of the black curve

#### Scenario: Spiky curve
- **WHEN** a curve's spikes touch the curve itself and create junctions
- **THEN** it is still returned as one curve, written as few long pieces rather than one piece per chain
