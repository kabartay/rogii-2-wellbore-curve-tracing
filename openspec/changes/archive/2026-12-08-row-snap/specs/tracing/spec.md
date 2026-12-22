## ADDED Requirements

### Requirement: Traced points can be snapped to their curve's ink
`wct.tracing.snap` SHALL move each point of a curve, along its own row only, to the centre of the nearest run of pixels within an RGB distance of the curve's ink colour inside a given window, and SHALL leave a point unchanged when no such pixel lies in the window.

#### Scenario: A point beside its line
- **WHEN** a point lies 3 px left of a 3 px wide line of its curve's colour and the window is 5 px
- **THEN** its x becomes the line's centre and its y is unchanged

#### Scenario: No ink nearby
- **WHEN** no pixel of the curve's colour lies within the window
- **THEN** the point is unchanged
