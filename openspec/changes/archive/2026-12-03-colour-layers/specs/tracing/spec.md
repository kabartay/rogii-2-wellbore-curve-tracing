## ADDED Requirements

### Requirement: Colour layers
A tracer SHALL be able to add, for every traced curve, an extra curve for each other ink colour that runs inside the curve's stroke along a substantial share of it, placed on that ink's pixels, unless a curve or layer of that colour already lies there; as a wrapper around another tracer, so that the wrapped tracer's runs stay valid.

#### Scenario: Two inks in one stroke
- **WHEN** a solid black and a dashed red curve run within a few pixels of each other and are traced as one curve
- **THEN** a second curve follows the red ink

#### Scenario: Ink already traced
- **WHEN** the other ink is already a traced curve of its own colour at that place
- **THEN** no layer is added for it
