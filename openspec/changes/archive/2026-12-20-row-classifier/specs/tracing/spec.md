## ADDED Requirements

### Requirement: RowNet curve selection
The curves decoded from RowNet tracks SHALL be selectable by a per-curve classifier whose features are the mask pipeline's scan and map features followed by the decoder's own features, and a stored RowNet curve SHALL get its decoder features by re-decoding the well's tracks with the run's settings.

#### Scenario: Curve from other tracks
- **WHEN** a curve is not among the curves decoded from the well's tracks with the run's settings
- **THEN** feature extraction raises a configuration error naming the well

#### Scenario: Model on other columns
- **WHEN** a curve model trained on one column set is loaded for a table with another column set
- **THEN** loading raises a configuration error
