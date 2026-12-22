## ADDED Requirements

### Requirement: Curve selection
The pipeline SHALL be able to keep, of a traced well's curves, only those whose chance of being paired by the metric (predicted from per-curve features by a model trained out of fold on b12) reaches a threshold, and write the kept curves as a checked submission.

#### Scenario: Unlikely curve
- **WHEN** a traced curve's predicted chance of being paired is below the threshold
- **THEN** it is left out of the submission

#### Scenario: Model and code disagree
- **WHEN** a saved model was trained on a different feature list than the code computes
- **THEN** loading it fails with a configuration error
