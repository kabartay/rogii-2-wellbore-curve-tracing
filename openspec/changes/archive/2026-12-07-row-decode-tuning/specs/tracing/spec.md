## ADDED Requirements

### Requirement: RowNet decoding settings travel with the run
A RowNet decoding run SHALL store its presence, min_rows, max_dx and max_step in its settings and name, so that a union run and the classifier built on it re-decode the same curves.

#### Scenario: Union of a re-tuned decoding
- **WHEN** a union run is built from a RowNet run decoded with presence 0.4 and min_rows 4
- **THEN** its classifier features are computed from tracks decoded with presence 0.4 and min_rows 4
