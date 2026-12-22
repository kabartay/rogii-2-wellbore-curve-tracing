## ADDED Requirements

### Requirement: Several RowNets' slot tracks merge into one tracks folder
`python -m wct merge-tracks` SHALL merge the slot tracks of two or more RowNets on the same scans crop by crop, pairing slots one-to-one by presence and column, and SHALL write tracks that `decode-rows` reads unchanged.

#### Scenario: Merging a network with itself
- **WHEN** a tracks folder is merged with itself
- **THEN** every written `<id>.npz` equals the source file

#### Scenario: A slot only one network keeps
- **WHEN** a slot of one network has no counterpart in the other
- **THEN** it is merged with an absent slot and its presence halves
