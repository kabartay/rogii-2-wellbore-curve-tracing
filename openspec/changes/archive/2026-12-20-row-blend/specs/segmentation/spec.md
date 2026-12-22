## ADDED Requirements

### Requirement: RowNet blends
`predict-rows` SHALL write the tracks of several RowNets of one size as one network, averaging either their weights or their per-row distributions slot by matched slot, and SHALL record every network's weights hash.

#### Scenario: Blend without an output folder
- **WHEN** `--blend-with` is given without `--out`
- **THEN** the command fails with a configuration error

#### Scenario: One network blended with itself
- **WHEN** a network's distributions are averaged with its own
- **THEN** the result is that network's distribution
