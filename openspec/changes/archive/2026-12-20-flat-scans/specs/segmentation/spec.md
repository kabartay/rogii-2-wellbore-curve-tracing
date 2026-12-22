## ADDED Requirements

### Requirement: Colour scans redrawn as flat scans
RowNet training SHALL be able to redraw a set share of the crops of RGB and RGBA scans in black and white and another share with the colours of a palette scan of the training wells, before scaling, without moving any target. With both shares at zero the crops SHALL be unchanged.

#### Scenario: A redrawn crop
- **WHEN** a crop of a colour scan is redrawn
- **THEN** the curve's ink stays within one bin of its target column

#### Scenario: No palette scan to copy
- **WHEN** a palette share is set and no training well has a small palette
- **THEN** the run fails with a configuration error
