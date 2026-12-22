## ADDED Requirements

### Requirement: Union of RowNet and mask curves
A stored run SHALL be able to hold, per well, the curves of a RowNet decoding followed by the curves of another run, and its curves SHALL be selectable by one classifier whose features are the scan and map features, the RowNet decoder features (missing for curves not decoded by RowNet) and source features that say which curves of the other source lie along each curve.

#### Scenario: Union of mismatched runs
- **WHEN** the two runs do not hold the same wells
- **THEN** creating the union raises a configuration error naming a missing well

#### Scenario: Too many curves together
- **WHEN** the two runs together hold more curves in a well than the metric's per-well cap
- **THEN** the union keeps the longest curves up to the cap, in their order

#### Scenario: Twin from the other source
- **WHEN** a RowNet curve and a mask curve run along the same pixels
- **THEN** each has a share of 1 covered by the other source, and a curve with no twin has 0

### Requirement: Twin suppression in selection
Selection SHALL be able to keep curves in falling chance from the threshold and drop a curve when an already kept curve of the other source covers it, or is covered by it, by at least a given share; a share of 1 or more turns suppression off and leaves the threshold selection unchanged.

#### Scenario: Twin below a likelier twin
- **WHEN** a mask curve and a RowNet curve both pass the threshold and one covers the other by at least the share
- **THEN** only the one with the higher chance is kept

#### Scenario: Same-source neighbours
- **WHEN** two RowNet curves cover each other
- **THEN** neither is dropped for it
