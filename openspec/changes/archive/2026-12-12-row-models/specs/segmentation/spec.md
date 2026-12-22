## ADDED Requirements

### Requirement: RowNet inference from earlier weights
A RowNet kernel run SHALL be able to load the network trained by an earlier kernel of the account instead of training, and SHALL then write the same tracks without cutting training crops.

#### Scenario: Weights attached
- **WHEN** the run names an earlier kernel whose output holds `rownet.pt`
- **THEN** the kernel lists it as a kernel source, loads it, trains nothing and writes b12 and test tracks

### Requirement: Flip test-time augmentation
With flip test-time augmentation, each crop SHALL also be run mirrored left to right, its slots SHALL be matched one-to-one to the plain pass's slots, and matched slots' distributions SHALL be averaged before decoding.

#### Scenario: Same answer in another slot order
- **WHEN** the mirrored pass gives the plain pass's distributions mirrored and in another slot order
- **THEN** the merged distributions equal the plain pass's
