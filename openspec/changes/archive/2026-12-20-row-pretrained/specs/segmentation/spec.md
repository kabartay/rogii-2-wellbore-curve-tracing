## ADDED Requirements

### Requirement: RowNet on a pretrained encoder
A RowNet configuration SHALL be able to name a published encoder as its trunk, with the same input and output as RowNet. A kernel SHALL have internet access only when it downloads such an encoder.

#### Scenario: Encoder downloaded
- **WHEN** a kernel trains a network with an encoder and starts from no earlier kernel
- **THEN** its metadata enables internet

### Requirement: Training on fresh crops
A RowNet kernel run SHALL be able to train on rounds of crops cut during training, with no crop drawn twice, SHALL reach its final learning rate at its step count or time limit, whichever comes first, and SHALL record the loss of held-out b12 crops.

#### Scenario: Time limit first
- **WHEN** the time limit passes before the planned steps are done
- **THEN** training stops after the current round and the averaged weights are saved

#### Scenario: Memory runs low
- **WHEN** the machine's free memory falls below the configured limit during training
- **THEN** training stops and the averaged weights are saved

### Requirement: Scan kinds in training
A RowNet stream run SHALL be able to visit wells with palette or bilevel scans several times per pass, with different crops at every visit.

#### Scenario: Two visits
- **WHEN** the configuration asks for two visits of palette and bilevel wells
- **THEN** each such well occurs twice in every pass and every other well once
