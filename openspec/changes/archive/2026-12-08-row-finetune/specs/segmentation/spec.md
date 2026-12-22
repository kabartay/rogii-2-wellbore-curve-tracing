## ADDED Requirements

### Requirement: RowNet training from earlier weights
A RowNet kernel run SHALL be able to start training from the network trained by an earlier kernel of the account, SHALL list that kernel as a kernel source, and SHALL refuse a configuration that also loads weights instead of training. A saved training state in the output folder SHALL take precedence over the earlier weights.

#### Scenario: Fine-tuning from attached weights
- **WHEN** the run names an earlier kernel whose output holds `rownet.pt` as its starting point
- **THEN** the kernel loads it before the first epoch, records its path in `run.json` and trains from it

#### Scenario: Both kinds of earlier weights
- **WHEN** a configuration names both weights to load instead of training and weights to start training from
- **THEN** it is refused with a configuration error naming both
