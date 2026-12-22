## ADDED Requirements

### Requirement: Resumable RowNet training
A RowNet kernel run SHALL save its full training state after every epoch and, when started again on the same output folder, SHALL continue with the next epoch so that the result equals an uninterrupted run.

#### Scenario: Restart after a stop
- **WHEN** a training run stops after an epoch and is started again with the same configuration and output folder
- **THEN** it continues with the next epoch and its losses and weights equal those of a run that was never stopped

### Requirement: GCP runs stay in the owner's project
GCP commands SHALL run as the owner's pinned account and project, SHALL only touch VMs named `wct-*`, and SHALL NOT create a VM without an explicit yes.

#### Scenario: Wrong active account
- **WHEN** gcloud reports another account or project
- **THEN** create and delete stop with an error before any change

#### Scenario: Another project's VM
- **WHEN** a VM name does not start with `wct-`
- **THEN** the command is refused
