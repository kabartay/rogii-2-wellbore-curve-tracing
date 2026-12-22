## ADDED Requirements

### Requirement: Kernel memory report
The kernel SHALL log its resident memory after every training epoch, so a run killed for memory still shows how memory grew.

#### Scenario: Epoch checkpoint
- **WHEN** a training epoch ends in a kernel run
- **THEN** the checkpoint is saved and a log line reports the resident memory
