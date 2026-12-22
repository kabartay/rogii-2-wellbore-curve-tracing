## ADDED Requirements

### Requirement: Held-out validation maps
The network SHALL be trained without batch 12, and its probability maps of every b12 well SHALL be stored as uint8 images that the local pipeline can trace and score.

#### Scenario: Local tracing of network maps
- **WHEN** the b12 maps of a kernel run are downloaded
- **THEN** `evaluate --source <run>` traces and scores them with any registered tracer

### Requirement: Reproducible kernel
A kernel SHALL embed the exact sources it runs, print their sha256 and the git sha, fix every random seed, and refuse to build from uncommitted changes.

#### Scenario: Dirty tree
- **WHEN** `build-kernel` runs with uncommitted changes under `wct/`
- **THEN** it refuses and writes nothing
