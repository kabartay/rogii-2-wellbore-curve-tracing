# segmentation Specification

## Purpose
TBD - created by archiving change kaggle-gpu-segmentation. Update Purpose after archive.

## Requirements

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

### Requirement: Kernel memory report
The kernel SHALL log its resident memory after every training epoch, so a run killed for memory still shows how memory grew.

#### Scenario: Epoch checkpoint
- **WHEN** a training epoch ends in a kernel run
- **THEN** the checkpoint is saved and a log line reports the resident memory

### Requirement: RowNet training from earlier weights
A RowNet kernel run SHALL be able to start training from the network trained by an earlier kernel of the account, SHALL list that kernel as a kernel source, and SHALL refuse a configuration that also loads weights instead of training. A saved training state in the output folder SHALL take precedence over the earlier weights.

#### Scenario: Fine-tuning from attached weights
- **WHEN** the run names an earlier kernel whose output holds `rownet.pt` as its starting point
- **THEN** the kernel loads it before the first epoch, records its path in `run.json` and trains from it

#### Scenario: Both kinds of earlier weights
- **WHEN** a configuration names both weights to load instead of training and weights to start training from
- **THEN** it is refused with a configuration error naming both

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

### Requirement: Second RowNet fine-tune preset
The kernel presets SHALL include `rows_v1_ft2`, which starts training from the `wct-rows-v1-ft` kernel's network on crops drawn with seed 2 and writes no tracks.

#### Scenario: Kernel sources
- **WHEN** the `rows_v1_ft2` kernel is built
- **THEN** its metadata attaches `wct-rows-v1-ft` as a kernel source

### Requirement: Per-row curve model
The per-row model SHALL output, for each of a fixed number of curve slots and each output row of a crop, a distribution over the row's columns and an absent state; its training SHALL match slots to the crop's annotated curves and SHALL NOT penalise slot mass on columns outside the evaluation zone.

#### Scenario: Curve outside the zone
- **WHEN** an unmatched slot puts its mass on a column outside every zone rectangle of that row
- **THEN** its loss on that row is the same as if it predicted absent

### Requirement: Row decoding
Slot tracks SHALL be decoded to curves whose pieces are runs of present rows, and tracks of overlapping crops SHALL be joined when their x positions agree in the overlap.

#### Scenario: Annotation round trip
- **WHEN** annotated curves are encoded as targets and decoded from logits equal to those targets
- **THEN** the decoded curves score at least 0.97 on val60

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

### Requirement: RowNet blends
`predict-rows` SHALL write the tracks of several RowNets of one size as one network, averaging either their weights or their per-row distributions slot by matched slot, and SHALL record every network's weights hash.

#### Scenario: Blend without an output folder
- **WHEN** `--blend-with` is given without `--out`
- **THEN** the command fails with a configuration error

#### Scenario: One network blended with itself
- **WHEN** a network's distributions are averaged with its own
- **THEN** the result is that network's distribution

### Requirement: Colour scans redrawn as flat scans
RowNet training SHALL be able to redraw a set share of the crops of RGB and RGBA scans in black and white and another share with the colours of a palette scan of the training wells, before scaling, without moving any target. With both shares at zero the crops SHALL be unchanged.

#### Scenario: A redrawn crop
- **WHEN** a crop of a colour scan is redrawn
- **THEN** the curve's ink stays within one bin of its target column

#### Scenario: No palette scan to copy
- **WHEN** a palette share is set and no training well has a small palette
- **THEN** the run fails with a configuration error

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
