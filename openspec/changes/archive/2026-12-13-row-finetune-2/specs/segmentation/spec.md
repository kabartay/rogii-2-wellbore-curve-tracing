## ADDED Requirements

### Requirement: Second RowNet fine-tune preset
The kernel presets SHALL include `rows_v1_ft2`, which starts training from the `wct-rows-v1-ft` kernel's network on crops drawn with seed 2 and writes no tracks.

#### Scenario: Kernel sources
- **WHEN** the `rows_v1_ft2` kernel is built
- **THEN** its metadata attaches `wct-rows-v1-ft` as a kernel source
