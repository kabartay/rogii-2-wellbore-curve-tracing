## ADDED Requirements

### Requirement: Refused crop joins can be counted
`scripts/analysis/stitch_diagnose.py` SHALL count, for a tracks folder, the track ends that reach a crop boundary, those the decoder joins, and for each unjoined end the reason: no counterpart with enough shared present rows, or the distance band of its best counterpart (within `max_dx` meaning the one-to-one assignment gave the counterpart to another track).

#### Scenario: Diagnosing b12 tracks
- **WHEN** the script runs on a b12 tracks folder with the decoding presence and `max_dx`
- **THEN** it prints reaching, joined and per-reason unjoined counts for the upper and lower side of the boundaries
