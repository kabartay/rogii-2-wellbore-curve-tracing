# tracing Specification

## Purpose
TBD - created by archiving change establish-pipeline. Update Purpose after archive.

## Requirements

### Requirement: Baseline tracer
The `baseline` tracer SHALL reproduce the host baseline's post-processing: threshold at 0.15, skeleton, chains between junctions simplified with a 1 px Douglas-Peucker tolerance, one curve per skeleton component of at least 20 pixels, components linked downwards (gap up to 1,500 rows, horizontal tolerance 12 + 0.06 x gap px, colour distance up to 110, cheapest links first, one successor and one predecessor each), tracks of at least 100 skeleton pixels, at most 300 curves, longest first.

#### Scenario: Gap in a curve
- **WHEN** a mask holds one curve interrupted by a 120-row gap and another curve of a different colour
- **THEN** the tracer returns two curves, the first with two pieces

#### Scenario: Colour change across a gap
- **WHEN** the two sides of the gap differ in colour by more than 110
- **THEN** they are returned as separate curves

### Requirement: Reference tracer
The reference tracer SHALL be `colour_agglo_100_m1000`: each skeleton component's chains merged into colour groups (ink colour, closest first, size-weighted group colour, stopping at an RGB distance of 100; groups under 1,000 pixels always merge into their closest-coloured neighbour), each group one curve written as long pieces joined through its junctions, groups linked across vertical gaps as `baseline` links. New tracers SHALL be compared against it, on the mask oracle and on network maps.

#### Scenario: Two colours in one component
- **WHEN** a red and a black curve touch and form one skeleton component, each longer than 1,000 pixels
- **THEN** they are returned as two curves

#### Scenario: Colour noise
- **WHEN** a short stretch of a black curve reads as a different colour (a fill or grid behind it)
- **THEN** it stays part of the black curve

#### Scenario: Spiky curve
- **WHEN** a curve's spikes touch the curve itself and create junctions
- **THEN** it is still returned as one curve, written as few long pieces rather than one piece per chain

### Requirement: Miss diagnosis
Every tracer change SHALL report the per-window causes of unmatched annotated curves on the mask oracle (uncovered, merged, fragmented, low precision) next to its score.

#### Scenario: New tracer
- **WHEN** a tracer is proposed for adoption
- **THEN** its `miss_causes.py` breakdown is recorded with its b12 score

### Requirement: Spurious-curve filter
A tracer for network maps SHALL be able to drop whole curves that are shorter than a minimum length or whose mean probability along the curve is below a minimum, as a wrapper around another tracer, so that the wrapped tracer's runs stay valid. Thresholds SHALL be tuned on b12 wells outside val60 and reported on val60 as held out.

#### Scenario: Short or faint curve
- **WHEN** a traced curve is shorter than the minimum length, or the map is faint along it
- **THEN** it is not returned

#### Scenario: Annotation masks
- **WHEN** the map is an annotation mask (probability 255 on every curve pixel)
- **THEN** only the length threshold can drop a curve

### Requirement: Colour layers
A tracer SHALL be able to add, for every traced curve, an extra curve for each other ink colour that runs inside the curve's stroke along a substantial share of it, placed on that ink's pixels, unless a curve or layer of that colour already lies there; as a wrapper around another tracer, so that the wrapped tracer's runs stay valid.

#### Scenario: Two inks in one stroke
- **WHEN** a solid black and a dashed red curve run within a few pixels of each other and are traced as one curve
- **THEN** a second curve follows the red ink

#### Scenario: Ink already traced
- **WHEN** the other ink is already a traced curve of its own colour at that place
- **THEN** no layer is added for it

### Requirement: Scan kind
Every tracer SHALL receive how the well's scan was stored (RGB, RGBA, palette, bilevel, grey or other), read from the scan file's header, and colour layers SHALL be able to skip palette scans.

#### Scenario: Palette scan
- **WHEN** a palette scan is traced with a layer tracer that skips palette scans
- **THEN** only the wrapped tracer's curves are returned

#### Scenario: Other kinds
- **WHEN** an RGB scan is traced with the same tracer
- **THEN** colour layers are added as before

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

### Requirement: RowNet decoding settings travel with the run
A RowNet decoding run SHALL store its presence, min_rows, max_dx and max_step in its settings and name, so that a union run and the classifier built on it re-decode the same curves.

#### Scenario: Union of a re-tuned decoding
- **WHEN** a union run is built from a RowNet run decoded with presence 0.4 and min_rows 4
- **THEN** its classifier features are computed from tracks decoded with presence 0.4 and min_rows 4

### Requirement: Several RowNets' slot tracks merge into one tracks folder
`python -m wct merge-tracks` SHALL merge the slot tracks of two or more RowNets on the same scans crop by crop, pairing slots one-to-one by presence and column, and SHALL write tracks that `decode-rows` reads unchanged.

#### Scenario: Merging a network with itself
- **WHEN** a tracks folder is merged with itself
- **THEN** every written `<id>.npz` equals the source file

#### Scenario: A slot only one network keeps
- **WHEN** a slot of one network has no counterpart in the other
- **THEN** it is merged with an absent slot and its presence halves

### Requirement: Traced points can be snapped to their curve's ink
`wct.tracing.snap` SHALL move each point of a curve, along its own row only, to the centre of the nearest run of pixels within an RGB distance of the curve's ink colour inside a given window, and SHALL leave a point unchanged when no such pixel lies in the window.

#### Scenario: A point beside its line
- **WHEN** a point lies 3 px left of a 3 px wide line of its curve's colour and the window is 5 px
- **THEN** its x becomes the line's centre and its y is unchanged

#### Scenario: No ink nearby
- **WHEN** no pixel of the curve's colour lies within the window
- **THEN** the point is unchanged

### Requirement: Refused crop joins can be counted
`scripts/analysis/stitch_diagnose.py` SHALL count, for a tracks folder, the track ends that reach a crop boundary, those the decoder joins, and for each unjoined end the reason: no counterpart with enough shared present rows, or the distance band of its best counterpart (within `max_dx` meaning the one-to-one assignment gave the counterpart to another track).

#### Scenario: Diagnosing b12 tracks
- **WHEN** the script runs on a b12 tracks folder with the decoding presence and `max_dx`
- **THEN** it prints reaching, joined and per-reason unjoined counts for the upper and lower side of the boundaries

### Requirement: Union of several RowNet decodings
A union run SHALL be able to hold curves from several RowNet decodings and the mask pipeline; each RowNet decoding and the mask pipeline SHALL be a separate source for the source features and the twin cover, and the RowNet flag SHALL be set for curves of every decoding.

#### Scenario: One RowNet decoding
- **WHEN** a union run holds one RowNet decoding and the mask pipeline
- **THEN** its curve features are the columns and values a two-source union had before

#### Scenario: Two RowNet decodings
- **WHEN** a union run holds two RowNet decodings
- **THEN** a curve both decodings drew appears once per decoding, the two copies cover each other as twins, and the column `src_rownet_index` gives each curve's decoding (-1 for mask curves)

### Requirement: Curve selection
The pipeline SHALL be able to keep, of a traced well's curves, only those whose chance of being paired by the metric (predicted from per-curve features by a model trained out of fold on b12) reaches a threshold, and write the kept curves as a checked submission.

#### Scenario: Unlikely curve
- **WHEN** a traced curve's predicted chance of being paired is below the threshold
- **THEN** it is left out of the submission

#### Scenario: Model and code disagree
- **WHEN** a saved model was trained on a different feature list than the code computes
- **THEN** loading it fails with a configuration error

### Requirement: RowNet curve selection
The curves decoded from RowNet tracks SHALL be selectable by a per-curve classifier whose features are the mask pipeline's scan and map features followed by the decoder's own features, and a stored RowNet curve SHALL get its decoder features by re-decoding the well's tracks with the run's settings.

#### Scenario: Curve from other tracks
- **WHEN** a curve is not among the curves decoded from the well's tracks with the run's settings
- **THEN** feature extraction raises a configuration error naming the well

#### Scenario: Model on other columns
- **WHEN** a curve model trained on one column set is loaded for a table with another column set
- **THEN** loading raises a configuration error
