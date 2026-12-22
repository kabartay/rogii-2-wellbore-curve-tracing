## ADDED Requirements

### Requirement: Spurious-curve filter
A tracer for network maps SHALL be able to drop whole curves that are shorter than a minimum length or whose mean probability along the curve is below a minimum, as a wrapper around another tracer, so that the wrapped tracer's runs stay valid. Thresholds SHALL be tuned on b12 wells outside val60 and reported on val60 as held out.

#### Scenario: Short or faint curve
- **WHEN** a traced curve is shorter than the minimum length, or the map is faint along it
- **THEN** it is not returned

#### Scenario: Annotation masks
- **WHEN** the map is an annotation mask (probability 255 on every curve pixel)
- **THEN** only the length threshold can drop a curve
