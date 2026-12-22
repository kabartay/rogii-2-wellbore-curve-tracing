## ADDED Requirements

### Requirement: Test-weighted comparison
A comparison of two runs SHALL also report the paired difference with every validation well weighted so that the validation set has the test set's mix of scan kinds.

#### Scenario: Different mixes
- **WHEN** palette scans are 6% of b12 and 18% of test
- **THEN** a b12 palette well weighs about three times an average well in the weighted comparison
