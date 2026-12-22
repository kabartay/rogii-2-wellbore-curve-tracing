## ADDED Requirements

### Requirement: Union of several RowNet decodings
A union run SHALL be able to hold curves from several RowNet decodings and the mask pipeline; each RowNet decoding and the mask pipeline SHALL be a separate source for the source features and the twin cover, and the RowNet flag SHALL be set for curves of every decoding.

#### Scenario: One RowNet decoding
- **WHEN** a union run holds one RowNet decoding and the mask pipeline
- **THEN** its curve features are the columns and values a two-source union had before

#### Scenario: Two RowNet decodings
- **WHEN** a union run holds two RowNet decodings
- **THEN** a curve both decodings drew appears once per decoding, the two copies cover each other as twins, and the column `src_rownet_index` gives each curve's decoding (-1 for mask curves)
