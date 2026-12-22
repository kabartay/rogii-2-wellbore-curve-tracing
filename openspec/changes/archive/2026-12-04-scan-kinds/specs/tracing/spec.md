## ADDED Requirements

### Requirement: Scan kind
Every tracer SHALL receive how the well's scan was stored (RGB, RGBA, palette, bilevel, grey or other), read from the scan file's header, and colour layers SHALL be able to skip palette scans.

#### Scenario: Palette scan
- **WHEN** a palette scan is traced with a layer tracer that skips palette scans
- **THEN** only the wrapped tracer's curves are returned

#### Scenario: Other kinds
- **WHEN** an RGB scan is traced with the same tracer
- **THEN** colour layers are added as before
