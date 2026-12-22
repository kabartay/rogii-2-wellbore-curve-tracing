# architecture Specification

## Purpose
TBD - created by archiving change establish-pipeline. Update Purpose after archive.

## Requirements

### Requirement: Layer rule
Modules SHALL import only their own layer and layers inside it (domain <- application <- adapters <- interfaces; tracing may import domain). Domain and application SHALL use only the standard library and numpy; tracing SHALL use only the standard library, numpy, scipy and scikit-image.

#### Scenario: Tracer imports torch
- **WHEN** a module under `wct/tracing` imports `torch`
- **THEN** `tests/test_architecture.py` fails

### Requirement: Error contract
Every deliberate error SHALL be raised as a subclass of `WctError` that also derives from the nearest built-in exception, with a message naming the offending well, file or key. The command line SHALL report a `WctError` in one line and exit with status 2.

#### Scenario: Unknown tracer
- **WHEN** a run asks for a tracer key that is not registered
- **THEN** a `ConfigurationError` lists the known keys and nothing is traced

### Requirement: Static checks
`wct` SHALL pass `mypy --strict`, and `wct`, `tests` and `scripts` SHALL pass ruff with the docstring (Google convention), annotation and blind-except rules; every module SHALL start with a docstring stating its role.

#### Scenario: Missing annotation
- **WHEN** a new function in `wct` has an unannotated argument
- **THEN** the checks fail

### Requirement: Fixed tracer keys
A tracer variant SHALL be registered under a new key; the registry SHALL refuse a duplicate key.

#### Scenario: Duplicate key
- **WHEN** a second tracer is registered as `baseline`
- **THEN** registration raises `ConfigurationError`
