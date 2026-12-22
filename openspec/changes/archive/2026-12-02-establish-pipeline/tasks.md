## 1. Package and domain

- [x] 1.1 Layers and architecture test. Verify: `pytest tests/test_architecture.py` (6 passed)
- [x] 1.2 `Curve`, `Zone`, `SubmissionLimits`, `paired_bootstrap`, JSON form. Verify: `pytest tests/domain` (passed)
- [x] 1.3 Static checks. Verify: `ruff check wct tests scripts`, `mypy wct` (strict; no issues, 28 files)

## 2. Metric and data

- [x] 2.1 Official metric adapter; native kernel on the Mac. Verify: `python -m wct build-native-metric` (self-test passed)
- [x] 2.2 Annotation self-score. Verify: `python -m wct check-metric --set val60` (1.000000, 60 of 60) and `--set b12` (1.000000, 414 of 415; one well left out: annotated piece of 2,771,805 px, DATA.md)
- [x] 2.3 Download script with dataset fallback. Verify: `scripts/data/download.sh train_masks_b12/` (415 files; dataset copies byte-identical to competition files on one scan and one mask)
- [x] 2.4 Annotation census. Verify: `python scripts/analysis/annotation_census.py` (5,913 wells; DATA.md)

## 3. Tracer and oracle

- [x] 3.1 `baseline` tracer and registry. Verify: `pytest tests/tracing` (passed)
- [x] 3.2 Resumable evaluate and compare. Verify: `pytest tests/application tests/adapters` (passed)
- [x] 3.3 Mask oracle on val60. Verify: `python -m wct evaluate --tracer baseline --source masks --set val60` (0.6365, 60 of 60 wells)
- [x] 3.4 Mask oracle on b12. Verify: `python -m wct evaluate --tracer baseline --source masks --set b12` (0.6101, 415 of 415; per window 1.93 pairs, 2.47 missed, 0.33 spurious)

## 4. Docs

- [x] 4.1 README, CLAUDE.md, docs/COMPETITION.md, DATA.md, ARCHITECTURE.md, DESIGN.md, SUBMISSION.md
- [x] 4.2 Oracle results in DESIGN.md section 4
