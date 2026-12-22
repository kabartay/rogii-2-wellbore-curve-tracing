# Working rules for this repository

Personal Kaggle entry. Repository, docs and chat are in English.

## Read first

- `docs/COMPETITION.md` (task, metric, rules, deadlines), `docs/DATA.md` (measured data facts),
  `docs/ARCHITECTURE.md` (layers, ports, where code goes), `docs/DESIGN.md` (plan, decisions, every result).
- The latest `docs/HANDOFF_<date>.md` (state, running jobs, next steps), `docs/IDEAS.md` (ranked ideas and status),
  `docs/FINDINGS.md` (measured results worth a write-up).
- `openspec/specs/` is current behaviour; `openspec/changes/` is open work. Count open tasks with the command in
  `openspec/README.md`.

## Competition essentials

- Final deadline 2026-12-20 23:00 UTC (Kaggle competition list). Entered (rules accepted).
- 5 submissions a day, 2 final picks, teams up to 5. Submissions are file uploads (`submission.csv.zip`), not
  notebooks. Ask the owner before every submission and every Kaggle GPU kernel push. Workflow: `docs/SUBMISSION.md`.
- Score: Curve-PQ in 1,600-row windows (`data/raw/metric.py`). Local validation is batch 12; `val60` is the
  host baseline's 60-well sample (its published local score 0.44 is comparable).
- Data: non-commercial use only, no redistribution. Never commit it (no masks, scans, curve dumps or per-well
  coordinates in tests or docs), never upload it anywhere public. The hosts' Kaggle Datasets
  (`asimandia/rogii-wellbore-train`, `asimandia/rogii-wellbore-test`) are the copies kernels attach.
- No hand-labelling of test wells; no probing of the leaderboard. Winners hand over code that reproduces the
  submission completely (fixed seeds, environment): keep every pipeline step scripted.

## Code

- Clean architecture: domain <- application <- adapters <- interfaces; tracing -> domain.
  `tests/test_architecture.py` enforces it. `wct/domain` is numpy-only; `wct/tracing` adds scipy and
  scikit-image and ships in the Kaggle kernel.
- New code gets Google-style docstrings (module header, Args / Returns / Raises) and full type hints. Gates before
  every commit: `.venv/bin/ruff check wct tests scripts`, `.venv/bin/ruff format wct tests scripts`,
  `.venv/bin/mypy wct scripts` (strict), `.venv/bin/python -m pytest -q`.
- Deliberate errors raise a subclass of `WctError` (`wct/domain/errors.py`) whose message names the offending
  well, file or key; never `except Exception` without re-raising.
- A tracer variant is a new `REGISTRY` key (`wct/tracing/registry.py`), never an edit of a key that already has
  runs. A refactor of `wct/tracing` must reproduce a stored run's `scores.json` exactly before it is committed.
- Run tools with `.venv/bin/python` (Python 3.12). The metric kernel for the Mac: `python -m wct
  build-native-metric` (rustc; accepted only if the metric's own self-test passes).

## Process

- Every non-trivial piece of work is an OpenSpec change: proposal (Why / What Changes / Non-goals / Falsified by /
  Cost), tasks with verify commands, spec delta; `openspec validate <slug> --strict`; archive when done.
- Adoption rule (D5): paired bootstrap 95% CI of the per-well score delta above zero on `b12` (all 415
  wells), or on `val60` for a screen. Record the outcome either way in `docs/DESIGN.md`.
- Downloaded code (the host baseline notebook, any public notebook) is read as text only, never executed, not
  even a function extracted from it. The metric (`metric.py`, `metric_native.rs`) is the exception: it is the
  scorer.

## Machine and compute

- The Mac (M3 Max, 16 cores, 64 GB) is shared with a 24/7 pipeline (~3 cores) and other sessions. Check `uptime`
  first; keep tracing workers at 2-4.
- Kaggle: GPU quota is weekly (owner, 2026-12-02: 26 h 54 m of 30 h GPU left, 20 h TPU). Kernels attach the hosts'
  datasets. The account's 5 concurrent sessions are shared with other projects; never delete a running kernel.
- Downloads: `scripts/data/download.sh <prefix>`; Kaggle answers bursts with HTTP 429 (the script backs off).
- Inference from downloaded weights runs on the Mac's GPU (`python -m wct predict-rows`, MPS), never on Kaggle quota.

## GCP (owner's credits)

- Runs use the owner's account and project, named only in the environment: set `WCT_GCP_ACCOUNT` and
  `WCT_GCP_PROJECT` (`wct/adapters/gcp_vm.py` pins both on every gcloud call and refuses to run without them). The
  values are kept outside this repository.
- Every run needs the owner's explicit yes AND a USD cap before anything is created; the owner sets the budget
  alert in the console.
- The machine's gcloud may hold other accounts, and its active configuration can switch mid-run: use only the pinned
  account and project.
- Only VMs named `wct-*` are ROGII's; never touch another entry's VMs in the same project. Check the GPU and vCPU
  quotas live before creating.
- Spot VMs in us-central1-a with `--provisioning-model SPOT --instance-termination-action STOP --max-run-duration`;
  GPU image `deeplearning-platform-release/common-cu129-ubuntu-2204-nvidia-580` (no g++), CPU image
  `ubuntu-os-cloud/ubuntu-2204-lts`. Checkpoint often (reclaimable); wrap `gcloud compute ssh` launches in
  `timeout 120`; delete every VM when done (a stopped VM still bills its disk). Record each run in the
  owner's spend ledger (outside the repository).
- Competition data goes only to private VMs, never a bucket or the repo. ROGII has its own small runner; other
  entries' scripts are read as examples only, never imported.

## Git

- Author `mukharbek.organokov@gmail.com`. No Claude or AI attribution trailers.
- This public repository holds the final state as one commit (2026-12-21, after the competition closed); the
  working history stays private. Never commit anything derived from the competition data.
