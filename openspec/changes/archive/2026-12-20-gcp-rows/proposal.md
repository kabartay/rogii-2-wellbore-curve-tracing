## Why

RowNet v1 (D23) is the best model and its loss was still falling at epoch 14; the next variant, `rows_v2_wells`
(3,750 wells x 2 crops, same schedule), costs about 5 GPU h, more than this week's Kaggle GPU quota has left. The owner
opened a GCP project with USD 300 credits (shared with another Kaggle entry; CLAUDE.md, section GCP) whose quota is one spot T4.

## What Changes

- `RowKernelConfig.sets`: which scan sets get tracks after training (default b12 and test; old configs read back with
  both). Presets `rows_gcp_smoke` (40 wells x 2 crops, 2 epochs at batch 16) and `rows_v2_wells_gcp`
  (`rows_v2_wells` with no sets: tracks are written on the Mac with `predict-rows`, D23).
- Resumable RowNet training: after every epoch the kernel saves the full training state (`train_state.pt`: weights,
  optimiser, one-cycle schedule, loss scaler, random streams); a run that finds it continues with the next epoch.
  The kernel also records the GPU memory peak.
- `wct.adapters.gcp_vm`: gcloud pinned to the owner's account and project (checked before create and delete), VMs
  named `wct-*` only; spot T4 VM that stops itself after `--hours` and keeps its disk; push a built kernel, the job
  script and (when asked) the owner's Kaggle token; start (restarts a stopped VM, never a second job), status, fetch,
  delete. `python -m wct gcp <action>`; `create` refuses without `--yes`.
- `scripts/gcp/rows_job.sh`: idempotent VM job: packages (torch 2.11.0; `pip freeze` kept), the hosts' training
  dataset downloaded on the VM and unpacked without masks (token deleted after), Kaggle's directory layout, the built
  `script.py` run unchanged; optional shutdown when done.

## Non-goals

Inference on the VM (the Mac does it, D23); several GPUs; buckets; budgets (Editor cannot create them: the owner sets
the alert); any run without the owner's yes and USD cap.

## Falsified by

The smoke run on the VM: it must finish both epochs, resume after a forced restart, and stay under the T4's 16 GB at
batch 16; otherwise `rows_v2_wells_gcp` is not started.

## Cost

Code and tests local. Per run (owner's go and cap first; price guesses, not measured): smoke under 1 h including the
91 GB download, `rows_v2_wells_gcp` about 6 h on one T4 (v1: 667 s per epoch on two T4s), USD 2-4 at
USD 0.3-0.4/h for n1-highmem-8 + T4 spot.
