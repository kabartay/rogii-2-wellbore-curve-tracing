## 1. Code

- [x] 1.1 `sets`, GCP presets, resumable training, `gcp_vm` adapter, `python -m wct gcp`, `rows_job.sh`. Verify: `pytest -q` (140 passed: a run resumed after epoch 1 ends with the same weights and losses as an uninterrupted one; a training-only kernel resumes from its state; the adapter never runs gcloud unpinned, never touches other VMs, refuses to create without `--yes`); `bash -n` and shellcheck on the job script
- [x] 1.2 `python -m wct gcp check` (read-only). Verify: pinned account and project confirmed; the create command printed. Done 2026-12-06: confirmed; GPUS_ALL_REGIONS 1 of 1 in use and CPUS_ALL_REGIONS 60 of 96 (another entry's VMs running), so no ROGII GPU until that entry stops

## 2. Runs (each needs the owner's yes and USD cap)

Owner 2026-12-07: another entry's keep-alive holds the project's only GPU until 2026-12-09 20:00 CET, so `rows_v2_wells` training
runs as Kaggle kernel `wct-rows-v2-wells` (preset `rows_v2_wells_gcp`, training only; pushed 2026-12-07 18:41 CET, git
e258008). 2.1 and 2.2 stay open for a later GCP run; 2.3 applies to the Kaggle weights.

- [x] 2.1 NOT RUN, closed 2026-12-20: the project's only GPU stayed with another entry; VM `wct-rows-v2` was created and deleted on 2026-12-07 with nothing run (ledger, about USD 0.03 ESTIMATED). Later long runs used NVIDIA Brev (D52-D54). Planned: VM `wct-rows-v2`, push `rows_gcp_smoke` with the Kaggle token, start; stop and start it once mid-training. Verify: DONE, `run.json` with 2 losses and `resumed_after_epoch`, `gpu_peak_gb` under 15
- [x] 2.2 NOT RUN (see 2.1); the training ran as Kaggle kernel `wct-rows-v2-wells` instead (2.3). Planned: push `rows_v2_wells_gcp` to the same VM (data stays), start with `--stop-when-done`. Verify: DONE; 14 losses; fetch `rownet.pt`, `run.json`, the log; delete the VM; cost from the billing report
- [x] 2.3 Done 2026-12-08 on the Kaggle weights: D26, not adopted (b12 0.7767 vs D24 0.7847, CI [-0.0161, +0.0005]). Tracks on the Mac (`predict-rows --flip`, b12 and test), decode `--max-step 100`, classifier and union as D23 / `row-union`. Verify: `compare` against the then best (D5)

## 3. Docs

- [x] 3.1 DESIGN entry (GPU hours, cost, result), segmentation spec. Closed 2026-12-20: DESIGN D26 (3.48 GPU h on Kaggle, not adopted), IDEAS R8; no GCP cost beyond the empty VM; the segmentation spec is updated by this archive (the resumable training and `wct gcp` code are in the repository)
