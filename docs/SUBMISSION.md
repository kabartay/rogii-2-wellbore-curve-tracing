# Submitting

Submissions are file uploads of `submission.csv.zip` (one `submission.csv` inside, `id,curves`, every id of
`sample_submission.csv` once). **Every submission and every Kaggle GPU kernel push needs the owner's approval
first** (5 submissions a day, 2 final picks).

The commands that rebuild the current best submission are in the README, "Reproduce the submission". The steps below
are for a tracer alone (`submit-file`).

## Steps

1. The candidate is adopted under the rule in `openspec/specs/validation` and recorded in `docs/DESIGN.md`.
2. Test probability maps come from a Kaggle GPU kernel (`python -m wct build-kernel --preset full`, pushed with the
   owner's go; inference runs where the data is mounted) and are fetched with `scripts/kaggle/fetch_output.sh
   <slug>`. Tracing runs locally on the downloaded maps (DESIGN D9) and needs the test scans for ink colour
   (`scripts/data/download.sh test_images_`).
3. `python -m wct submit-file --tracer <key> --source probs:runs/kernels/<slug>/prob_test --workers 4` traces
   every test well (run `runs/<tracer>__<source>__test`, resumable; test scans must be in `data/raw/test_images_0N`)
   and writes `submissions/<run>.csv.zip`, then reads it back and checks it: every sample id once, cells parse,
   no well over the limits. It prints rows, curves, points and size.
4. With approval: `kaggle competitions submit -c rogii-2-wellbore-curve-tracing -f submission.csv.zip -m
   "<tracer>, <model>, git <sha>"`.
5. Record the public score, git sha, model and tracer in `docs/DESIGN.md` (submissions table).
