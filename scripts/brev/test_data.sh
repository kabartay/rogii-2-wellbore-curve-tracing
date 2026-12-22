#!/usr/bin/env bash
# Fetches the test scans onto a Brev machine next to the training data, so RowNet tracks for b12 and test can be
# written on its GPU (`python -m wct predict-rows --device cuda`) instead of the Mac's.
#   bash ~/test_data.sh
# Runs beside rows_job.sh: waits for its venv, uses its own token copy in ~/.kaggle-test/ and deletes it after use.
set -euo pipefail
BIG=/ephemeral/wct
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
until [ -x "$BIG/venv/bin/kaggle" ] && [ -f "$BIG/state/packages" ]; do sleep 30; done
mkdir -p "$BIG/dl_test" "$BIG/data"
log "download asimandia/rogii-wellbore-test"
until KAGGLE_CONFIG_DIR=~/.kaggle-test "$BIG/venv/bin/kaggle" datasets download asimandia/rogii-wellbore-test \
  -p "$BIG/dl_test"; do
  log "download refused; next try in 5 min"
  sleep 300
done
rm -rf ~/.kaggle-test
log "unpack test scans; token deleted"
unzip -q -n "$BIG/dl_test/rogii-wellbore-test.zip" 'test_images_0*' 'sample_submission.csv' -d "$BIG/data"
rm -f "$BIG/dl_test/rogii-wellbore-test.zip"
log "test data ready; $(ls "$BIG"/data/test_images_0*/*.tif | wc -l) scans"
