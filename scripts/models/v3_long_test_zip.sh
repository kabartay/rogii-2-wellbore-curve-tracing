#!/usr/bin/env bash
# Test submission of D52: the D38 pipeline rebuilt on RowNet wct-rows-v3-long. Writes and checks the zip in
# submissions/; uploading it is a separate step that needs the owner's go.
#   scripts/models/v3_long_test_zip.sh [JOBS] [KERNEL UNION ADD_KEEP]
#   e.g. scripts/models/v3_long_test_zip.sh 3 wct-rows-v3-more union_v3m_dx16 0.3
# DEVICE=cuda reads tracks written on a rented GPU into runs/kernels/KERNEL-cuda-flip/tracks_test; the tracks step
# is skipped when all 1,000 are there.
set -euo pipefail
cd "$(dirname "$0")/../.."
JOBS="${1:-3}"
PY=.venv/bin/python
K="${2:-wct-rows-v3-long}"
TRACER=colour_agglo_100_m1000_cl_hw9_nb_np
TRACKS=runs/kernels/$K-${DEVICE:-mps}-flip/tracks_test
ROWNET=rownet_p050_dx16_r8_s100__$K-${DEVICE:-mps}-flip-tracks_test__test
UNION="${3:-union_v3l_dx16}"
ADD_KEEP="${4:-0.4}"
M=runs/models/${UNION}__b12
log() { echo "[$(date -u +%H:%M)] $*"; }

if [ "$(find "$TRACKS" -name "*.npz" 2>/dev/null | wc -l)" -lt 1000 ]; then
  log "test tracks"
  $PY -m wct predict-rows --weights runs/kernels/$K/rownet.pt --set test --flip --threads 4 --out "$TRACKS"
fi
log "decode"
$PY -m wct decode-rows --tracks "$TRACKS" --set test \
  --presence 0.5 --min-rows 8 --max-dx 16 --max-step 100 --jobs "$JOBS"
log "union"
$PY -m wct union-runs "$ROWNET" ${TRACER}__wct-full-prob_test__test --name ${UNION}__test --jobs "$JOBS"
log "select"
$PY -m wct select-submit --run ${UNION}__test --source probs:runs/kernels/wct-full/prob_test --workers "$JOBS" \
  --model $M.pkl --keep 0.25 --keep-mask 0.30 --twin-overlap 0.5 \
  --window-model ${M}__window_r025_m030.pkl --window-keep 0.5 \
  --add-model ${M}__add_new_r025_m030.pkl --add-keep "$ADD_KEEP"
log "done"
