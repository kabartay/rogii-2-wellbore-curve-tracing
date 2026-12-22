#!/usr/bin/env bash
# Builds and scores the selection stage (DESIGN D33, D34, D38) on b12 for one RowNet decoding: union with the mask
# curves, curve classifier, per-source thresholds, window cut and per-window addition. Each step's models land in
# runs/models/<union>*.pkl, where `python -m wct select-submit` reads them.
#   scripts/models/selection_b12.sh ROWNET_RUN UNION [REFERENCE_RUN] [JOBS]
#   e.g. scripts/models/selection_b12.sh \
#     rownet_p050_dx16_r8_s100__wct-rows-v1-ft2-mps-flip-tracks_b12__b12 union_ft2_dx16 union_ft_dx16__b12__wan_t040
# REFERENCE_RUN is the run every step is compared with (default: the RowNet decoding itself).
set -euo pipefail
cd "$(dirname "$0")/../.."
ROWNET_RUN="$1"
UNION="$2__b12"
REFERENCE="${3:-$ROWNET_RUN}"
JOBS="${4:-3}"
MASKS=colour_agglo_100_m1000_cl_hw9_nb_np__wct-full-prob_b12__b12
PROBS=runs/kernels/wct-full/prob_b12
PY=.venv/bin/python
KEEP=0.25 KEEP_MASK=0.30 OVERLAP=0.5 # D33's thresholds, fixed for the window models
log() { echo "[$(date -u +%H:%M)] $*"; }

log "union"
$PY -m wct union-runs "$ROWNET_RUN" "$MASKS" --name "$UNION" --jobs "$JOBS"
log "curve classifier"
$PY scripts/analysis/curve_classifier.py "$UNION" "$PROBS" "$REFERENCE" "$JOBS"
log "per-source thresholds"
$PY scripts/analysis/source_thresholds.py "$UNION" "$PROBS" "$OVERLAP" "$JOBS"
log "window cut"
$PY scripts/analysis/window_classifier.py "$UNION" "$PROBS" "$KEEP" "$KEEP_MASK" "$OVERLAP" "$JOBS"
log "window addition"
$PY scripts/analysis/window_add.py "$UNION" "$PROBS" "$KEEP" "$KEEP_MASK" "$OVERLAP" "$JOBS" --labels new --save
log "against $REFERENCE"
for run in runs/"$UNION"__wan_t*; do
  $PY -m wct compare "$(basename "$run")" "$REFERENCE"
done
log "done"
