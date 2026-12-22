#!/usr/bin/env bash
# Presence x min_rows screen of RowNet decoding (OpenSpec row-decode-tuning).
#   decode_grid.sh decode            stage 1: decode and score every grid point unfiltered (b12)
#   decode_grid.sh union <p> <r>     stage 2: D24 pipeline on one point (union, classifier, twin suppression screen)
# p is presence as decode-rows takes it (0.4), r is min_rows. Workers: WCT_JOBS (default 3).
# Stage 1 grid: PRESENCES and MIN_ROWS (space-separated) override the defaults below.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
JOBS=${WCT_JOBS:-3}
TRACKS=runs/kernels/wct-rows-v1-mps-flip/tracks_b12
MASK=colour_agglo_100_m1000_cl_hw9_nb_np__wct-full-prob_b12__b12
PROB=runs/kernels/wct-full/prob_b12
D24=union_flip_d20base__b12__nms_t025_o050

decode() {  # decode <presence> <min_rows>
  nice $PY -m wct decode-rows --tracks "$TRACKS" --set b12 --presence "$1" --min-rows "$2" --max-step 100 --jobs "$JOBS"
}

run_name() {  # run_name <presence> <min_rows>
  printf 'rownet_p%03d_dx6_r%d_s100__wct-rows-v1-mps-flip-tracks_b12__b12' "$(echo "$1*100/1" | bc)" "$2"
}

case "${1:-}" in
  decode)
    for p in ${PRESENCES:-0.35 0.40 0.50 0.60 0.70}; do
      for r in ${MIN_ROWS:-4 8 16}; do
        [ -f "runs/$(run_name $p $r)/scores.json" ] && continue
        echo "== presence $p min_rows $r"; decode $p $r
      done
    done ;;
  union)
    p=$2; r=$3; run=$(run_name "$p" "$r")
    [ -f "runs/$run/scores.json" ] || decode "$p" "$r"
    name=$(printf 'union_p%03d_r%d__b12' "$(echo "$p*100/1" | bc)" "$r")
    [ -f "runs/$name/scores.json" ] || nice $PY -m wct union-runs "$run" "$MASK" --name "$name" --jobs "$JOBS"
    nice $PY scripts/analysis/curve_classifier.py "$name" "$PROB" "$D24" "$JOBS"
    nice $PY scripts/analysis/union_screen.py "$name" "$PROB" "$JOBS" ;;
  *) echo "usage: $0 decode | union <presence> <min_rows>" >&2; exit 2 ;;
esac
