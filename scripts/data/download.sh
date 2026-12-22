#!/usr/bin/env bash
# Download competition files into data/raw, one file at a time, skipping files already present.
# Each file comes from the hosts' Kaggle Dataset copy, or from the competition if that fails.
#
# Usage: scripts/data/download.sh <prefix> [<prefix> ...]
#   prefix: a top-level name or folder of the competition files, e.g. train_curves_b12.csv,
#           train_images_b12/, train_masks_b12/. The full file list is cached in data/raw/.files.csv.
# Env: JOBS (parallel downloads, default 2; Kaggle rate-limits bursts with HTTP 429, retried with backoff).
set -euo pipefail
COMP=rogii-2-wellbore-curve-tracing
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
RAW="$ROOT/data/raw"
LIST="$RAW/.files.csv"
JOBS="${JOBS:-2}"
mkdir -p "$RAW"

if [[ ! -s "$LIST" ]]; then
  token=""
  : > "$LIST.tmp"
  while :; do
    args=(competitions files "$COMP" --csv --page-size 200)
    [[ -n "$token" ]] && args+=(--page-token "$token")
    out="$(kaggle "${args[@]}" 2>/dev/null)" || true
    grep -v -e '^Warning' -e '^name,' -e '^Next Page Token' <<<"$out" | grep . >> "$LIST.tmp" || true
    token="$(sed -n 's/^Next Page Token = //p' <<<"$out")"
    [[ -z "$token" ]] && break
  done
  mv "$LIST.tmp" "$LIST"
fi

fetch_one() {
  local name="$1" raw="$2" comp="$3"
  local dest="$raw/$name" dir
  [[ -s "$dest" ]] && return 0
  dir="$(dirname "$dest")"
  mkdir -p "$dir"
  # The competition endpoint answers bursts with HTTP 429 for a long time; the hosts' dataset copies
  # (same files, same licence) are served separately. Try both, then back off and retry.
  local dataset=asimandia/rogii-wellbore-train attempt
  [[ "$name" == test_* || "$name" == sample_submission.csv || "$name" == metric* || "$name" == AGENTS.md ]] \
    && dataset=asimandia/rogii-wellbore-test
  for attempt in 1 2 3 4 5 6; do
    kaggle datasets download "$dataset" -f "$name" -p "$dir" -q >/dev/null 2>&1 && break
    kaggle competitions download "$comp" -f "$name" -p "$dir" -q >/dev/null 2>&1 && break
    [[ $attempt == 6 ]] && { echo "FAILED $name" >&2; return 1; }
    sleep $((attempt * 20))
  done
  local base; base="$(basename "$name")"
  if [[ -f "$dir/$base.zip" ]]; then
    unzip -oq "$dir/$base.zip" -d "$dir" && rm "$dir/$base.zip"
  fi
  [[ -s "$dest" ]] || { echo "MISSING $name" >&2; return 1; }
}
export -f fetch_one

for prefix in "$@"; do
  cut -d, -f1 "$LIST" | grep -E "^${prefix//./\\.}" || { echo "no file matches $prefix" >&2; exit 2; }
done | sort -u | xargs -P "$JOBS" -I{} bash -c 'fetch_one "$@"' _ {} "$RAW" "$COMP"
echo "done: $*"
