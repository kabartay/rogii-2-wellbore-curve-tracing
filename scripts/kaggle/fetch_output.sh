#!/usr/bin/env bash
# Download a finished kernel's output (unet.pt, prob_b12/, prob_test/, run.json, log) into runs/kernels/<slug>/.
#
# Usage: scripts/kaggle/fetch_output.sh <slug>      e.g. wct-smoke
# Then:  python -m wct evaluate --tracer component_paths --source probs:runs/kernels/<slug>/prob_b12 --set val60
set -euo pipefail
SLUG="$1"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="$ROOT/runs/kernels/$SLUG"
status="$(kaggle kernels status "muhakabartay/$SLUG" 2>/dev/null | grep -v -i outdated)"
echo "$status"
grep -q COMPLETE <<<"$status" || { echo "not complete; nothing fetched" >&2; exit 2; }
mkdir -p "$DEST"
kaggle kernels output "muhakabartay/$SLUG" -p "$DEST" -q 2>&1 | grep -v -i outdated || true
echo "b12 maps: $(ls "$DEST/prob_b12" 2>/dev/null | wc -l | tr -d ' '), test maps: $(ls "$DEST/prob_test" 2>/dev/null | wc -l | tr -d ' ')"
du -sh "$DEST"
