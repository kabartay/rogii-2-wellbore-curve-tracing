#!/usr/bin/env bash
# Runs a built RowNet kernel on an NVIDIA Brev GPU machine (owner's credit; the GCP twin is scripts/gcp/rows_job.sh).
#   bash ~/rows_job.sh SLUG
# Expects ~/kernels/SLUG/script.py and, for the first run, ~/.kaggle/kaggle.json (deleted after the download).
# Data and results live on the large disk (/ephemeral): /kaggle/input and /kaggle/working point there. Idempotent:
# packages and data are set up once (markers in $BIG/state).
set -euo pipefail
SLUG="$1"
BIG=/ephemeral/wct
sudo mkdir -p "$BIG" && sudo chown "$USER" "$BIG"
STATE=$BIG/state
mkdir -p "$STATE" "$BIG/data" "$BIG/out/$SLUG"
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
trap 'log "job failed (exit $?)"' ERR

if [ -f "$BIG/out/$SLUG/DONE" ]; then
  log "$SLUG already done"
  exit 0
fi
if [ ! -f "$STATE/packages" ]; then
  log "packages"
  command -v unzip >/dev/null || sudo apt-get install -y -q unzip
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ~/.local/bin/uv venv --python 3.12 "$BIG/venv"
  # The machine's driver supports CUDA 12.8; PyPI's torch is built for 13.0 and would silently train on the CPU.
  ~/.local/bin/uv pip install -q --python "$BIG/venv/bin/python" "torch==2.11.0" torchvision \
    --index-url https://download.pytorch.org/whl/cu128
  ~/.local/bin/uv pip install -q --python "$BIG/venv/bin/python" numpy scipy pandas pillow kaggle timm six
  ~/.local/bin/uv pip freeze --python "$BIG/venv/bin/python" > "$BIG/out/pip_freeze.txt"
  touch "$STATE/packages"
fi
if [ ! -f "$STATE/data" ]; then
  if [ ! -f ~/.kaggle/kaggle.json ]; then
    log "no training data and no Kaggle token"
    exit 2
  fi
  log "download asimandia/rogii-wellbore-train (about 91 GB)"
  mkdir -p "$BIG/dl"
  until "$BIG/venv/bin/kaggle" datasets download asimandia/rogii-wellbore-train -p "$BIG/dl"; do
    log "download refused (Kaggle limits bursts); next try in 5 min"
    sleep 300
  done
  rm -f ~/.kaggle/kaggle.json
  log "unpack training images and curves (no masks); token deleted"
  unzip -q -n "$BIG/dl/rogii-wellbore-train.zip" 'train_curves_*.csv' 'train_images_b*' -d "$BIG/data"
  rm -f "$BIG/dl/rogii-wellbore-train.zip"
  touch "$STATE/data"
  log "data ready; $(du -sh "$BIG/data" | cut -f1)"
fi
sudo mkdir -p /kaggle && sudo chown "$USER" /kaggle
ln -sfn "$BIG/data" /kaggle/input
ln -sfn "$BIG/out/$SLUG" /kaggle/working
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
"$BIG/venv/bin/python" -c "import torch; assert torch.cuda.is_available(), 'no usable GPU'"
log "run $SLUG"
"$BIG/venv/bin/python" ~/kernels/"$SLUG"/script.py
touch "$BIG/out/$SLUG/DONE"
log "done"
