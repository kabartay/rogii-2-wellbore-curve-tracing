#!/usr/bin/env bash
# Runs a built RowNet kernel on a rented VM: GCP (wct.adapters.gcp_vm; CLAUDE.md, section GCP) or NVIDIA Brev.
#   bash ~/rows_job.sh SLUG [stop]
# Idempotent: packages and data are set up once (markers in ~/state); a rerun after a spot stop resumes training from
# ~/out/SLUG/train_state.pt (the kernel does that itself). With "stop" the VM shuts down when the run is done; its
# disk and results stay until the VM is deleted.
set -euo pipefail
SLUG="$1"
STOP="${2:-}"
STATE=~/state
mkdir -p "$STATE" ~/data ~/out/"$SLUG"
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
trap 'log "job failed (exit $?)"' ERR

if [ -f ~/out/"$SLUG"/DONE ]; then
  log "$SLUG already done"
  exit 0
fi
if [ ! -f "$STATE/packages" ]; then
  log "packages"
  command -v unzip >/dev/null || sudo apt-get install -y -q unzip
  python3 -m venv ~/venv
  ~/venv/bin/pip install -q --upgrade pip
  ~/venv/bin/pip install -q "torch==2.11.0" numpy scipy pandas pillow kaggle timm
  ~/venv/bin/pip freeze > ~/out/pip_freeze.txt
  touch "$STATE/packages"
fi
if [ ! -f "$STATE/data" ]; then
  if [ ! -f ~/.kaggle/kaggle.json ]; then
    log "no training data and no Kaggle token: push with --kaggle-token first"
    exit 2
  fi
  log "download asimandia/rogii-wellbore-train (about 91 GB)"
  mkdir -p ~/dl
  ~/venv/bin/kaggle datasets download asimandia/rogii-wellbore-train -p ~/dl
  log "unpack training images and curves (no masks)"
  unzip -q -n ~/dl/rogii-wellbore-train.zip 'train_curves_*.csv' 'train_images_b0*' 'train_images_b1[01]/*' -d ~/data
  rm -f ~/dl/rogii-wellbore-train.zip ~/.kaggle/kaggle.json
  touch "$STATE/data"
  log "data ready, token deleted; $(du -sh ~/data | cut -f1)"
fi
sudo mkdir -p /kaggle
sudo chown "$USER" /kaggle
ln -sfn ~/data /kaggle/input
ln -sfn ~/out/"$SLUG" /kaggle/working
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
log "run $SLUG"
~/venv/bin/python ~/kernels/"$SLUG"/script.py
touch ~/out/"$SLUG"/DONE
log "done"
if [ "$STOP" = "stop" ]; then
  sudo shutdown -h now
fi
