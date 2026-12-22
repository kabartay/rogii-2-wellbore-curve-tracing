#!/usr/bin/env bash
# D54 chain (2026-12-19), run from the Mac after rows_job.sh and test_data.sh finished on Brev `wct-gpu`: RowNet
# tracks for b12 and test on the L40 (training venv; a separate venv gave CUDNN_STATUS_NOT_INITIALIZED), copy back,
# check SHA-256 and track counts, check the Kaggle token folders are empty, delete the machine, then decode, run the
# b12 selection against D53 and build the test zip on the Mac. Exit 4: weights SHA-256 mismatch; 5: tracks
# incomplete (the machine is kept: delete it by hand once the files are safe).
cd "$(dirname "$0")/../.." || exit 1
K=wct-rows-v3-final; D=rownet_p050_dx16_r8_s100__; O=/ephemeral/wct/out/$K; L=runs/kernels/$K
S="ssh -o BatchMode=yes -o ConnectTimeout=30 -n wct-gpu"
log() { echo "[$(date -u +%H:%M)] $*"; }
log "training done and test data ready: tracks on the L40"
for s in b12 test; do
  $S "cd ~/code && WCT_DATA=/ephemeral/wct/data /ephemeral/wct/venv/bin/python -m wct predict-rows --weights $O/rownet.pt --set $s --flip --device cuda --threads 8 --out /ephemeral/wct/tracks/tracks_$s > ~/predict_$s.log 2>&1; tail -1 ~/predict_$s.log" 2>/dev/null
done
log "copy back"
mkdir -p $L $L-cuda-flip
scp -q "wct-gpu:$O/*" $L/; scp -q wct-gpu:job.log $L/job.log
$S "cd /ephemeral/wct/tracks && tar -cf - tracks_b12 tracks_test" 2>/dev/null | tar -xf - -C $L-cuda-flip
R=$($S "sha256sum $O/rownet.pt" 2>/dev/null | cut -d' ' -f1); W=$(shasum -a 256 $L/rownet.pt | cut -d' ' -f1)
[ "$R" = "$W" ] || { log "sha mismatch"; exit 4; }
nb=$(find $L-cuda-flip/tracks_b12 -name '*.npz' | wc -l); nt=$(find $L-cuda-flip/tracks_test -name '*.npz' | wc -l)
log "weights sha256 match; tracks b12 $nb, test $nt"
[ "$nb" -eq 415 ] && [ "$nt" -eq 1000 ] || { log "tracks incomplete; machine kept"; exit 5; }
log "tokens: $($S 'ls -A ~/.kaggle ~/.kaggle-test 2>&1 | tr "\n" " "' 2>/dev/null)"
brev delete wct-gpu 2>&1 | tail -1; log "wct-gpu deleted"
.venv/bin/python -c "import json;r=json.load(open('$L/run.json'));print(r.get('train',r).get('held_out', '') if isinstance(r,dict) else '')" 2>/dev/null | cut -c1-300
log "decode b12"
nice .venv/bin/python -m wct decode-rows --tracks $L-cuda-flip/tracks_b12 --set b12 --presence 0.5 --min-rows 8 --max-dx 16 --max-step 100 --jobs 3 | tail -1
.venv/bin/python -m wct compare ${D}$K-cuda-flip-tracks_b12__b12 ${D}wct-rows-v3-more-mps-flip-tracks_b12__b12
log "selection"
nice bash scripts/models/selection_b12.sh ${D}$K-cuda-flip-tracks_b12__b12 union_v3f_dx16 union_v3m_dx16__b12__wan_t030 3 > logs/v3f_selection_2026-12-19.log 2>&1
tail -4 logs/v3f_selection_2026-12-19.log
ADD=$(grep -oE "chosen 0\.[0-9]+: stored as run union_v3f_dx16__b12__wan" logs/v3f_selection_2026-12-19.log | grep -oE "0\.[0-9]+" | head -1)
log "test zip, add from $ADD"
DEVICE=cuda nice bash scripts/models/v3_long_test_zip.sh 3 $K union_v3f_dx16 "$ADD" > logs/v3f_test_zip_2026-12-19.log 2>&1
tail -4 logs/v3f_test_zip_2026-12-19.log
log "done"
