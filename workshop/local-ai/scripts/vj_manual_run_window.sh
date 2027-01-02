#!/usr/bin/env bash
# Supervised VegaJet MANUAL_RUN window (session hermes-vj-1201, 2026-12-01). Run INSIDE a gpuq window:
#   gpuq run --session hermes-vj-1201 --purpose "..." --max-sec 18000 -- bash ~/local-ai/scripts/vj_manual_run_window.sh
# Starts ops/rig_jobs/MANUAL_RUN.sh in its own process group and vj_ras_watch.py on that group
# (stop on any UE/DE/bad page/amdgpu fault; CEs logged). Logs under /data/vegajet. No power/clock/fan changes.
set -uo pipefail
export VEGAJET_MODEL_PATH=$MNT/ai-active/LocalAI/models/ornith122b-ad-d4/Ornith-122B-AD-D4.gguf
export VEGAJET_ROCM_PATH=$MNT/coding/opt/therock-7.12
REPO=$HOME/src/vegajet
STAMP=$(date +%Y%m%dT%H%M%S)
LOG=/data/vegajet/manual_run-$STAMP.log
RAS=/data/vegajet/ras_watch-$STAMP.log
[[ -s $VEGAJET_MODEL_PATH ]] || { echo "model missing: mount $MNT/ai-active"; exit 2; }
[[ -e $HOME/local-ai/run/TRIPPED ]] && { echo "guard latch run/TRIPPED present; not starting"; exit 2; }
systemctl is-active --quiet mi50-guard || { echo "mi50-guard not active; not starting"; exit 2; }
cd "$REPO"
setsid bash ops/rig_jobs/MANUAL_RUN.sh > "$LOG" 2>&1 &
MR=$!
sleep 1
python3 "$HOME/local-ai/scripts/vj_ras_watch.py" --pgid "$MR" --log "$RAS" &
W=$!
wait "$MR"; RC=$?
wait "$W"; WRC=$?
echo "MANUAL_RUN rc=$RC ras_watch rc=$WRC log=$LOG ras=$RAS"
tail -n 60 "$LOG"
exit "$RC"
