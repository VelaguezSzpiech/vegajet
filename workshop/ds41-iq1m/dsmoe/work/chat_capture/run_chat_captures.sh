#!/bin/bash
# Long-running chat route capture for dsmoe. Start as a user service so it survives a round.
# Queues one three-card capture at a time through card.sh; card.sh refuses while clmega/clint wait.
set -u
R=/srv/dev/projects/ds41-iq1m
cd "$R/dsmoe/work" || exit 1
SHARD=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
TOOL=/srv/dev/projects/ds41-iq1m/dsdense/work/qual6/build/ram_t1_decode
PLACE=/srv/dev/projects/ds41-iq1m/dsdense/work/qual6/place/S302_draft.place
MODS=/srv/dev/projects/ds41-iq1m/iq1s/work/hs

queued() {
  gpuq status 2>/dev/null | python3 -c "
import json,sys
try: jobs=json.load(sys.stdin)['jobs']
except Exception: sys.exit(0)
sys.exit(0 if any(j.get('purpose','')=='lane-dsmoe-chat_cap$1' and j.get('state') in ('waiting','reserved') for j in jobs) else 1)"
}

wait_and_run() {
  local label=$1 desc=$2 kind=$3 indir=$4 outdir=$5
  local log="$R/dsmoe/work/cards/chat_cap${label}.log"
  while true; do
    if [ -s "$outdir/all.trace" ] && grep -q 'T1 capture complete' "$log" 2>/dev/null; then
      echo "chat capture $label already complete"; return 0
    fi
    if queued "$label"; then echo "chat capture $label already queued; waiting"; sleep 30; continue; fi
    if [ -e "$log" ]; then
      echo "chat capture $label log exists but not complete: $log"; return 2
    fi
    env VJ_DESC="$desc" "$R/card.sh" -c 0,1,2 -t 300 -m "$kind" "chat_cap${label}" -- \
      env VJ_IQ_SURVEY_SEC=135 VJ_IQ_PAUSE_SEC=3 "$TOOL" \
      --iq1m-ram "$SHARD" "$PLACE" "$MODS" "$indir" "$outdir" survey layer
    local rc=$?
    if [ "$rc" -eq 5 ] || [ "$rc" -eq 4 ] || [ "$rc" -eq 3 ]; then
      echo "chat capture $label card.sh refused rc=$rc; retry"; sleep 30; continue
    fi
    echo "chat capture $label card.sh returned rc=$rc"
    if [ "$rc" -eq 0 ] && grep -q 'T1 capture complete' "$log"; then return 0; fi
    return "$rc"
  done
}

wait_and_run A \
  "Records expert choices for English and German kitchen, travel, moving, baking and apartment chats to plan expert memory." \
  "trace: recording expert routes of new everyday chat dialogues for placement refit" \
  "$R/dsmoe/work/chat_capture/qinA" "$R/dsmoe/work/chat_capture/outA" || exit $?
sleep 4
wait_and_run B \
  "Collects expert choices from everyday email, weekend, appointment, seaside trip and bicycle repair dialogues for placement." \
  "trace: collecting expert route traces from the remaining everyday English and German dialogues" \
  "$R/dsmoe/work/chat_capture/qinB" "$R/dsmoe/work/chat_capture/outB" || exit $?
sleep 4
/usr/bin/python3 "$R/dsmoe/work/chat_place/refit.py"
