#!/bin/bash
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m
W=$P/accept/work/place30
SHARD=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
PLACE=$P/dsdense/work/qual6/place/S302_draft.place
MODS=$P/iq1s/work/hs
TOOL=$W/bin/ram_t1_dynamic
DOCS=$(cat "$W/docs.txt")
CMD=(env VJ_SURVEY_DOCS="$DOCS" VJ_SURVEY_ARMS=full= VJ_IQ_SURVEY_SEC=90 VJ_IQ_PAUSE_SEC=0
  "$TOOL" --iq1m-ram "$SHARD" "$PLACE" "$MODS" "$W/in" "$W/out1" survey layer)
rm -rf "$W/out1"
python3 -I "$P/preflight.py" "${CMD[@]}"
VJ_LANE=accept VJ_BATCH=0 "$P/card.sh" \
  -d "Records expert choices for 33 held-out prose, code, chat and multilingual texts to compare expert memory placements on the CPU before choosing one" \
  -m "exact: route capture of 33 held-out diverse texts for placement miss study" \
  -c 0,1,2 -t 300 place30_cap1 -- "${CMD[@]}" 2>&1 | tail -n 150
