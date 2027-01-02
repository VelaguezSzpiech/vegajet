#!/usr/bin/env bash
set -euo pipefail
P=/srv/dev/projects/ds41-iq1m
IQ=$P/flow/work/iq_prefill_decode_cur
MOD=$P/main/work/step/g1/mod
GGUF=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
PLACE=$P/iq1s/work/place/S302.place
IN=$P/main/work/t26/in26/fit-code.in
POS=${1:-16}
OVERLAP=${2:-1}
EXTRA=${3:-}
env VJ_IQ_VERIFY_FLOW=1 VJ_FLOW_SHARED_OVERLAP="$OVERLAP" $EXTRA "$IQ" --verify-sweep "$GGUF" "$PLACE" "$MOD" "$IN" "$POS"
