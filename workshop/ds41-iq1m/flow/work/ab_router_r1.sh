#!/usr/bin/env bash
set -euo pipefail
POS="${1:-16}"
shift || true
MOD="${MOD:-/srv/dev/projects/ds41-iq1m/flow/work/rf/mod_v1}"
BIN="/srv/dev/projects/ds41-iq1m/flow/work/iq_prefill_decode_cur"
GGUF="/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf"
PLACE="/srv/dev/projects/ds41-iq1m/iq1s/work/place/S302.place"
INPUT="/srv/dev/projects/ds41-iq1m/main/work/t26/in26/fit-code.in"
wait_ram() {
  for _ in $(seq 1 40); do
    local avail
    avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    if (( avail >= 41 )); then return 0; fi
    sleep 3
  done
  echo "WARN: MemAvailable stayed below 41 GiB"
}
echo "=== ARM 0: BASELINE VJ_FLOW_ROUTER_R1=0 VJ_FLOW_ROUTER_ROW1=0 POS=$POS MOD=$MOD EXTRA=$* ==="
wait_ram
env VJ_IQ_VERIFY_FLOW=1 VJ_IQ_EXACT=1 VJ_FLOW_CHAIN_TIMING=1 VJ_FLOW_ROUTER_R1=0 VJ_FLOW_ROUTER_ROW1=0 "$@" \
  "$BIN" --no-fallback --verify-sweep "$GGUF" "$PLACE" "$MOD" "$INPUT" "$POS"
echo "=== SLEEP 6s FOR KFD VRAM DRAIN ==="
sleep 6
echo "=== ARM 1: CANDIDATE VJ_FLOW_ROUTER_R1=1 VJ_FLOW_ROUTER_ROW1=1 POS=$POS MOD=$MOD EXTRA=$* ==="
wait_ram
env VJ_IQ_VERIFY_FLOW=1 VJ_IQ_EXACT=1 VJ_FLOW_CHAIN_TIMING=1 VJ_FLOW_ROUTER_R1=1 VJ_FLOW_ROUTER_ROW1=1 "$@" \
  "$BIN" --no-fallback --verify-sweep "$GGUF" "$PLACE" "$MOD" "$INPUT" "$POS"
