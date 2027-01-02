#!/usr/bin/env bash
# Single post-reboot 40L DeepSeek-V4.1-Flash-1214 (Recipe D + Real 203 GB Engram) launch script.
# Run AFTER host reboot once gpuq is back in "managed" mode and all 3 MI50s report healthy temps.
set -euo pipefail

BIN=/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/vegajet
MODEL=$MNT/ai-active/models/deepseek/v4.1-flash-1214-recipe-d
ENGRAM_HASH=/srv/dev-bulk/vj-ds41-swarm/repo/tests/data/engram_hash_tables.bin
RUNDIR=/srv/dev-bulk/vj-ds41-swarm/runs/post-reboot-$(date +%Y%m%d-%H%M%S)
mkdir -p "$RUNDIR"

echo "=== 1. Hardware & gpuq Preflight ==="
HOME=$HOME gpuq status
amd-smi metric --temperature --power --ecc | grep -E "GPU:|EDGE:|HOTSPOT:|MEM:|SOCKET_POWER:|UNCORRECTABLE|DEFERRED"
MODE=$(HOME=$HOME gpuq status | python3 -c 'import json,sys; print(json.load(sys.stdin).get("mode",""))')
if [ "$MODE" != "managed" ]; then
  echo "ABORT: gpuq mode is '$MODE' (expected 'managed')." >&2
  exit 1
fi

COMMON_ENV=(
  VJ_ENGRAM_HASH_TABLES="$ENGRAM_HASH"
  VJ_DS41_ENGRAM_T0=1
  VJ_DS41_WOA_FP8=1
  VJ_DS41_WOA_TP3=1
  VJ_DS41_WOA_37V=0
  VJ_DS41_K7_MOE=1
  VJ_DS41_ROUTER_DPP=1
  VJ_DS41_TRUNK_GEMV=1
  VJ_DS41_HC_FUSED=1
  VJ_DS41_ROUTER_GEMV=1
  VJ_DS41_RMS_QUANT=1
  VJ_DS41_CSA_SPLITKV=1
  VJ_DS41_RMS_PAIR=1
  VJ_DS41_K7_HC_POST=1
  VJ_DS41_RING_FUSE=1
  VJ_DS41_ROPE_FUSE=1
  VJ_DS41_FUSE_QKV=1
  VJ_DS41_FUSE_ROPE_RING=1
  VJ_DS41_FAST_HEAD=1
  VJ_AQL_PREBAKED=1
)

echo "=== 2. Live 40L Raw M=1 (v10 baseline + w9-fuse-k7-quant-and-rms: -80 launches -> 616) ==="
HOME=$HOME VJ_ALLOW_GPU=1 gpuq run --cards 0,1,2 --max-sec 300 -- \
  env "${COMMON_ENV[@]}" VJ_DS41_DSPARK=0 VJ_DS41_K7_FUSE_Q=1 VJ_DS41_FUSE_WO_Q=1 VJ_DS41_TAG_MRI=0 \
  "$BIN" bench "$MODEL" --tp 3 --ctx 512 -n 32 --sweep 2 --raw --prompt "The capital of France is" \
  > "$RUNDIR/01-40l-raw-v11.log" 2>&1
grep -E "pack run|tok/s|dispatches/tok|weights=" "$RUNDIR/01-40l-raw-v11.log" | tail -n 10
sleep 5

echo "=== 3. Live 40L Raw M=1 + Move 2 (VJ_DS41_FUSE_BOUNDARY=1, if merged) ==="
if "$BIN" --help >/dev/null 2>&1; then
  HOME=$HOME VJ_ALLOW_GPU=1 gpuq run --cards 0,1,2 --max-sec 300 -- \
    env "${COMMON_ENV[@]}" VJ_DS41_DSPARK=0 VJ_DS41_K7_FUSE_Q=1 VJ_DS41_FUSE_WO_Q=1 \
        VJ_DS41_FUSE_BOUNDARY=1 VJ_DS41_TAG_MRI=0 \
    "$BIN" bench "$MODEL" --tp 3 --ctx 512 -n 32 --sweep 2 --raw --prompt "The capital of France is" \
    > "$RUNDIR/02-40l-raw-boundary.log" 2>&1
  grep -E "pack run|tok/s|dispatches/tok|weights=" "$RUNDIR/02-40l-raw-boundary.log" | tail -n 10
  sleep 5
fi

echo "=== 4. Live 40L 3-Layer DSpark (VJ_DS41_DSPARK=1 + VEGAJET_DS41_VERIFY=4 + VEGAJET_SPEC_CASCADE=1) ==="
HOME=$HOME VJ_ALLOW_GPU=1 gpuq run --cards 0,1,2 --max-sec 300 -- \
  env "${COMMON_ENV[@]}" VJ_DS41_DSPARK=1 VJ_DS41_K7_FUSE_Q=1 VJ_DS41_FUSE_WO_Q=1 \
      VEGAJET_DS41_VERIFY=4 VEGAJET_SPEC_CASCADE=1 \
  "$BIN" bench "$MODEL" --tp 3 --ctx 512 -n 48 --sweep 2 --raw --prompt "The capital of France is" \
  > "$RUNDIR/03-40l-dspark-m4.log" 2>&1
grep -E "VEGAJET_DS41_VERIFY|spec_cascade|pack run|tok/s|dispatches/tok|weights=" "$RUNDIR/03-40l-dspark-m4.log" | tail -n 15

echo "=== DONE! Full logs in $RUNDIR ==="
