#!/usr/bin/env bash
set -euo pipefail
export HOME=$HOME
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave42a_raw_live
source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh

PROSE_PROMPT="Explain why tensor parallelism requires an AllReduce."
REPEAT_PROMPT="Repeat the exact line 'status=ok worker=ds41_mi50_tp3_verify_fast_path latency_ms=12.4 tokens=192' twenty times verbatim, one per line, with no extra text."

check_rig() {
    local label="$1"
    echo "=== [PRE-RUN GUARD: $label] ==="
    for c in 1 2 3; do
        local t ue de
        t=$(cat /sys/class/drm/card$c/device/hwmon/hwmon*/temp3_input 2>/dev/null || echo 999000)
        local tc=$((t / 1000))
        ue=$(awk '/^ue:/{print $2}' /sys/class/drm/card$c/device/ras/umc_err_count 2>/dev/null || echo 99)
        de=$(awk '/^de:/{print $2}' /sys/class/drm/card$c/device/ras/umc_err_count 2>/dev/null || echo 99)
        echo "  card$c: TMem=${tc}C ue=${ue} de=${de}"
        if [ "$tc" -ge 70 ]; then echo "ABORT: card$c TMem=${tc}C >= 70C!" >&2; exit 2; fi
        if [ "$ue" -ne 0 ] || [ "$de" -ne 0 ]; then echo "ABORT: card$c RAS ue=${ue} de=${de}!" >&2; exit 3; fi
    done
    local mode
    mode=$(HOME=$HOME gpuq status | python3 -c "import sys,json; print(json.load(sys.stdin)['mode'])")
    echo "  gpuq mode=$mode | load=$(awk '{print $1}' /proc/loadavg)"
    if [ "$mode" != "managed" ]; then echo "ABORT: gpuq mode=$mode != managed" >&2; exit 4; fi
}

# 1. Raw M=1: RAW_650GBS + CSA_FAST + VRAM_KERNARG=1 (vs 70.06 tok/s, 218 B)
check_rig "W42A_1_raw_650gbs"
echo ">>> Running W42A_1_raw_650gbs"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_VRAM_KERNARG=1 VJ_DS41_CSA_FAST=1 \
    VJ_DS41_RAW_650GBS=1 VJ_DS41_RAW_MEGA_FUSE=0 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W42A_1_raw_650gbs.log" 2>&1
grep -E "pack run|launches/token|VJ_VRAM_KERNARG|RAW_650|RAW_MEGA" "$OUT_DIR/W42A_1_raw_650gbs.log" | tail -n 10 || true
sleep 10

# 2. Raw M=1: RAW_650GBS + RAW_MEGA_FUSE (397 launches!) + CSA_FAST + VRAM_KERNARG=1
check_rig "W42A_2_raw_650gbs_mega397"
echo ">>> Running W42A_2_raw_650gbs_mega397"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_VRAM_KERNARG=1 VJ_DS41_CSA_FAST=1 \
    VJ_DS41_RAW_650GBS=1 VJ_DS41_RAW_MEGA_FUSE=1 \
    VJ_DS41_ROUTER_SUPER=1 VJ_DS41_FUSE_QKV_RMS=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W42A_2_raw_650gbs_mega397.log" 2>&1
grep -E "pack run|launches/token|VJ_VRAM_KERNARG|RAW_650|RAW_MEGA" "$OUT_DIR/W42A_2_raw_650gbs_mega397.log" | tail -n 10 || true
sleep 10

# 3. Raw M=1: RAW_MEGA_FUSE (397 launches!) WITHOUT RAW_650GBS (in case raw_down slows down)
check_rig "W42A_3_raw_mega397_only"
echo ">>> Running W42A_3_raw_mega397_only"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_VRAM_KERNARG=1 VJ_DS41_CSA_FAST=1 \
    VJ_DS41_RAW_650GBS=0 VJ_DS41_RAW_MEGA_FUSE=1 \
    VJ_DS41_ROUTER_SUPER=1 VJ_DS41_FUSE_QKV_RMS=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W42A_3_raw_mega397_only.log" 2>&1
grep -E "pack run|launches/token|VJ_VRAM_KERNARG|RAW_650|RAW_MEGA" "$OUT_DIR/W42A_3_raw_mega397_only.log" | tail -n 10 || true
sleep 10

# 4. M=6 Verify with FIXED kfd_runtime.cpp WC readback + VJ_VRAM_KERNARG=1 (vs 143.99 tok/s, 513 B)
check_rig "W42A_4_m6_verify_vram_kernarg_fixed"
echo ">>> Running W42A_4_m6_verify_vram_kernarg_fixed"
env VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_VRAM_KERNARG=1 VJ_SPEC_PROF=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$REPEAT_PROMPT" \
    > "$OUT_DIR/W42A_4_m6_verify_vram_kernarg_fixed.log" 2>&1
grep -E "pack run|spec_prof|spec_cascade|VJ_VRAM_KERNARG" "$OUT_DIR/W42A_4_m6_verify_vram_kernarg_fixed.log" | tail -n 10 || true

echo "=== WAVE-42A LIVE COMPLETE ==="
