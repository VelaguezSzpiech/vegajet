#!/usr/bin/env bash
set -euo pipefail
export HOME=$HOME
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave40_results
source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh
PROSE_PROMPT="Explain why tensor parallelism requires an AllReduce."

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
    echo "  gpuq mode=$mode"
    if [ "$mode" != "managed" ]; then echo "ABORT: gpuq mode=$mode != managed" >&2; exit 4; fi
}

# 1. Raw M=1: VJ_DS41_ROUTER_SUPER=1 (597 -> 557 launches, won Card-0 14.98->13.64 us, 0 bit flips)
check_rig "W40_1_raw_router_super"
echo ">>> Running W40_1_raw_router_super"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_ROUTER_SUPER=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W40_1_raw_router_super.log" 2>&1
grep -E "pack run|launches/token" "$OUT_DIR/W40_1_raw_router_super.log" || true
sleep 10

# 2. Raw M=1: VJ_DS41_FUSE_QKV_RMS=1 (597 -> 557 launches, kills 40 full-CU barriers!)
check_rig "W40_2_raw_fuse_qkv_rms"
echo ">>> Running W40_2_raw_fuse_qkv_rms"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_FUSE_QKV_RMS=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W40_2_raw_fuse_qkv_rms.log" 2>&1
grep -E "pack run|launches/token" "$OUT_DIR/W40_2_raw_fuse_qkv_rms.log" || true
sleep 10

# 3. Raw M=1 LOSSLESS COMBO: ROUTER_SUPER + FUSE_QKV_RMS + CSA_FAST (597 -> 517 launches!)
check_rig "W40_3_raw_combo_517_csa_fast"
echo ">>> Running W40_3_raw_combo_517_csa_fast"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_ROUTER_SUPER=1 VJ_DS41_FUSE_QKV_RMS=1 VJ_DS41_CSA_FAST=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W40_3_raw_combo_517_csa_fast.log" 2>&1
grep -E "pack run|launches/token" "$OUT_DIR/W40_3_raw_combo_517_csa_fast.log" || true
sleep 10

# 4. Raw M=1 LONG-CTX CHECK (ctx 192+): CSA_FAST + 517 launches (tests 1.25-1.31x CSA win + 517 launches at -n 192!)
check_rig "W40_4_raw_517_n192_longctx"
echo ">>> Running W40_4_raw_517_n192_longctx"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_ROUTER_SUPER=1 VJ_DS41_FUSE_QKV_RMS=1 VJ_DS41_CSA_FAST=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W40_4_raw_517_n192_longctx.log" 2>&1
grep -E "pack run|launches/token" "$OUT_DIR/W40_4_raw_517_n192_longctx.log" || true

echo "=== WAVE-40 LIVE COMPLETE ==="
