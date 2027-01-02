#!/usr/bin/env bash
set -euo pipefail
export HOME=$HOME
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave43d_live
mkdir -p "$OUT_DIR"
source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh

REPEAT_PROMPT="Repeat the exact line 'status=ok worker=ds41_mi50_tp3_verify_fast_path latency_ms=12.4 tokens=192' twenty times verbatim, one per line, with no extra text."
CHAT_PROMPT="Write a concise, bug-free Python function that merges overlapping half-open intervals [start, end) and explain its time complexity."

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

# 1. Diverse-Chat Neural DSpark M=4 with promoted GU_COMPACT=1 + ULTRA_V2=1 + VRAM_KERNARG=1 (vs W43A_1: 66.36 tok/s, 31.24 ms/verify, 3.81 ms/draft, 563 B)
check_rig "W42B_2_dspark_chat_gu_compact"
echo ">>> Running W42B_2_dspark_chat_gu_compact"
env VJ_DS41_DSPARK=1 \
    VJ_DS41_DSPARK_W4_MTP=0 VJ_DS41_DSPARK_HEAD_Q2=0 \
    VEGAJET_DSPARK_MAX_EXPERTS=3 VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VEGAJET_DS41_VERIFY=4 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=1 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_DOWN_V4=1 \
    VJ_SPEC_PROF=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 420 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W42B_2_dspark_chat_gu_compact.log" 2>&1
grep -E "dspark_prof|spec_prof|pack run|compact" "$OUT_DIR/W42B_2_dspark_chat_gu_compact.log" | tail -n 14 || true
sleep 10

# 2. FAST_PREFILL 17/17 coexistence with VEGAJET_DS41_VERIFY=6 + promoted GU_COMPACT=1 (vs W42B_1: prefill 728.7 ms, decode 156.62 tok/s, 513 B!)
check_rig "W43D_1_fast_prefill_with_verify6"
echo ">>> Running W43D_1_fast_prefill_with_verify6"
env VJ_DS41_FAST_PREFILL=1 \
    VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_SPEC_PROF=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 420 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$REPEAT_PROMPT" \
    > "$OUT_DIR/W43D_1_fast_prefill_with_verify6.log" 2>&1
grep -E "pack run|spec_prof|fast prefill|prefill" "$OUT_DIR/W43D_1_fast_prefill_with_verify6.log" | tail -n 16 || true

echo "=== WAVE-43D LIVE COMPLETE ==="
