#!/usr/bin/env bash
set -euo pipefail
export HOME=$HOME
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave39b_results
source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh

CHAT_PROMPT="Write a concise, bug-free Python function that merges overlapping half-open intervals [start, end) and explain its time complexity."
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
    echo "  gpuq mode=$mode"
    if [ "$mode" != "managed" ]; then echo "ABORT: gpuq mode=$mode != managed" >&2; exit 4; fi
}

# 1. M=6 Verify FIXED (dense_v4 + co-loaded v3 narrow dual = 389 M-token steps + TEMPLATE_CACHE) vs 141.23 tok/s
check_rig "W39B_1_m6_dense_v4_v3dual_tcache"
echo ">>> Running W39B_1_m6_dense_v4_v3dual_tcache"
env VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_DENSE_V4=1 VJ_DS41_VERIFY_TEMPLATE_CACHE=1 VJ_DS41_VERIFY_HC_SUPER=0 \
    VJ_SPEC_PROF=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$REPEAT_PROMPT" \
    > "$OUT_DIR/W39B_1_m6_dense_v4_v3dual_tcache.log" 2>&1
grep -E "VEGAJET_DS41_VERIFY|spec_prof|spec_cascade|pack run" "$OUT_DIR/W39B_1_m6_dense_v4_v3dual_tcache.log" | tail -n 12 || true
sleep 10

# 2. Diverse-Chat Neural DSpark M=4 FIXED (DOWN_V4 + DENSE_V4 + TEMPLATE_CACHE + EVICT + AcceptMoE)
check_rig "W39B_2_dspark_chat_evict_acceptmoe_fixed"
echo ">>> Running W39B_2_dspark_chat_evict_acceptmoe_fixed"
env VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_W4_MTP=0 VJ_DS41_DSPARK_HEAD_Q2=0 \
    VEGAJET_DSPARK_MAX_EXPERTS=3 VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VEGAJET_DS41_VERIFY=4 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=1 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_DENSE_V4=1 VJ_DS41_VERIFY_DOWN_V4=1 VJ_DS41_VERIFY_TEMPLATE_CACHE=1 \
    VJ_DS41_ACCEPTMOE=1 VJ_DS41_ACCEPTMOE_BETA=0.5 \
    VJ_DS41_EVICT=1 VJ_DS41_EVICT_MAX_K=3 \
    VJ_SPEC_PROF=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W39B_2_dspark_chat_evict_acceptmoe_fixed.log" 2>&1
grep -E "VEGAJET_DS41_VERIFY|dspark_prof|spec_prof|spec_cascade|pack run" "$OUT_DIR/W39B_2_dspark_chat_evict_acceptmoe_fixed.log" | tail -n 12 || true
sleep 10

# 3. Diverse-Chat Neural DSpark M=4 LOSSLESS FIXED (DOWN_V4 + DENSE_V4 + TEMPLATE_CACHE) vs 59.73 tok/s
check_rig "W39B_3_dspark_chat_lossless_fixed"
echo ">>> Running W39B_3_dspark_chat_lossless_fixed"
env VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_W4_MTP=0 VJ_DS41_DSPARK_HEAD_Q2=0 \
    VEGAJET_DSPARK_MAX_EXPERTS=3 VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VEGAJET_DS41_VERIFY=4 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=1 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_DENSE_V4=1 VJ_DS41_VERIFY_DOWN_V4=1 VJ_DS41_VERIFY_TEMPLATE_CACHE=1 \
    VJ_SPEC_PROF=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W39B_3_dspark_chat_lossless_fixed.log" 2>&1
grep -E "VEGAJET_DS41_VERIFY|dspark_prof|spec_prof|spec_cascade|pack run" "$OUT_DIR/W39B_3_dspark_chat_lossless_fixed.log" | tail -n 12 || true

echo "=== WAVE-39B LIVE COMPLETE ==="
