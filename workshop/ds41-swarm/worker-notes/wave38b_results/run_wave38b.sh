#!/usr/bin/env bash
set -euo pipefail
export HOME=$HOME
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave38b_results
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

COMMON_VERIFY=(
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=1 VJ_DS41_VERIFY_AR_POST_V3=0
    VJ_DS41_VERIFY_GU_V6=1 VJ_DS41_VERIFY_ROUTER_V3=1
    VJ_DS41_VERIFY_HC_FUSED=1 VJ_DS41_VERIFY_IDX_BATCH=1 VJ_DS41_VERIFY_MICRO_BATCH=1
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1
    VJ_SPEC_PROF=1
)

# 1. Exact VJ_SPEC_PROF=1 telemetry on W38_3 Ultra DSpark CHAT_PROMPT
check_rig "W38B_1_dspark_prof_chat"
echo ">>> Running W38B_1_dspark_prof_chat"
env "${COMMON_VERIFY[@]}" \
    VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_FAST_DRAFT=1 VJ_DS41_DSPARK_STRAIGHT=1 \
    VJ_DS41_DSPARK_ULTRA_DRAFT=1 VJ_DS41_DSPARK_W4_MTP=1 VJ_DS41_DSPARK_HEAD_Q2=0 \
    VEGAJET_DSPARK_MAX_EXPERTS=2 VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VEGAJET_DS41_VERIFY=4 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W38B_1_dspark_prof_chat.log" 2>&1
grep -E "dspark_prof|spec_prof|spec_cascade|pack run" "$OUT_DIR/W38B_1_dspark_prof_chat.log" | tail -n 12 || true
sleep 10

# 2. Full-quality DSpark draft (3 experts, Q3 MTP, full head) vs W38B_1 — did MAX_EXPERTS=2 / W4_MTP / shortlist hurt acceptance?
check_rig "W38B_2_dspark_fullqual_chat"
echo ">>> Running W38B_2_dspark_fullqual_chat"
env "${COMMON_VERIFY[@]}" \
    VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_FAST_DRAFT=1 VJ_DS41_DSPARK_STRAIGHT=1 \
    VJ_DS41_DSPARK_ULTRA_DRAFT=1 VJ_DS41_DSPARK_W4_MTP=0 VJ_DS41_DSPARK_HEAD_Q2=0 \
    VEGAJET_DSPARK_MAX_EXPERTS=3 VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VEGAJET_DS41_VERIFY=4 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W38B_2_dspark_fullqual_chat.log" 2>&1
grep -E "dspark_prof|spec_prof|spec_cascade|pack run" "$OUT_DIR/W38B_2_dspark_fullqual_chat.log" | tail -n 12 || true
sleep 10

# 3. LuckySpec CoPrune U<=10 on M=6 Verify + Suffix Cascade (REPEAT_PROMPT vs 141.23 tok/s)
check_rig "W38B_3_m6_coprune_u10_repeat"
echo ">>> Running W38B_3_m6_coprune_u10_repeat"
env "${COMMON_VERIFY[@]}" \
    VJ_DS41_VERIFY_ENGRAM_ASYNC=0 \
    VJ_DS41_VERIFY_COPRUNE=1 VJ_DS41_COPRUNE_KMIN=2 VJ_DS41_COPRUNE_MAX_UNIQUE=10 \
    VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$REPEAT_PROMPT" \
    > "$OUT_DIR/W38B_3_m6_coprune_u10_repeat.log" 2>&1
grep -E "spec_prof|spec_cascade|pack run" "$OUT_DIR/W38B_3_m6_coprune_u10_repeat.log" | tail -n 10 || true
sleep 10

# 4. Diverse-Chat DSpark + AcceptMoE (beta=0.5) + EVICT (k_max=3) + CoPrune-style compression
check_rig "W38B_4_dspark_chat_acceptmoe_evict"
echo ">>> Running W38B_4_dspark_chat_acceptmoe_evict"
env "${COMMON_VERIFY[@]}" \
    VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_FAST_DRAFT=1 VJ_DS41_DSPARK_STRAIGHT=1 \
    VJ_DS41_DSPARK_ULTRA_DRAFT=1 VJ_DS41_DSPARK_W4_MTP=0 VJ_DS41_DSPARK_HEAD_Q2=0 \
    VEGAJET_DSPARK_MAX_EXPERTS=3 VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VJ_DS41_ACCEPTMOE=1 VJ_DS41_ACCEPTMOE_BETA=0.5 \
    VJ_DS41_EVICT=1 VJ_DS41_EVICT_MAX_K=3 \
    VEGAJET_DS41_VERIFY=4 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W38B_4_dspark_chat_acceptmoe_evict.log" 2>&1
grep -E "dspark_prof|spec_prof|spec_cascade|pack run" "$OUT_DIR/W38B_4_dspark_chat_acceptmoe_evict.log" | tail -n 12 || true
sleep 10

# 5. M=6 Turbo: VEGAJET_DS41_MAX_EXPERTS=4 + CoPrune U<=8 (REPEAT_PROMPT vs 141.23 tok/s)
check_rig "W38B_5_m6_turbo_max4_u8"
echo ">>> Running W38B_5_m6_turbo_max4_u8"
env "${COMMON_VERIFY[@]}" \
    VJ_DS41_VERIFY_ENGRAM_ASYNC=0 \
    VEGAJET_DS41_MAX_EXPERTS=4 \
    VJ_DS41_VERIFY_COPRUNE=1 VJ_DS41_COPRUNE_KMIN=2 VJ_DS41_COPRUNE_MAX_UNIQUE=8 \
    VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$REPEAT_PROMPT" \
    > "$OUT_DIR/W38B_5_m6_turbo_max4_u8.log" 2>&1
grep -E "spec_prof|spec_cascade|pack run" "$OUT_DIR/W38B_5_m6_turbo_max4_u8.log" | tail -n 10 || true

echo "=== WAVE-38B COMPLETE ==="
