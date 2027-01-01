#!/usr/bin/env bash
set -euo pipefail

export HOME=$HOME
source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh

OUT_DIR="/srv/dev-bulk/vj-ds41-swarm/wave31_results"
mkdir -p "$OUT_DIR"

PROSE_PROMPT="Explain why tensor parallelism requires an AllReduce."
CODE_PROMPT="Write a clean C++20 function that performs binary search on a sorted std::vector<int> and returns std::optional<size_t>, then show two short unit test assertions."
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
        if [ "$tc" -ge 70 ]; then
            echo "ABORT: card$c TMem=${tc}C >= 70C!" >&2
            exit 2
        fi
        if [ "$ue" -ne 0 ] || [ "$de" -ne 0 ]; then
            echo "ABORT: card$c RAS fault ue=${ue} de=${de}!" >&2
            exit 3
        fi
    done
    local mode
    mode=$(HOME=$HOME gpuq status | python3 -c "import sys,json; print(json.load(sys.stdin)['mode'])")
    echo "  gpuq mode=$mode"
    if [ "$mode" != "managed" ]; then
        echo "ABORT: gpuq mode=$mode != managed" >&2
        exit 4
    fi
}

# 1. Raw M=1: 136-WG Split-K one-pass router (-40 launches: 597 -> 557)
check_rig "W31_S1_raw_router_onepass_136wg"
echo ">>> Running W31_S1_raw_router_onepass_136wg"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=1 VJ_DS41_ROUTER_ONEPASS=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W31_S1_raw_router_onepass_136wg.log" 2>&1
grep -E "pack run|vj-tag-mri|557 launches" "$OUT_DIR/W31_S1_raw_router_onepass_136wg.log" | tail -n 8 || true
sleep 10

# 2. Verify M=6 promoted defaults baseline (HEAD_BATCH=1 + QKV_DUAL=1)
check_rig "W31_S2_verify_promoted_base"
echo ">>> Running W31_S2_verify_promoted_base"
env VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CODE_PROMPT" \
    > "$OUT_DIR/W31_S2_verify_promoted_base.log" 2>&1
grep -E "pack run|spec_cascade" "$OUT_DIR/W31_S2_verify_promoted_base.log" | tail -n 6 || true
sleep 10

# 3. Verify M=6 Solo: 136-WG Split-K verify_router_onepass (-40 launches)
check_rig "W31_S3_verify_router_onepass_136wg"
echo ">>> Running W31_S3_verify_router_onepass_136wg"
env VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 VJ_DS41_VERIFY_ROUTER_ONEPASS=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CODE_PROMPT" \
    > "$OUT_DIR/W31_S3_verify_router_onepass_136wg.log" 2>&1
grep -E "pack run|spec_cascade" "$OUT_DIR/W31_S3_verify_router_onepass_136wg.log" | tail -n 6 || true
sleep 10

# 4. Verify M=6 Solo: HOST_ZERO + ENGRAM_ASYNC (w31b)
check_rig "W31_S4_verify_host_zero_engram_async"
echo ">>> Running W31_S4_verify_host_zero_engram_async"
env VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=1 VJ_DS41_VERIFY_ENGRAM_ASYNC=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CODE_PROMPT" \
    > "$OUT_DIR/W31_S4_verify_host_zero_engram_async.log" 2>&1
grep -E "pack run|spec_cascade" "$OUT_DIR/W31_S4_verify_host_zero_engram_async.log" | tail -n 6 || true
sleep 10

# 5. Live Neural DSpark M=4 (Chat Template) + HOST_ZERO + ENGRAM_ASYNC + Promoted Defaults
check_rig "W31_S5_dspark_chat_host_zero_async"
echo ">>> Running W31_S5_dspark_chat_host_zero_async"
env VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_FAST_DRAFT=1 VJ_DS41_DSPARK_STRAIGHT=1 \
    VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VEGAJET_DS41_VERIFY=4 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=1 VJ_DS41_VERIFY_ENGRAM_ASYNC=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W31_S5_dspark_chat_host_zero_async.log" 2>&1
grep -E "pack run|spec_cascade|spec_prof|dspark" "$OUT_DIR/W31_S5_dspark_chat_host_zero_async.log" | tail -n 10 || true
sleep 10

# 6. Live Neural DSpark M=6 + AcceptMoE + EVICT + HOST_ZERO + ENGRAM_ASYNC (Chat Template)
check_rig "W31_S6_dspark_chat_acceptmoe_evict"
echo ">>> Running W31_S6_dspark_chat_acceptmoe_evict"
env VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_FAST_DRAFT=1 VJ_DS41_DSPARK_STRAIGHT=1 \
    VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=1 VJ_DS41_VERIFY_ENGRAM_ASYNC=1 \
    VJ_DS41_ACCEPTMOE=1 VJ_DS41_EVICT=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W31_S6_dspark_chat_acceptmoe_evict.log" 2>&1
grep -E "pack run|spec_cascade|spec_prof|dspark|evict|acceptmoe" "$OUT_DIR/W31_S6_dspark_chat_acceptmoe_evict.log" | tail -n 10 || true

echo "=== ALL 6 WAVE-31 LIVE BENCHMARKS COMPLETE ==="
for f in "$OUT_DIR"/W31_S*.log; do
    echo "--- $(basename "$f") ---"
    grep "pack run" "$f" || true
done
