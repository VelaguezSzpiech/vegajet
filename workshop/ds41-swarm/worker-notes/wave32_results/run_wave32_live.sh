#!/usr/bin/env bash
set -euo pipefail

export HOME=$HOME
source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh

OUT_DIR="/srv/dev-bulk/vj-ds41-swarm/wave32_results"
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
        if [ "$tc" -ge 70 ]; then echo "ABORT: card$c TMem=${tc}C >= 70C!" >&2; exit 2; fi
        if [ "$ue" -ne 0 ] || [ "$de" -ne 0 ]; then echo "ABORT: card$c RAS ue=${ue} de=${de}!" >&2; exit 3; fi
    done
    local mode
    mode=$(HOME=$HOME gpuq status | python3 -c "import sys,json; print(json.load(sys.stdin)['mode'])")
    echo "  gpuq mode=$mode"
    if [ "$mode" != "managed" ]; then echo "ABORT: gpuq mode=$mode != managed" >&2; exit 4; fi
}

# A. Clean TAG_MRI=0 Raw M=1: OLORA_W4_V2 + HC_PRE_V2 (lossless promotion check vs 65.25 tok/s, 218 B exact)
check_rig "W32_A_raw_olora_hc_clean"
echo ">>> Running W32_A_raw_olora_hc_clean"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W32_A_raw_olora_hc_clean.log" 2>&1
grep -E "pack run" "$OUT_DIR/W32_A_raw_olora_hc_clean.log" || true
sleep 10

# B. Clean TAG_MRI=0 Raw M=1 Turbo: OLORA_W4_V2 + HC_PRE_V2 + MAX_EXPERTS=4 (<=5% quality budget probe)
check_rig "W32_B_raw_turbo_max4"
echo ">>> Running W32_B_raw_turbo_max4"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 VEGAJET_DS41_MAX_EXPERTS=4 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W32_B_raw_turbo_max4.log" 2>&1
grep -E "pack run" "$OUT_DIR/W32_B_raw_turbo_max4.log" || true
sleep 10

# C. Live Neural DSpark M=4 (Chat Template) WITH ALL DRAFT SPEEDUPS: W4_MTP + HEAD_Q2 + MAX_EXPERTS=2 + HOST_ZERO (ENGRAM_ASYNC=0!)
check_rig "W32_C_dspark_chat_w4_q2_e2"
echo ">>> Running W32_C_dspark_chat_w4_q2_e2"
env VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_FAST_DRAFT=1 VJ_DS41_DSPARK_STRAIGHT=1 \
    VJ_DS41_DSPARK_W4_MTP=1 VJ_DS41_DSPARK_HEAD_Q2=1 VEGAJET_DSPARK_MAX_EXPERTS=2 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    VEGAJET_DS41_VERIFY=4 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=1 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_SPEC_PROFILE=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W32_C_dspark_chat_w4_q2_e2.log" 2>&1
grep -E "pack run|spec_cascade|spec_prof|dspark|accept" "$OUT_DIR/W32_C_dspark_chat_w4_q2_e2.log" | tail -n 12 || true
sleep 10

# D. Verify M=6: HOST_ZERO=1 ALONE (ENGRAM_ASYNC=0!) + OLORA_W4_V2 + HC_PRE_V2 vs W31_S2 115.44 tok/s
check_rig "W32_D_verify_m6_host_zero_only"
echo ">>> Running W32_D_verify_m6_host_zero_only"
env VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=1 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CODE_PROMPT" \
    > "$OUT_DIR/W32_D_verify_m6_host_zero_only.log" 2>&1
grep -E "pack run|spec_cascade" "$OUT_DIR/W32_D_verify_m6_host_zero_only.log" | tail -n 8 || true

echo "=== ALL 4 WAVE-32 LIVE BENCHMARKS COMPLETE ==="
for f in "$OUT_DIR"/W32_*.log; do
    echo "--- $(basename "$f") ---"
    grep "pack run" "$f" || true
done
