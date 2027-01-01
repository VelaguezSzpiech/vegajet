#!/usr/bin/env bash
set -euo pipefail

export HOME=$HOME
source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh

OUT_DIR="/srv/dev-bulk/vj-ds41-swarm/wave33_results"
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

# A. Raw M=1: VJ_AQL_RELEASE_NONE=1 (vs W32_A 66.27 tok/s, 218 B exact)
check_rig "W33_A_raw_aql_release_none"
echo ">>> Running W33_A_raw_aql_release_none"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    VJ_AQL_RELEASE_NONE=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W33_A_raw_aql_release_none.log" 2>&1
grep -E "pack run|\[aql\]" "$OUT_DIR/W33_A_raw_aql_release_none.log" || true
sleep 10

# B. Raw M=1: VJ_AQL_RELEASE_NONE=1 + VJ_AQL_ACQ_NONE=1 (diagnostic ceiling + 218 B parity check!)
check_rig "W33_B_raw_aql_rel_acq_none"
echo ">>> Running W33_B_raw_aql_rel_acq_none"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    VJ_AQL_RELEASE_NONE=1 VJ_AQL_ACQ_NONE=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W33_B_raw_aql_rel_acq_none.log" 2>&1
grep -E "pack run|\[aql\]" "$OUT_DIR/W33_B_raw_aql_rel_acq_none.log" || true
sleep 10

# C. Verify M=6: w32b dense_v3 (MUL32=1) + VJ_DS41_VERIFY_AR_POST_V3=1 + VJ_AQL_RELEASE_NONE=1 (NO HOST_ZERO!) vs W31_S2 115.44 tok/s
check_rig "W33_C_verify_m6_w32b_aql_rel_none"
echo ">>> Running W33_C_verify_m6_w32b_aql_rel_none"
env VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 \
    VJ_DS41_VERIFY_AR_POST_V3=1 VJ_AQL_RELEASE_NONE=1 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CODE_PROMPT" \
    > "$OUT_DIR/W33_C_verify_m6_w32b_aql_rel_none.log" 2>&1
grep -E "pack run|spec_cascade|\[aql\]" "$OUT_DIR/W33_C_verify_m6_w32b_aql_rel_none.log" | tail -n 10 || true
sleep 10

# D. Diverse-chat Neural DSpark M=4: W4_MTP + HEAD_Q2 + MAX_EXPERTS=2 + w32b AR_POST_V3 + AQL_RELEASE_NONE (HOST_ZERO=0!)
check_rig "W33_D_dspark_chat_w32b_aql_rel_none"
echo ">>> Running W33_D_dspark_chat_w32b_aql_rel_none"
env VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_FAST_DRAFT=1 VJ_DS41_DSPARK_STRAIGHT=1 \
    VJ_DS41_DSPARK_W4_MTP=1 VJ_DS41_DSPARK_HEAD_Q2=1 VEGAJET_DSPARK_MAX_EXPERTS=2 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    VEGAJET_DS41_VERIFY=4 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=1 \
    VJ_DS41_VERIFY_AR_POST_V3=1 VJ_AQL_RELEASE_NONE=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W33_D_dspark_chat_w32b_aql_rel_none.log" 2>&1
grep -E "pack run|spec_cascade|dspark|\[aql\]" "$OUT_DIR/W33_D_dspark_chat_w32b_aql_rel_none.log" | tail -n 12 || true

echo "=== ALL 4 WAVE-33 LIVE BENCHMARKS COMPLETE ==="
for f in "$OUT_DIR"/W33_*.log; do
    echo "--- $(basename "$f") ---"
    grep "pack run" "$f" || true
done
