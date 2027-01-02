#!/usr/bin/env bash
set -euo pipefail

export HOME=$HOME
source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh

OUT_DIR="/srv/dev-bulk/vj-ds41-swarm/wave34_results"
mkdir -p "$OUT_DIR"

PROSE_PROMPT="Explain why tensor parallelism requires an AllReduce."
CODE_PROMPT="Write a clean C++20 function that performs binary search on a sorted std::vector<int> and returns std::optional<size_t>, then show two short unit test assertions."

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

# 1. Raw M=1: VJ_AQL_STRICT_AGENT=1 + VJ_AQL_RELEASE_NONE=1 (cuts SYSTEM releases 162 -> 80! Clean TAG_MRI=0 vs 66.27 tok/s)
check_rig "W34_1_raw_strict_agent_rel_none"
echo ">>> Running W34_1_raw_strict_agent_rel_none"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    VJ_AQL_STRICT_AGENT=1 VJ_AQL_RELEASE_NONE=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W34_1_raw_strict_agent_rel_none.log" 2>&1
grep -E "pack run|\[aql\]" "$OUT_DIR/W34_1_raw_strict_agent_rel_none.log" || true
sleep 10

# 2. Raw M=1 FULL X-RAY: VJ_DS41_TAG_MRI=1 + VJ_RANK_MRI=1 on current promoted stack (OLORA_W4_V2 + HC_PRE_V2)
check_rig "W34_2_raw_full_xray"
echo ">>> Running W34_2_raw_full_xray"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 \
    VJ_DS41_TAG_MRI=1 VJ_RANK_MRI=1 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W34_2_raw_full_xray.log" 2>&1
grep -E "pack run|rank_mri|tag_mri|ms/tok" "$OUT_DIR/W34_2_raw_full_xray.log" | tail -n 25 || true
sleep 10

# 3. Verify M=6 LIVE A/B: VJ_DS41_VERIFY_MICRO_BATCH=1 + VJ_DS41_VERIFY_MICRO_AUDIT=1 (vs W31_S2 115.44 tok/s, 1033 B exact!)
check_rig "W34_3_verify_m6_micro_batch"
echo ">>> Running W34_3_verify_m6_micro_batch"
env VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_MICRO_BATCH=1 VJ_DS41_VERIFY_MICRO_AUDIT=1 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CODE_PROMPT" \
    > "$OUT_DIR/W34_3_verify_m6_micro_batch.log" 2>&1
grep -E "pack run|spec_cascade|micro_audit|micro_batch|emit_one" "$OUT_DIR/W34_3_verify_m6_micro_batch.log" | tail -n 20 || true
sleep 10

# 4. Verify M=6 FULL X-RAY: VJ_DS41_VERIFY_MRI=1 + VJ_DS41_VERIFY_MICRO_BATCH=1 (exact per-tag ms breakdown of M=6 Verify!)
check_rig "W34_4_verify_m6_full_xray"
echo ">>> Running W34_4_verify_m6_full_xray"
env VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_MICRO_BATCH=1 VJ_DS41_VERIFY_MRI=1 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 192 --sweep 1 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CODE_PROMPT" \
    > "$OUT_DIR/W34_4_verify_m6_full_xray.log" 2>&1
grep -E "pack run|verify_mri|ms/step|total" "$OUT_DIR/W34_4_verify_m6_full_xray.log" | tail -n 25 || true

echo "=== ALL 4 WAVE-34 LIVE X-RAY + MICRO-BATCH BENCHMARKS COMPLETE ==="
for f in "$OUT_DIR"/W34_*.log; do
    echo "--- $(basename "$f") ---"
    grep "pack run" "$f" || true
done
