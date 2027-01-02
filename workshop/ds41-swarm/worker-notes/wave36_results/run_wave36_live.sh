#!/usr/bin/env bash
set -euo pipefail

export HOME=$HOME
source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh

OUT_DIR="/srv/dev-bulk/vj-ds41-swarm/wave36_results"
mkdir -p "$OUT_DIR"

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

# 0. CPU --dry-run check of Ultra DSpark 68-packet path + zero-flag serve
echo "=== [PREFLIGHT DRY-RUN] Ultra DSpark 68-packet + serve ==="
env VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_FAST_DRAFT=1 VJ_DS41_DSPARK_STRAIGHT=1 \
    VJ_DS41_DSPARK_ULTRA_DRAFT=1 VJ_DS41_DSPARK_W4_MTP=1 VJ_DS41_DSPARK_HEAD_Q2=0 \
    VEGAJET_DSPARK_MAX_EXPERTS=2 VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    VEGAJET_DS41_VERIFY=4 VJ_DS41_VERIFY_MICRO_BATCH=1 \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" --tp 3 --ctx 512 -n 16 --dry-run \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" --prompt "hello" > "$OUT_DIR/W36_0_dryrun.log" 2>&1
grep -iE "dry-run|dspark|shortlist|error|fail" "$OUT_DIR/W36_0_dryrun.log" | tail -n 10

# 1. Verify M=6 LOSSLESS: 19b3883 full WoA verify fix + VERIFY_MICRO_BATCH=1 + w32b dense_v3 + OLORA_W4_V2 + HC_PRE_V2
check_rig "W36_1_verify_m6_woa_truly_fixed"
echo ">>> Running W36_1_verify_m6_woa_truly_fixed"
env VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_MICRO_BATCH=1 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CODE_PROMPT" \
    > "$OUT_DIR/W36_1_verify_m6_woa_truly_fixed.log" 2>&1
grep -E "VEGAJET_DS41_VERIFY|pack run|spec_cascade" "$OUT_DIR/W36_1_verify_m6_woa_truly_fixed.log" | grep -v "hsaco manifest" | tail -n 10 || true
sleep 10

# 2. Diverse-Chat Neural DSpark M=4: ULTRA_DRAFT=1 (212 -> 68 dispatches!) + W4_MTP + MAX_EXPERTS=2 + SHORTLIST + fixed WoA verify!
check_rig "W36_2_dspark_chat_ultra_68pkts"
echo ">>> Running W36_2_dspark_chat_ultra_68pkts"
env VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_FAST_DRAFT=1 VJ_DS41_DSPARK_STRAIGHT=1 \
    VJ_DS41_DSPARK_ULTRA_DRAFT=1 VJ_DS41_DSPARK_W4_MTP=1 VJ_DS41_DSPARK_HEAD_Q2=0 \
    VEGAJET_DSPARK_MAX_EXPERTS=2 VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    VEGAJET_DS41_VERIFY=4 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=1 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_MICRO_BATCH=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W36_2_dspark_chat_ultra_68pkts.log" 2>&1
grep -E "DSpark|pack run|spec_cascade" "$OUT_DIR/W36_2_dspark_chat_ultra_68pkts.log" | grep -v "hsaco manifest" | tail -n 12 || true
sleep 10

# 3. Live FAST_PREFILL=1 parity & speed verification (w34b TP3 schedule alignment fix vs serial prefill!)
check_rig "W36_3_fast_prefill_parity_live"
echo ">>> Running W36_3_fast_prefill_parity_live"
env VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_MICRO_BATCH=1 VJ_DS41_FAST_PREFILL=1 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CODE_PROMPT" \
    > "$OUT_DIR/W36_3_fast_prefill_parity_live.log" 2>&1
grep -E "pack run|spec_cascade|prefill" "$OUT_DIR/W36_3_fast_prefill_parity_live.log" | grep -v "hsaco manifest" | tail -n 10 || true

echo "=== ALL 3 WAVE-36 LIVE BENCHMARKS COMPLETE ==="
for f in "$OUT_DIR"/W36_[123]*.log; do
    echo "--- $(basename "$f") ---"
    grep "pack run" "$f" || true
done
