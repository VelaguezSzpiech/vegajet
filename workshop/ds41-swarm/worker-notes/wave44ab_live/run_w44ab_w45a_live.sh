#!/usr/bin/env bash
set -euo pipefail
export HOME=$HOME
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave44ab_live
mkdir -p "$OUT_DIR"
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

# 0. First run 2-second Card-0 screen on w44b vj_bench_raw_tail!
echo "=== 2-SECOND CARD-0 SCREEN: w44b vj_bench_raw_tail ==="
TAIL_OK=0
if gpuq run --cards 0 -- /srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/vj_bench_raw_tail "$VJ_DS41_HSACO_DIR"; then
    TAIL_OK=1
else
    echo "WARNING: vj_bench_raw_tail FAILED Card-0 screen; skipping W44AB_2!"
fi
sleep 4

# 1. Raw M=1: VJ_DS41_RAW_SOL_V2=1 (357 launches, 5/5 Card-0 exact wins! vs W42A_2: 71.03 tok/s, 218 B)
check_rig "W44A_1_raw_sol_v2"
echo ">>> Running W44A_1_raw_sol_v2"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_RAW_SOL_V2=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W44A_1_raw_sol_v2.log" 2>&1
grep -E "pack run|launches/token|trunk_audit" "$OUT_DIR/W44A_1_raw_sol_v2.log" | tail -n 10 || true
sleep 10

# 2. Raw M=1: VJ_DS41_RAW_SOL_V2=1 + VJ_DS41_SHARD_ENGRAM_AND_TAIL=1 (~303 launches!! vs 71.03 tok/s, 218 B)
if [ "$TAIL_OK" -eq 1 ]; then
    check_rig "W44AB_2_raw_sol_v2_plus_engram_tail"
    echo ">>> Running W44AB_2_raw_sol_v2_plus_engram_tail"
    env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
        VJ_DS41_RAW_SOL_V2=1 VJ_DS41_SHARD_ENGRAM_AND_TAIL=1 \
        HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
        "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
        --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
        --hsaco-dir "$VJ_DS41_HSACO_DIR" \
        --prompt "$PROSE_PROMPT" \
        > "$OUT_DIR/W44AB_2_raw_sol_v2_plus_engram_tail.log" 2>&1
    grep -E "pack run|launches/token|trunk_audit" "$OUT_DIR/W44AB_2_raw_sol_v2_plus_engram_tail.log" | tail -n 10 || true
    sleep 10
fi

# 3. W45A: VJ_DS41_FAST_PREFILL=1 + VEGAJET_DS41_VERIFY=6 (promoted GU_COMPACT + VERIFY_SOL_V2 -> prove fast prefill AND 163.73+ tok/s decode AND 513 B exact!)
check_rig "W45A_3_fast_prefill_plus_verify6_sol_v2"
echo ">>> Running W45A_3_fast_prefill_plus_verify6_sol_v2"
env VJ_DS41_FAST_PREFILL=1 \
    VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_SPEC_PROF=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 420 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$REPEAT_PROMPT" \
    > "$OUT_DIR/W45A_3_fast_prefill_plus_verify6_sol_v2.log" 2>&1
grep -E "pack run|spec_prof|fast prefill|VEGAJET_DS41_VERIFY:" "$OUT_DIR/W45A_3_fast_prefill_plus_verify6_sol_v2.log" | tail -n 16 || true

echo "=== WAVE-44AB + W45A LIVE COMPLETE ==="
