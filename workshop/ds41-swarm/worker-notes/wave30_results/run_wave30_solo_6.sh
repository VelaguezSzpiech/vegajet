#!/usr/bin/env bash
set -euo pipefail

export HOME=$HOME
source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh

OUT_DIR="/srv/dev-bulk/vj-ds41-swarm/wave30_results"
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

run_raw_solo() {
    local name="$1"
    local extra_env="$2"
    local log="$OUT_DIR/${name}.log"
    check_rig "$name"
    echo ">>> Running RAW M=1 Solo: $name ($extra_env)"
    env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=1 $extra_env \
        HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
        "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
        --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
        --hsaco-dir "$VJ_DS41_HSACO_DIR" \
        --prompt "$PROSE_PROMPT" \
        > "$log" 2>&1
    echo "<<< Done $name:"
    grep -E "pack run|hc_pre|olora|TAG-MRI|597|557" "$log" | tail -n 12 || true
    sleep 10
}

run_verify_solo() {
    local name="$1"
    local extra_env="$2"
    local log="$OUT_DIR/${name}.log"
    check_rig "$name"
    echo ">>> Running VERIFY M=6 Solo: $name ($extra_env)"
    env VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 $extra_env \
        HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
        "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
        --tp 3 --ctx 512 --raw -n 192 --sweep 2 \
        --hsaco-dir "$VJ_DS41_HSACO_DIR" \
        --prompt "$CODE_PROMPT" \
        > "$log" 2>&1
    echo "<<< Done $name:"
    grep -E "pack run|spec-cascade|route=verify" "$log" | tail -n 10 || true
    sleep 10
}

run_raw_solo    "W30_SOLO_A_raw_hc_pre_v2"          "VJ_DS41_HC_PRE_V2=1"
run_raw_solo    "W30_SOLO_B_raw_olora_w4_v2"        "VJ_DS41_OLORA_W4_V2=1"
run_verify_solo "W30_SOLO_C_verify_ar_post_v2"      "VJ_DS41_VERIFY_AR_POST_V2=1"
run_verify_solo "W30_SOLO_D_verify_head_batch"      "VJ_DS41_VERIFY_HEAD_BATCH=1"
run_verify_solo "W30_SOLO_E_verify_router_onepass"  "VJ_DS41_VERIFY_ROUTER_ONEPASS=1"
run_verify_solo "W30_SOLO_F_verify_qkv_dual"        "VJ_DS41_VERIFY_QKV_DUAL=1"

echo "=== ALL 6 WAVE-30 SOLO BENCHMARKS COMPLETE ==="
for f in "$OUT_DIR"/W30_SOLO_*.log; do
    echo "--- $(basename "$f") ---"
    grep "pack run" "$f" || true
done
