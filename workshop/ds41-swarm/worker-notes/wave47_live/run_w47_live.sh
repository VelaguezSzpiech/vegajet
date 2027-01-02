#!/usr/bin/env bash
set -euo pipefail
export HOME=$HOME
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave47_live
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

# 1. Raw M=1: promoted RAW_SOL_V2 + VJ_DS41_SHARD_ENGRAM_KV=1 (saves 170 MiB/rank & 3x engram_kv GEMV! vs 72.81 tok/s, 218 B)
check_rig "W47_1_raw_sol_v2_shard_engram_kv"
echo ">>> Running W47_1_raw_sol_v2_shard_engram_kv"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_RAW_SOL_V2=1 VJ_DS41_SHARD_ENGRAM_KV=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W47_1_raw_sol_v2_shard_engram_kv.log" 2>&1
grep -E "pack run|launches/token|trunk_audit" "$OUT_DIR/W47_1_raw_sol_v2_shard_engram_kv.log" | tail -n 10 || true
sleep 10

# 2. Fresh RAW_SOL_V2 + SHARD_ENGRAM_KV X-Ray (exact per-kernel ms after w44a!)
check_rig "W47_2_raw_sol_v2_xray"
echo ">>> Running W47_2_raw_sol_v2_xray"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 \
    VJ_DS41_RAW_SOL_V2=1 VJ_DS41_SHARD_ENGRAM_KV=1 \
    VJ_DS41_TAG_MRI=1 VJ_DS41_TAG_MRI_POS=20 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 32 --sweep 1 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W47_2_raw_sol_v2_xray.log" 2>&1
grep -E "vj-tag-mri|pack run|launches/token" "$OUT_DIR/W47_2_raw_sol_v2_xray.log" | tail -n 12 || true

echo "=== WAVE-47 SHARD_ENGRAM + RAW_SOL_V2 XRAY COMPLETE ==="
