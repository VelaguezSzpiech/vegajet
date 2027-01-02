#!/usr/bin/env bash
set -euo pipefail
export HOME=$HOME
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave48a_live
mkdir -p "$OUT_DIR"
source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh

PROSE_PROMPT="Explain why tensor parallelism requires an AllReduce."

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

# 1. Expose exact Raw M=1 host breakdown on baseline promoted stack (73.96 tok/s)
check_rig "W48A_1_raw_host_mri_baseline"
echo ">>> Running W48A_1_raw_host_mri_baseline"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 \
    VJ_DS41_RAW_HOST_MRI=1 VJ_DS41_RAW_ZERO_HOST=0 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 32 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W48A_1_raw_host_mri_baseline.log" 2>&1
grep -E "ds41-raw-mri|pack run" "$OUT_DIR/W48A_1_raw_host_mri_baseline.log" | tail -n 14 || true
sleep 10

# 2. Clean unprofiled A/B of VJ_DS41_RAW_ZERO_HOST=1 (vs 73.96 tok/s, 218 B exact!)
check_rig "W48A_2_raw_zero_host"
echo ">>> Running W48A_2_raw_zero_host"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 \
    VJ_DS41_RAW_HOST_MRI=0 VJ_DS41_RAW_ZERO_HOST=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W48A_2_raw_zero_host.log" 2>&1
grep -E "pack run|launches/token" "$OUT_DIR/W48A_2_raw_zero_host.log" | tail -n 10 || true
sleep 10

# 3. MRI of VJ_DS41_RAW_ZERO_HOST=1 (confirm exact host savings!)
check_rig "W48A_3_raw_zero_host_mri"
echo ">>> Running W48A_3_raw_zero_host_mri"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 \
    VJ_DS41_RAW_HOST_MRI=1 VJ_DS41_RAW_ZERO_HOST=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 32 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W48A_3_raw_zero_host_mri.log" 2>&1
grep -E "ds41-raw-mri|pack run" "$OUT_DIR/W48A_3_raw_zero_host_mri.log" | tail -n 14 || true

echo "=== WAVE-48A RAW ZERO-HOST + MRI LIVE COMPLETE ==="
