#!/usr/bin/env bash
set -euo pipefail
export HOME=$HOME
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave49a_m12_live
mkdir -p "$OUT_DIR"
source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh

REPEAT_PROMPT="Repeat the exact line 'status=ok worker=ds41_mi50_tp3_verify_fast_path latency_ms=12.4 tokens=192' twenty times verbatim, one per line, with no extra text."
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
    echo "  gpuq mode=$mode | load=$(awk '{print $1}' /proc/loadavg)"
    if [ "$mode" != "managed" ]; then echo "ABORT: gpuq mode=$mode != managed" >&2; exit 4; fi
}

# 1. Single-Pass M=12 Verify + Suffix Cascade (824 packets, chunks=1, reuse=1!! vs 165.17 tok/s M=6 & 149.14 tok/s W47A, 513 B!)
check_rig "W49A_1_m12_824pkts_suffix"
echo ">>> Running W49A_1_m12_824pkts_suffix"
env VEGAJET_DS41_VERIFY=12 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=11 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_SPEC_PROF=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$REPEAT_PROMPT" \
    > "$OUT_DIR/W49A_1_m12_824pkts_suffix.log" 2>&1
grep -E "pack run|spec_prof|VEGAJET_DS41_VERIFY:" "$OUT_DIR/W49A_1_m12_824pkts_suffix.log" | tail -n 12 || true
sleep 10

# 2. Single-Pass M=12 MRI (verify packets=824/864, chunks=1, reuse=1, template_builds=0, exact gpu_wait_ms!)
check_rig "W49A_2_m12_824pkts_mri"
echo ">>> Running W49A_2_m12_824pkts_mri"
env VEGAJET_DS41_VERIFY=12 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=11 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_MRI=1 VJ_SPEC_PROF=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 96 --sweep 1 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$REPEAT_PROMPT" \
    > "$OUT_DIR/W49A_2_m12_824pkts_mri.log" 2>&1
grep -E "ds41-verify-mri|spec_prof|pack run" "$OUT_DIR/W49A_2_m12_824pkts_mri.log" | tail -n 18 || true
sleep 10

# 3. Diverse-Chat Neural DSpark (promoted ULTRA_V3!) + Suffix Cascade with M=12 capacity (563 B exact!)
check_rig "W49A_3_dspark_v3_chat_m12_cap"
echo ">>> Running W49A_3_dspark_v3_chat_m12_cap"
env VJ_DS41_DSPARK=1 \
    VJ_DS41_DSPARK_W4_MTP=0 VJ_DS41_DSPARK_HEAD_Q2=0 \
    VEGAJET_DSPARK_MAX_EXPERTS=3 VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VEGAJET_DS41_VERIFY=12 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=11 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_SPEC_PROF=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W49A_3_dspark_v3_chat_m12_cap.log" 2>&1
grep -E "DSpark straight|dspark_prof|spec_prof|pack run" "$OUT_DIR/W49A_3_dspark_v3_chat_m12_cap.log" | tail -n 12 || true

echo "=== WAVE-49A M=12 824-PKT LIVE COMPLETE ==="
