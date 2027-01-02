#!/usr/bin/env bash
set -euo pipefail
export HOME=$HOME
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave43a_live
source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh

PROSE_PROMPT="Explain why tensor parallelism requires an AllReduce."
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

# 1. Diverse-Chat Neural DSpark M=4 Lossless with ULTRA_V2 + fixed VJ_VRAM_KERNARG=1 (vs 62.77 tok/s, 5.28 ms/draft, 563 B!)
check_rig "W43A_1_dspark_chat_ultra_v2"
echo ">>> Running W43A_1_dspark_chat_ultra_v2"
env VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_ULTRA_V2=1 \
    VJ_DS41_DSPARK_W4_MTP=0 VJ_DS41_DSPARK_HEAD_Q2=0 \
    VEGAJET_DSPARK_MAX_EXPERTS=3 VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VEGAJET_DS41_VERIFY=4 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=1 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_DOWN_V4=1 \
    VJ_SPEC_PROF=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W43A_1_dspark_chat_ultra_v2.log" 2>&1
grep -E "dspark_prof|spec_prof|pack run|DSpark straight|VJ_VRAM_KERNARG" "$OUT_DIR/W43A_1_dspark_chat_ultra_v2.log" | tail -n 12 || true
sleep 10

# 2. DSpark ULTRA_V2 hardware packet MRI (68/74 packets)
check_rig "W43A_2_dspark_ultra_v2_mri"
echo ">>> Running W43A_2_dspark_ultra_v2_mri"
env VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_ULTRA_V2=1 VJ_DS41_DSPARK_MRI=1 \
    VJ_DS41_DSPARK_W4_MTP=0 VJ_DS41_DSPARK_HEAD_Q2=0 \
    VEGAJET_DSPARK_MAX_EXPERTS=3 VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VEGAJET_DS41_VERIFY=4 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=1 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_DOWN_V4=1 \
    VJ_SPEC_PROF=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 48 --sweep 1 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W43A_2_dspark_ultra_v2_mri.log" 2>&1
grep -E "dspark_mri|dspark_prof|pack run" "$OUT_DIR/W43A_2_dspark_ultra_v2_mri.log" | tail -n 25 || true
sleep 10

# 3. Raw M=1 397-launch X-Ray (W42A_2: RAW_650GBS + RAW_MEGA_FUSE + VRAM_KERNARG=1)
check_rig "W42A_XRAY_raw397"
echo ">>> Running W42A_XRAY_raw397"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 \
    VJ_DS41_RAW_650GBS=1 VJ_DS41_RAW_MEGA_FUSE=1 \
    VJ_DS41_ROUTER_SUPER=1 VJ_DS41_FUSE_QKV_RMS=1 \
    VJ_DS41_TAG_MRI=1 VJ_DS41_TAG_MRI_POS=20 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 32 --sweep 1 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W42A_XRAY_raw397.log" 2>&1
grep -E "tag_mri|ds41-tag-mri|pack run|launches/token" "$OUT_DIR/W42A_XRAY_raw397.log" | tail -n 30 || true

echo "=== WAVE-43A LIVE + RAW397 XRAY COMPLETE ==="
