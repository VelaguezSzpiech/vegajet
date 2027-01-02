#!/usr/bin/env bash
set -euo pipefail
export HOME=$HOME
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave52_live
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

# 1. ALL 3 VERIFY MONSTERS STACKED (PMC_KILL + MACRO_FUSE + AR_V5) on M=12 Suffix (vs 169.10 tok/s, 64.42 ms/step, 513 B exact!)
check_rig "W52_1_m12_all3_stacked"
echo ">>> Running W52_1_m12_all3_stacked"
env VEGAJET_DS41_VERIFY=12 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=11 \
    VJ_DS41_VERIFY_PMC_KILL=1 VJ_DS41_VERIFY_MACRO_FUSE=1 VJ_DS41_VERIFY_AR_V5=1 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_SPEC_PROF=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$REPEAT_PROMPT" \
    > "$OUT_DIR/W52_1_m12_all3_stacked.log" 2>&1
grep -E "pack run|spec_prof|VEGAJET_DS41_VERIFY:" "$OUT_DIR/W52_1_m12_all3_stacked.log" | tail -n 12 || true
sleep 10

# 2. ALL 3 STACKED on Diverse-Chat Neural DSpark (M=4, vs 70.38 tok/s warm, 563 B exact!)
check_rig "W52_2_dspark_chat_all3"
echo ">>> Running W52_2_dspark_chat_all3"
env VJ_DS41_DSPARK=1 \
    VJ_DS41_DSPARK_W4_MTP=0 VJ_DS41_DSPARK_HEAD_Q2=0 \
    VEGAJET_DSPARK_MAX_EXPERTS=3 VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VEGAJET_DS41_VERIFY=4 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_PMC_KILL=1 VJ_DS41_VERIFY_MACRO_FUSE=1 VJ_DS41_VERIFY_AR_V5=1 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_SPEC_PROF=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W52_2_dspark_chat_all3.log" 2>&1
grep -E "DSpark straight|dspark_prof|spec_prof|pack run" "$OUT_DIR/W52_2_dspark_chat_all3.log" | tail -n 12 || true
sleep 10

# 3. Raw M=1 + already-built Lossless 2-stage Q2 Head Screen (vs 74.65 tok/s, 218 B exact!)
check_rig "W52_3_raw_head_q2_lossless"
echo ">>> Running W52_3_raw_head_q2_lossless"
env VJ_DS41_HEAD_Q2_SCREEN=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 64 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "Explain the difference between a mutex and a semaphore in two sentences." \
    > "$OUT_DIR/W52_3_raw_head_q2_lossless.log" 2>&1
grep -E "pack run|decoded|head_q2|HEAD_Q2|decode_ms" "$OUT_DIR/W52_3_raw_head_q2_lossless.log" | tail -n 12 || true
sleep 10

# 4. Raw M=1 Turbo Probe: VEGAJET_DS41_TOPP=0.90 + HEAD_Q2_SCREEN=1 (measures dynamic expert pruning speed!)
check_rig "W52_4_raw_topp090_turbo"
echo ">>> Running W52_4_raw_topp090_turbo"
env VJ_DS41_HEAD_Q2_SCREEN=1 VEGAJET_DS41_TOPP=0.90 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 64 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "Explain the difference between a mutex and a semaphore in two sentences." \
    > "$OUT_DIR/W52_4_raw_topp090_turbo.log" 2>&1
grep -E "pack run|decoded|topp|decode_ms" "$OUT_DIR/W52_4_raw_topp090_turbo.log" | tail -n 12 || true

echo "=== WAVE-52 BATCHED LIVE COMPLETE ==="
