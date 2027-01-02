#!/usr/bin/env bash
set -euo pipefail
export HOME=$HOME
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave41_results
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
    echo "  gpuq mode=$mode"
    if [ "$mode" != "managed" ]; then echo "ABORT: gpuq mode=$mode != managed" >&2; exit 4; fi
}

# 1. Raw M=1: BOTH VJ_AQL_RELEASE_NONE=1 + VJ_AQL_ACQ_NONE=1 TOGETHER (+ live SCLK/MCLK/power monitor during decode!)
check_rig "W41_1_raw_both_rel_acq_none"
echo ">>> Running W41_1_raw_both_rel_acq_none"
(
    for i in $(seq 1 180); do
        b1=$(cat /sys/class/drm/card1/device/gpu_busy_percent 2>/dev/null || echo 0)
        if [ "$b1" -ge 50 ]; then
            s1=$(grep '\*' /sys/class/drm/card1/device/pp_dpm_sclk 2>/dev/null | tr -s ' ')
            m1=$(grep '\*' /sys/class/drm/card1/device/pp_dpm_mclk 2>/dev/null | tr -s ' ')
            p1=$(( $(cat /sys/class/drm/card1/device/hwmon/hwmon*/power1_average 2>/dev/null || echo 0) / 1000000 ))
            s2=$(grep '\*' /sys/class/drm/card2/device/pp_dpm_sclk 2>/dev/null | tr -s ' ')
            p2=$(( $(cat /sys/class/drm/card2/device/hwmon/hwmon*/power1_average 2>/dev/null || echo 0) / 1000000 ))
            s3=$(grep '\*' /sys/class/drm/card3/device/pp_dpm_sclk 2>/dev/null | tr -s ' ')
            p3=$(( $(cat /sys/class/drm/card3/device/hwmon/hwmon*/power1_average 2>/dev/null || echo 0) / 1000000 ))
            echo "[live-clk t=${i}s] c1: busy=${b1}% ${p1}W [$s1 | $m1] | c2: ${p2}W [$s2] | c3: ${p3}W [$s3]" >> "$OUT_DIR/W41_1_live_clocks.log"
        fi
        sleep 1
    done
) &
MON_PID=$!
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_AQL_RELEASE_NONE=1 VJ_AQL_ACQ_NONE=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W41_1_raw_both_rel_acq_none.log" 2>&1 || true
kill "$MON_PID" 2>/dev/null || true
grep -E "pack run|launches/token|ABORT|fail|error" "$OUT_DIR/W41_1_raw_both_rel_acq_none.log" | grep -v "hsaco manifest" | tail -n 10 || true
cat "$OUT_DIR/W41_1_live_clocks.log" 2>/dev/null | tail -n 8 || true
sleep 10

# 2. Exact 68-packet DSpark X-Ray (VJ_DS41_DSPARK_MRI=1) on CHAT_PROMPT!
check_rig "W41_2_dspark_68pkt_xray"
echo ">>> Running W41_2_dspark_68pkt_xray"
env VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_W4_MTP=0 VJ_DS41_DSPARK_HEAD_Q2=0 \
    VEGAJET_DSPARK_MAX_EXPERTS=3 VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VEGAJET_DS41_VERIFY=4 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=1 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_DOWN_V4=1 \
    VJ_DS41_DSPARK_MRI=1 VJ_SPEC_PROF=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 1 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W41_2_dspark_68pkt_xray.log" 2>&1
grep -E "dspark-mri|dspark_mri|dspark_prof|spec_prof|pack run" "$OUT_DIR/W41_2_dspark_68pkt_xray.log" | tail -n 15 || true
sleep 10

# 3. Zero-Shot Lossless DLoop (VJ_DS41_DSPARK_DLOOP=1, K=3 -> K=5 into M=6 verify!) on CHAT_PROMPT!
check_rig "W41_3_dspark_dloop_m6_chat"
echo ">>> Running W41_3_dspark_dloop_m6_chat"
env VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_W4_MTP=0 VJ_DS41_DSPARK_HEAD_Q2=0 \
    VEGAJET_DSPARK_MAX_EXPERTS=3 VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=1 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_DSPARK_DLOOP=1 VJ_DS41_DLOOP_LOGP_MIN=-0.35 VJ_DS41_DLOOP_MAX_LOOPS=2 \
    VJ_SPEC_PROF=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W41_3_dspark_dloop_m6_chat.log" 2>&1
grep -E "dspark_prof|spec_prof|spec_cascade|pack run|dloop" "$OUT_DIR/W41_3_dspark_dloop_m6_chat.log" | grep -v "hsaco manifest" | tail -n 15 || true

echo "=== WAVE-41 LIVE COMPLETE ==="
