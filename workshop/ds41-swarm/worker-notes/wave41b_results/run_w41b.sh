#!/usr/bin/env bash
set -euo pipefail
export HOME=$HOME
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave41b_results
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

# 1. Raw M=1 Turbo: 13 Q2-safe layers (w1/w3 Q2) + MAX_EXPERTS=4 on CHAT_PROMPT (coherence + speed!)
check_rig "W41B_1_raw_q2_13L_max4_chat"
echo ">>> Running W41B_1_raw_q2_13L_max4_chat"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_HYBRID_Q2_LAYERS="1,3,6,10,11,13,15,19,20,31,37,38,39" \
    VEGAJET_DS41_MAX_EXPERTS=4 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W41B_1_raw_q2_13L_max4_chat.log" 2>&1
grep -E "pack run|hybrid_q2|Q2|launches/token" "$OUT_DIR/W41B_1_raw_q2_13L_max4_chat.log" | grep -v "hsaco manifest" | tail -n 10 || true
echo "--- sample output ---"
tail -n 15 "$OUT_DIR/W41B_1_raw_q2_13L_max4_chat.log"
sleep 10

# 2. Raw M=1 Turbo ALL-40L Q2 (w1/w3 Q2) + MAX_EXPERTS=4 on CHAT_PROMPT (measure raw speed ceiling + check coherence!)
check_rig "W41B_2_raw_q2_40L_max4_chat"
echo ">>> Running W41B_2_raw_q2_40L_max4_chat"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_HYBRID_Q2_LAYERS="0-39" \
    VEGAJET_DS41_MAX_EXPERTS=4 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W41B_2_raw_q2_40L_max4_chat.log" 2>&1
grep -E "pack run|hybrid_q2|Q2|launches/token" "$OUT_DIR/W41B_2_raw_q2_40L_max4_chat.log" | grep -v "hsaco manifest" | tail -n 10 || true
echo "--- sample output ---"
tail -n 15 "$OUT_DIR/W41B_2_raw_q2_40L_max4_chat.log"

echo "=== WAVE-41B COMPLETE ==="
