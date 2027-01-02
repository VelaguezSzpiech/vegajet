#!/usr/bin/env bash
set -euo pipefail
export HOME=$HOME
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave40_xray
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
    echo "  gpuq mode=$mode"
    if [ "$mode" != "managed" ]; then echo "ABORT: gpuq mode=$mode != managed" >&2; exit 4; fi
}

# 1. Exact Raw M=1 X-Ray: VJ_DS41_TAG_MRI=1 POS=20 + VJ_RANK_MRI=1 (true zero-sync pos!=20 + exact kernel table at pos=20!)
check_rig "W40_XRAY_1_raw_tag_mri_pos20"
echo ">>> Running W40_XRAY_1_raw_tag_mri_pos20"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    VJ_DS41_TAG_MRI=1 VJ_DS41_TAG_MRI_POS=20 VJ_RANK_MRI=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W40_XRAY_1_raw_tag_mri_pos20.log" 2>&1
grep -E "tag-mri|pack run|launches/token" "$OUT_DIR/W40_XRAY_1_raw_tag_mri_pos20.log" | tail -n 10 || true
sleep 10

# 2. Raw M=1 clean TAG_MRI=0: VJ_DS41_FUSE_ATTN_CHAIN=1 (597 -> 557 launches!)
check_rig "W40_XRAY_2_raw_fuse_attn_chain"
echo ">>> Running W40_XRAY_2_raw_fuse_attn_chain"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 VJ_DS41_FUSE_ATTN_CHAIN=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W40_XRAY_2_raw_fuse_attn_chain.log" 2>&1
grep -E "pack run|launches/token" "$OUT_DIR/W40_XRAY_2_raw_fuse_attn_chain.log" || true
sleep 10

# 3. Raw M=1 clean TAG_MRI=0: VJ_DS41_HC_MEGA_V2=1
check_rig "W40_XRAY_3_raw_hc_mega_v2"
echo ">>> Running W40_XRAY_3_raw_hc_mega_v2"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 VJ_DS41_HC_MEGA_V2=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W40_XRAY_3_raw_hc_mega_v2.log" 2>&1
grep -E "pack run|launches/token" "$OUT_DIR/W40_XRAY_3_raw_hc_mega_v2.log" || true

echo "=== WAVE-40 RAW XRAY COMPLETE ==="
