#!/usr/bin/env bash
set -euo pipefail

export HOME=$HOME
REPO=/srv/dev-bulk/vj-ds41-swarm/repo
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave38_results
cd "$REPO"

echo "=== [BUILD] Configuring & building vegajet + all Wave-35/36 HSACOs + CPU tests ==="
cmake -B build-gpu -S . >/dev/null
PATH="/srv/dev-bulk/vj-swarm-v6/bin:/usr/local/bin:/usr/bin:/bin" \
  CCACHE_NOHASHDIR=1 CCACHE_BASEDIR=/srv \
  nice -n 15 cmake --build build-gpu -j4 --target vegajet \
    test_ds41_verify_router_v3 test_ds41_verify_hc_idx_batch \
    test_ds41_router_onepass_cpu test_ds41_attn_boundary_cpu \
    test_ds41_dspark_e2e test_ds41_fast_verify

echo "=== [CPU TESTS] ==="
./build-gpu/test_ds41_verify_router_v3
./build-gpu/test_ds41_verify_hc_idx_batch
./build-gpu/test_ds41_router_onepass_cpu
./build-gpu/test_ds41_attn_boundary_cpu
./build-gpu/test_ds41_dspark_e2e
./build-gpu/test_ds41_fast_verify

echo "=== [SHA256SUMS] ==="
python3 - << 'PY'
import hashlib, os, glob
hsaco_dir = "/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/hsaco"
files = sorted(glob.glob(os.path.join(hsaco_dir, "*.hsaco")))
lines = []
for f in files:
    h = hashlib.sha256(open(f, "rb").read()).hexdigest()
    sz = os.path.getsize(f)
    lines.append(f"{h}  {sz}  {os.path.basename(f)}\n")
with open(os.path.join(hsaco_dir, "SHA256SUMS"), "w") as out:
    out.writelines(lines)
print(f"Wrote {len(lines)} HSACO entries to SHA256SUMS")
PY

source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh

PROSE_PROMPT="Explain why tensor parallelism requires an AllReduce."
CHAT_PROMPT="Write a concise, bug-free Python function that merges overlapping half-open intervals [start, end) and explain its time complexity."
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
    echo "  gpuq mode=$mode"
    if [ "$mode" != "managed" ]; then echo "ABORT: gpuq mode=$mode != managed" >&2; exit 4; fi
}

# 1. Verify M=6 FULL LOSSLESS MONSTER STACK (GU_V6 + ROUTER_V3 + HC_FUSED + IDX_BATCH + MICRO_BATCH + fixed WoA + OLORA_W4_V2 + HC_PRE_V2!)
check_rig "W38_1_verify_m6_full_stack"
echo ">>> Running W38_1_verify_m6_full_stack"
env VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_GU_V6=1 VJ_DS41_VERIFY_ROUTER_V3=1 \
    VJ_DS41_VERIFY_HC_FUSED=1 VJ_DS41_VERIFY_IDX_BATCH=1 VJ_DS41_VERIFY_MICRO_BATCH=1 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$REPEAT_PROMPT" \
    > "$OUT_DIR/W38_1_verify_m6_full_stack.log" 2>&1
grep -E "pack run|spec_cascade" "$OUT_DIR/W38_1_verify_m6_full_stack.log" | tail -n 8 || true
sleep 10

# 2. Full M=6 Verify X-Ray on W38_1 stack (exact new ms/step breakdown!)
check_rig "W38_2_verify_m6_full_xray"
echo ">>> Running W38_2_verify_m6_full_xray"
env VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_GU_V6=1 VJ_DS41_VERIFY_ROUTER_V3=1 \
    VJ_DS41_VERIFY_HC_FUSED=1 VJ_DS41_VERIFY_IDX_BATCH=1 VJ_DS41_VERIFY_MICRO_BATCH=1 \
    VJ_DS41_VERIFY_MRI=1 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 192 --sweep 1 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$REPEAT_PROMPT" \
    > "$OUT_DIR/W38_2_verify_m6_full_xray.log" 2>&1
grep -E "ds41-verify-mri|pack run|spec_cascade" "$OUT_DIR/W38_2_verify_m6_full_xray.log" | tail -n 10 || true
sleep 10

# 3. Diverse-Chat Neural DSpark M=4: 68-packet ULTRA_DRAFT=1 (now with r1k3_batch!) + FULL VERIFY MONSTER STACK!
check_rig "W38_3_dspark_chat_ultra_68pkts_full"
echo ">>> Running W38_3_dspark_chat_ultra_68pkts_full"
env VJ_DS41_DSPARK=1 VJ_DS41_DSPARK_FAST_DRAFT=1 VJ_DS41_DSPARK_STRAIGHT=1 \
    VJ_DS41_DSPARK_ULTRA_DRAFT=1 VJ_DS41_DSPARK_W4_MTP=1 VJ_DS41_DSPARK_HEAD_Q2=0 \
    VEGAJET_DSPARK_MAX_EXPERTS=2 VEGAJET_DSPARK_SHORTLIST="$VJ_DS41_SHORTLIST" \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    VEGAJET_DS41_VERIFY=4 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=1 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_GU_V6=1 VJ_DS41_VERIFY_ROUTER_V3=1 \
    VJ_DS41_VERIFY_HC_FUSED=1 VJ_DS41_VERIFY_IDX_BATCH=1 VJ_DS41_VERIFY_MICRO_BATCH=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 128 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$CHAT_PROMPT" \
    > "$OUT_DIR/W38_3_dspark_chat_ultra_68pkts_full.log" 2>&1
grep -E "DSpark|pack run|spec_cascade" "$OUT_DIR/W38_3_dspark_chat_ultra_68pkts_full.log" | grep -v "hsaco manifest" | tail -n 12 || true
sleep 10

# 4. Raw M=1 LOSSLESS: w36b fixed VJ_DS41_ROUTER_ONEPASS=1 (597 -> 557 launches, TAG_MRI=0 vs 66.27 tok/s!)
check_rig "W38_4_raw_router_onepass_fixed"
echo ">>> Running W38_4_raw_router_onepass_fixed"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 VJ_DS41_ROUTER_ONEPASS=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W38_4_raw_router_onepass_fixed.log" 2>&1
grep -E "pack run|launches/token" "$OUT_DIR/W38_4_raw_router_onepass_fixed.log" || true
sleep 10

# 5. Live FAST_PREFILL=1 parity & prefill speedup vs W38_1 (REPEAT_PROMPT, 513 B exact check!)
check_rig "W38_5_fast_prefill_live_parity"
echo ">>> Running W38_5_fast_prefill_live_parity"
env VEGAJET_DS41_VERIFY=6 VEGAJET_SPEC_CASCADE=1 VEGAJET_SPEC_CASCADE_MAX=12 \
    VJ_DS41_VERIFY_HOST_ZERO=0 VJ_DS41_VERIFY_ENGRAM_ASYNC=0 VJ_DS41_VERIFY_AR_POST_V3=0 \
    VJ_DS41_VERIFY_GU_V6=1 VJ_DS41_VERIFY_ROUTER_V3=1 \
    VJ_DS41_VERIFY_HC_FUSED=1 VJ_DS41_VERIFY_IDX_BATCH=1 VJ_DS41_VERIFY_MICRO_BATCH=1 \
    VJ_DS41_FAST_PREFILL=1 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 -n 192 --sweep 2 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$REPEAT_PROMPT" \
    > "$OUT_DIR/W38_5_fast_prefill_live_parity.log" 2>&1
grep -E "pack run|spec_cascade|FAST_PREFILL|fast prefill" "$OUT_DIR/W38_5_fast_prefill_live_parity.log" | grep -v "hsaco manifest" | tail -n 10 || true
sleep 10

# 6. Raw M=1 ISOLATED LAST: w36b fixed VJ_DS41_FUSE_ATTN_BOUNDARY=1 + VJ_DS41_FUSE_ATTN_CHAIN=1 (597 -> 480 launches!)
check_rig "W38_6_raw_480_launches_attn_boundary"
echo ">>> Running W38_6_raw_480_launches_attn_boundary"
env VEGAJET_DS41_VERIFY=0 VEGAJET_SPEC_CASCADE=0 VJ_DS41_TAG_MRI=0 \
    VJ_DS41_OLORA_W4_V2=1 VJ_DS41_HC_PRE_V2=1 \
    VJ_DS41_ROUTER_ONEPASS=1 VJ_DS41_FUSE_ATTN_BOUNDARY=1 VJ_DS41_FUSE_ATTN_CHAIN=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 300 -- \
    "$VJ_DS41_BIN" bench "$VJ_DS41_PACK" \
    --tp 3 --ctx 512 --raw -n 48 --sweep 3 \
    --hsaco-dir "$VJ_DS41_HSACO_DIR" \
    --prompt "$PROSE_PROMPT" \
    > "$OUT_DIR/W38_6_raw_480_launches_attn_boundary.log" 2>&1
grep -E "pack run|launches/token" "$OUT_DIR/W38_6_raw_480_launches_attn_boundary.log" || true

echo "=== WAVE-38 LIVE SUITE COMPLETE ==="
for f in "$OUT_DIR"/W38_*.log; do
    echo "--- $(basename "$f") ---"
    grep "pack run" "$f" || true
done
