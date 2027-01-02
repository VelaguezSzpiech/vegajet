#!/usr/bin/env bash
set -euo pipefail
export HOME=$HOME
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave54_live
mkdir -p "$OUT_DIR" "$OUT_DIR/l0_dump"
source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh

# CRITICAL: Pure Raw M=1 MUST turn off VERIFY & SPEC_CASCADE so VJ_DS41_RAW_SOL_V2 (399 launches) fires!
export VEGAJET_DS41_VERIFY=0
export VEGAJET_SPEC_CASCADE=0
export VJ_DS41_RAW_SOL_V2=1

PROMPT="Write a concise, bug-free Python function that merges overlapping half-open intervals [start, end) and explain its time complexity."
BIN=/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/vegajet
HSACO=/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/hsaco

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
        if [ "$tc" -ge 75 ]; then echo "ABORT: card$c TMem=${tc}C >= 75C!" >&2; exit 2; fi
        if [ "$ue" -ne 0 ] || [ "$de" -ne 0 ]; then echo "ABORT: card$c RAS ue=${ue} de=${de}!" >&2; exit 3; fi
    done
    local mode
    mode=$(HOME=$HOME gpuq status | python3 -c "import sys,json; print(json.load(sys.stdin)['mode'])")
    echo "  gpuq mode=$mode | load=$(awk '{print $1}' /proc/loadavg)"
    if [ "$mode" != "managed" ]; then echo "ABORT: gpuq mode=$mode != managed" >&2; exit 4; fi
}

# 1. Pure Raw M=1 Lossless (399 launches) + w54a (VJ_DS41_RAW_FAST_REPLAY=1) + fresh TAG_MRI + L0 real dump!
check_rig "W54B_1_raw399_fast_replay_lossless"
echo ">>> Running W54B_1 (Pure Raw M=1 399-launch + VJ_DS41_RAW_FAST_REPLAY=1 + L0 dump)"
env VJ_DS41_RAW_FAST_REPLAY=1 VJ_DS41_RAW_WOB_AR_OVERLAP=0 \
    VJ_DS41_TAG_MRI=1 VJ_DS41_TAG_MRI_POS=20 VJ_RANK_MRI=1 \
    VJ_DUMP_LAYER=0 VJ_DUMP_TAG="$OUT_DIR/l0_dump/l0_real" \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$BIN" bench "$VJ_DS41_PACK" --tp 3 --ctx 512 -n 64 --sweep 2 \
    --hsaco-dir "$HSACO" --prompt "$PROMPT" \
    > "$OUT_DIR/W54B_1_raw_fast_replay.log" 2>&1
grep -E "pack run|recipe:|reuse=|upload_calls|raw_fast|TAG_MRI|total_us|gpu_wait" "$OUT_DIR/W54B_1_raw_fast_replay.log" | tail -n 35 || true
sleep 10

# 2. Pure Raw M=1 Lossless (399 launches) + w54a + w52b (VJ_DS41_RAW_WOB_AR_OVERLAP=1)!
check_rig "W54B_2_raw399_fast_replay_plus_wob_overlap"
echo ">>> Running W54B_2 (Pure Raw M=1 + FAST_REPLAY=1 + WOB_AR_OVERLAP=1)"
env VJ_DS41_RAW_FAST_REPLAY=1 VJ_DS41_RAW_WOB_AR_OVERLAP=1 \
    VJ_DS41_TAG_MRI=1 VJ_DS41_TAG_MRI_POS=20 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$BIN" bench "$VJ_DS41_PACK" --tp 3 --ctx 512 -n 64 --sweep 2 \
    --hsaco-dir "$HSACO" --prompt "$PROMPT" \
    > "$OUT_DIR/W54B_2_wob_overlap.log" 2>&1
grep -E "pack run|recipe:|TAG_MRI|total_us|wob_bar0|mega_recv|sol_mega|raw_wob" "$OUT_DIR/W54B_2_wob_overlap.log" | tail -n 35 || true
sleep 10

# 3. Pure Raw M=1 Turbo (<=5% quality budget, separate from lossless!): MAX_EXPERTS=4 + FAST_REPLAY=1
check_rig "W54B_3_raw399_turbo_maxexp4"
echo ">>> Running W54B_3 (Turbo VEGAJET_DS41_MAX_EXPERTS=4 + FAST_REPLAY=1)"
env VJ_DS41_RAW_FAST_REPLAY=1 VJ_DS41_RAW_WOB_AR_OVERLAP=0 VEGAJET_DS41_MAX_EXPERTS=4 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$BIN" bench "$VJ_DS41_PACK" --tp 3 --ctx 512 -n 64 --sweep 2 \
    --hsaco-dir "$HSACO" --prompt "$PROMPT" \
    > "$OUT_DIR/W54B_3_turbo_maxexp4.log" 2>&1
grep -E "pack run|recipe:" "$OUT_DIR/W54B_3_turbo_maxexp4.log" | tail -n 10 || true
sleep 6

# Attach captured real Layer-0 activations into snapshot
if ls "$OUT_DIR/l0_dump/"* >/dev/null 2>&1; then
    python3 /srv/dev-bulk/vj-ds41-swarm/fast_lab/dump_real_layer_snapshot.py --attach-activations "$OUT_DIR/l0_dump"
fi

# 4. LIVE v2 SMOKE TEST ON CARD 0: PCH-compiled .hsaco -> resident_benchd (25-50ms eval + real L0 snapshot + top_survivor_pmc!)
check_rig "W54B_4_v2_live_card0_smoke"
echo ">>> Running W54B_4 (Live v2 smoke test: fast_compile_gate PCH -> vj_resident_bench Card 0)"
cat > /dev/shm/v2_smoke_vec.hip <<'HIP'
#include <hip/hip_runtime.h>
extern "C" __global__ void v2_smoke_copy(const float* __restrict__ a, float* __restrict__ b, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i] * 1.0f;
}
HIP
python3 /srv/dev-bulk/vj-ds41-swarm/fast_lab/fast_compile_gate.py \
    /dev/shm/v2_smoke_vec.hip -o /dev/shm/v2_smoke_vec.hsaco --max-vgpr 40
HOME=$HOME gpuq run --cards 0 --max-sec 45 -- bash -c '
    printf "{\"cmd\":\"eval\",\"hsaco\":\"/dev/shm/v2_smoke_vec.hsaco\",\"kernel\":\"v2_smoke_copy\",\"grid_x\":240,\"wg_x\":256,\"lds\":0,\"shape\":\"vec\",\"iters\":50,\"warmup\":5}\n{\"cmd\":\"quit\"}\n" \
    | /srv/dev-bulk/vj-ds41-swarm/fast_lab/vj_resident_bench --snapshot /srv/dev-bulk/vj-ds41-swarm/fast_lab/snapshots/ds41_l0_real --max-evals 8 --idle-timeout 30
' | tee "$OUT_DIR/W54B_4_v2_resident_smoke.log"
rm -f /dev/shm/v2_smoke_vec.hip /dev/shm/v2_smoke_vec.hsaco

echo "=== WAVE-54B REAL RAW 399 + TURBO + LIVE v2 SMOKE COMPLETE ==="
