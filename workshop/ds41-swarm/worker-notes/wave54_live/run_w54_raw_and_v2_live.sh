#!/usr/bin/env bash
set -euo pipefail
export HOME=$HOME
OUT_DIR=/srv/dev-bulk/vj-ds41-swarm/wave54_live
mkdir -p "$OUT_DIR" "$OUT_DIR/l0_dump"
source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh

PROMPT="Explain the difference between a mutex and a semaphore in two sentences."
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

# 1. 40L Hot-VRAM Socket Server ONCE with VJ_DS41_RAW_FAST_REPLAY=1 (lossless!)
#    Tests: (a) 40L Raw M=1 warm decode speed, (b) single-file swap_one (~0.2ms ELF reload),
#    (c) fresh VJ_RANK_MRI=1 + reuse=1 proof, (d) piggybacked Layer-0 real activation dump!
check_rig "W54_1_40L_socket_fast_replay_lossless"
SOCK=/dev/shm/vj_40l_w54.sock
rm -f "$SOCK"
echo ">>> Launching 40L Lease-Scoped Hot-VRAM Socket Server (VJ_DS41_RAW_FAST_REPLAY=1)"
env VJ_DS41_RAW_FAST_REPLAY=1 VJ_RANK_MRI=1 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$BIN" bench "$VJ_DS41_PACK" --tp 3 --ctx 512 \
    --hsaco-dir "$HSACO" \
    --serve-socket "$SOCK" --idle-timeout 180 \
    > "$OUT_DIR/W54_1_socket_server.log" 2>&1 &
SRV_PID=$!

for i in $(seq 1 360); do
    if [ -S "$SOCK" ]; then break; fi
    if ! ps -p "$SRV_PID" >/dev/null 2>&1; then
        echo "FATAL: 40L socket server exited early!" >&2
        tail -n 40 "$OUT_DIR/W54_1_socket_server.log" >&2
        exit 1
    fi
    sleep 0.5
done

echo "--- 1a. Socket PING ---"
python3 /srv/dev-bulk/vj-ds41-swarm/fast_lab/vj_hot_client.py --socket "$SOCK" ping

echo "--- 1b. 40L Raw M=1 Lossless Eval (sweep=2, n=64, FAST_REPLAY=1) ---"
python3 /srv/dev-bulk/vj-ds41-swarm/fast_lab/vj_hot_client.py --socket "$SOCK" eval \
    -n 64 --sweep 2 --prompt "$PROMPT" | tee "$OUT_DIR/W54_1b_eval_lossless.json"

echo "--- 1c. 40L Hot-VRAM swap_one (~0.2ms ELF reload, bit-exact check) ---"
python3 /srv/dev-bulk/vj-ds41-swarm/fast_lab/vj_hot_client.py --socket "$SOCK" eval \
    -n 64 --sweep 1 --swap-one vj_ds41_hc_pre_v2 "$HSACO/vj_ds41_hc_pre_v2.hsaco" \
    --prompt "$PROMPT" | tee "$OUT_DIR/W54_1c_swap_one.json"

echo "--- 1d. 40L Hot-VRAM MRI Eval (mri=true) ---"
python3 /srv/dev-bulk/vj-ds41-swarm/fast_lab/vj_hot_client.py --socket "$SOCK" eval \
    -n 32 --sweep 1 --mri --prompt "$PROMPT" > "$OUT_DIR/W54_1d_mri.json"
python3 -c '
import json
d = json.load(open("/srv/dev-bulk/vj-ds41-swarm/wave54_live/W54_1d_mri.json"))
print(f"MRI eval: ok={d.get(\"ok\")} tok_s={d.get(\"tok_s\")} max_tmem_c={d.get(\"max_tmem_c\")} mri_lines={len(d.get(\"mri_lines\", []))}")
for l in d.get("mri_lines", [])[-25:]:
    print(" ", l)
'

echo "--- 1e. Clean Socket Shutdown (AQL drain + VRAM release) ---"
python3 /srv/dev-bulk/vj-ds41-swarm/fast_lab/vj_hot_client.py --socket "$SOCK" shutdown
wait "$SRV_PID"
echo "40L socket server exited cleanly; socket removed=$([ ! -e "$SOCK" ] && echo YES || echo NO)"
sleep 10

# 2. 40L Raw M=1 Lossless A/B: FAST_REPLAY=1 + WOB_AR_OVERLAP=1 + fresh TAG_MRI + Layer-0 real activation dump!
check_rig "W54_2_40L_fast_replay_plus_wob_overlap"
echo ">>> Running W54_2 (FAST_REPLAY=1 + WOB_AR_OVERLAP=1 + TAG_MRI + L0 dump)"
env VJ_DS41_RAW_FAST_REPLAY=1 VJ_DS41_RAW_WOB_AR_OVERLAP=1 \
    VJ_DS41_TAG_MRI=1 VJ_DS41_TAG_MRI_POS=20 \
    VJ_DUMP_LAYER=0 VJ_DUMP_TAG="$OUT_DIR/l0_dump/l0_real" \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$BIN" bench "$VJ_DS41_PACK" --tp 3 --ctx 512 -n 64 --sweep 2 \
    --hsaco-dir "$HSACO" --prompt "$PROMPT" \
    > "$OUT_DIR/W54_2_wob_overlap.log" 2>&1
grep -E "pack run|TAG_MRI|reuse=|upload_calls|raw_wob|sol_mega|total_us" "$OUT_DIR/W54_2_wob_overlap.log" | tail -n 30 || true
sleep 10

# 3. 40L Raw M=1 Turbo (<=5% quality budget, separate from lossless!): MAX_EXPERTS=4 + FAST_REPLAY=1
check_rig "W54_3_40L_raw_turbo_maxexp4"
echo ">>> Running W54_3 (Turbo VEGAJET_DS41_MAX_EXPERTS=4 + FAST_REPLAY=1)"
env VJ_DS41_RAW_FAST_REPLAY=1 VEGAJET_DS41_MAX_EXPERTS=4 \
    HOME=$HOME gpuq run --cards 0,1,2 --max-sec 360 -- \
    "$BIN" bench "$VJ_DS41_PACK" --tp 3 --ctx 512 -n 64 --sweep 2 \
    --hsaco-dir "$HSACO" --prompt "$PROMPT" \
    > "$OUT_DIR/W54_3_turbo_maxexp4.log" 2>&1
grep -E "pack run|reuse=|upload_calls" "$OUT_DIR/W54_3_turbo_maxexp4.log" | tail -n 10 || true

# Attach any captured Layer-0 activations to snapshot
if ls "$OUT_DIR/l0_dump/"* >/dev/null 2>&1; then
    python3 /srv/dev-bulk/vj-ds41-swarm/fast_lab/dump_real_layer_snapshot.py --attach-activations "$OUT_DIR/l0_dump"
fi

echo "=== WAVE-54 LIVE 40L + SOCKET + SNAPSHOT COMPLETE ==="
