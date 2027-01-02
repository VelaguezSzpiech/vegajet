#!/usr/bin/env bash
# 2-second 3x MI50 smoke validator on the 2-layer exact-geometry ds41-twin2 pack (~2.5-6 GiB).
# Validates C++ lowering, BAR0 AllReduce, AQL replay (reuse=1), and VJ_PARITY_TRACE=1 before touching the 88.6 GB pack.
set -euo pipefail
export HOME=$HOME
source /srv/dev-bulk/vj-ds41-swarm/BEST_DS41_ENV.sh

TWIN2=/srv/dev-bulk/vj-ds41-swarm/packs/ds41-twin2
BIN="${VJ_DS41_BIN:-/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/vegajet}"
HSACO="${VJ_DS41_HSACO_DIR:-/srv/dev-bulk/vj-ds41-swarm/repo/build-gpu/hsaco}"
EXTRA_ENV=()
TRACE=0
N_TOK=16
EXPECTED_LAUNCHES="${VJ_EXPECTED_TWIN2_LAUNCHES:-0}"
AUTO_TRACE_ON_FAIL=1

while [ "$#" -gt 0 ]; do
    case "$1" in
        --trace) TRACE=1; shift ;;
        --no-auto-trace) AUTO_TRACE_ON_FAIL=0; shift ;;
        --expected-launches) EXPECTED_LAUNCHES="$2"; shift 2 ;;
        -n) N_TOK="$2"; shift 2 ;;
        --bin) BIN="$2"; shift 2 ;;
        --hsaco-dir) HSACO="$2"; shift 2 ;;
        *) EXTRA_ENV+=("$1"); shift ;;
    esac
done

for c in 1 2 3; do
    t=$(cat /sys/class/drm/card$c/device/hwmon/hwmon*/temp3_input 2>/dev/null || echo 999000)
    tc=$((t / 1000))
    ue=$(awk '/^ue:/{print $2}' /sys/class/drm/card$c/device/ras/umc_err_count 2>/dev/null || echo 99)
    de=$(awk '/^de:/{print $2}' /sys/class/drm/card$c/device/ras/umc_err_count 2>/dev/null || echo 99)
    if [ "$tc" -ge 75 ] || [ "$ue" -ne 0 ] || [ "$de" -ne 0 ]; then
        echo "ABORT: card$c TMem=${tc}C ue=${ue} de=${de}" >&2; exit 2
    fi
done

if [ "$TRACE" -eq 1 ]; then
    EXTRA_ENV+=(VJ_PARITY_TRACE=1)
fi

LOG=$(mktemp /dev/shm/vj_twin2_XXXXXX.log)
trap 'rm -f "$LOG"' EXIT

echo "=== [TWIN2 2-LAYER 3x MI50 SMOKE] bin=$BIN n=$N_TOK trace=$TRACE expected_launches=$EXPECTED_LAUNCHES ==="
set +e
env "${EXTRA_ENV[@]}" HOME=$HOME gpuq run --cards 0,1,2 --max-sec 90 -- \
    "$BIN" bench "$TWIN2" --layers 0 --tp 3 --ctx 512 -n "$N_TOK" --sweep 2 \
    --hsaco-dir "$HSACO" \
    --prompt "Explain the difference between a mutex and a semaphore in two sentences." 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}
set -e

if [ "$RC" -eq 0 ] && [ "$EXPECTED_LAUNCHES" -gt 0 ]; then
    GOT_L=$(grep -oE 'launches=[0-9]+|matched [0-9]+/[0-9]+ launches' "$LOG" | tail -n 1 | grep -oE '[0-9]+$' || true)
    if [ -n "$GOT_L" ] && [ "$GOT_L" -ne "$EXPECTED_LAUNCHES" ]; then
        echo "FAIL: LAUNCH_COUNT_INVARIANT violated (got $GOT_L != expected $EXPECTED_LAUNCHES)" >&2
        RC=3
    fi
fi

if [ "$RC" -ne 0 ] && [ "$TRACE" -eq 0 ] && [ "$AUTO_TRACE_ON_FAIL" -eq 1 ]; then
    echo "=== [TWIN2 AUTO-PARITY-TRACE] Run failed (rc=$RC); re-running 1-step with VJ_PARITY_TRACE=1 ===" >&2
    sleep 4
    env "${EXTRA_ENV[@]}" VJ_PARITY_TRACE=1 HOME=$HOME gpuq run --cards 0,1,2 --max-sec 90 -- \
        "$BIN" bench "$TWIN2" --layers 0 --tp 3 --ctx 512 -n 2 --sweep 1 \
        --hsaco-dir "$HSACO" \
        --prompt "Explain the difference between a mutex and a semaphore in two sentences." || true
fi
exit "$RC"
