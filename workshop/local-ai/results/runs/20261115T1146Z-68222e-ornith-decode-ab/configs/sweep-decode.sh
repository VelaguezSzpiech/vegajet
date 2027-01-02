#!/usr/bin/env bash
# One exclusive GPU slot for the consolidated Ornith decode optimization screen.
#   phase 1  nine env-only arms x 2 rounds on one real prompt (18 loads)
#   phase 2  DTIME host/wait split for the baseline and the fused arm (2 loads)
# Preflight, one flock hold for the whole sweep, release on exit.
# Main-agent diagnostic; not OMP acceptance.
set -euo pipefail
: "${OUT:?Set fresh recorded output directory}"
export HSA_ENABLE_SDMA=0
source /tmp/tb7/ornith-q36-trackB/common.sh
REAL_LOCK=$LOCK
mkdir -p "$OUT"

echo "== PREFLIGHT $(date -u +%FT%TZ)"
gpu_free || { echo "PREFLIGHT FAIL: another process holds the GPUs"; exit 3; }
for f in $HOME/local-ai/run/NO-GPU-STOP $HOME/local-ai/run/TRIPPED; do
  [[ ! -e "$f" ]] || { echo "PREFLIGHT FAIL: latch present $f"; exit 3; }
done
caps=$(cat /sys/class/drm/card*/device/hwmon/hwmon*/power1_cap | tr '\n' ' ')
echo "caps: $caps"
[[ "$caps" == "150000000 150000000 " ]] || { echo "PREFLIGHT FAIL: expected 150 W on both cards"; exit 3; }
for u in mi50-guard vifted mi50-vrmem1-watch mi50-power-cap mi50-clock-lock; do
  systemctl is-active --quiet "$u" || { echo "PREFLIGHT FAIL: $u not active"; exit 3; }
done
for d in /sys/class/drm/card*/device; do
  used=$(cat "$d/mem_info_vram_used" 2>/dev/null || echo 0)
  echo "vram_used $d $used"
  (( used < 500000000 )) || { echo "PREFLIGHT FAIL: VRAM still held on $d"; exit 3; }
done
ls /sys/class/kfd/kfd/proc/ 2>/dev/null | grep -q . && { echo "PREFLIGHT FAIL: KFD process present"; exit 3; }
echo "PREFLIGHT PASS"

exec 9>"$REAL_LOCK"
flock -w 300 9 || { echo "PREFLIGHT FAIL: could not take $REAL_LOCK"; exit 4; }
echo "LOCK HELD $(date -u +%FT%TZ)"
trap 'echo "RELEASING LOCK $(date -u +%FT%TZ)"' EXIT
# run_engine re-flocks $LOCK per load; a nested flock on the same file would deadlock,
# so point it at a private lock file while this script holds the real one.
export LOCK="$OUT/inner.lock"
# production-shaped context: 32K f16 KV (~0.8 GB per card on top of ~22.5 GB of weights)
export CTX="${CTX:-32768}"

TOKENS=$MNT/coding/projects/ornith-prefill-68222e/long10-tokenized.json

echo "== PHASE 1 nine-arm decode screen $(date -u +%FT%TZ)"
bash $MNT/coding/projects/ornith-prefill-68222e/bench-decode-arms.sh
echo "== PHASE 1 done $(date -u +%FT%TZ)"

echo "== PHASE 2 DTIME host/wait diagnostic $(date -u +%FT%TZ)"
mkdir -p "$OUT/dtime"
TOK=$(python3 - "$TOKENS" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
r = next(x for x in p if x['id'] == 'long_code_review')
print(','.join(map(str, r['prompt_ids'])))
PY
)
for arm in a0 a2; do
  extra=()
  [[ "$arm" != a2 ]] || extra=(STRATA_Q36_MOE_OUT_4K=1 STRATA_EXP_MODE=8)
  log="$OUT/dtime/dtime-$arm.log"
  [[ ! -e "$log" ]] || { echo "Refusing overwrite $log" >&2; exit 2; }
  CHUNK=1024 run_engine "$log" STRATA_DENSE_MMQ=1 STRATA_Q36_DTIME=1 STRATA_Q36_DTIME_EVERY=32 \
    "${extra[@]}" -- --tokens "$TOK" --max-new 256 --mtp 3
  printf '%s\t%s\n' "$arm" "$(tg_of "$log")" | tee -a "$OUT/dtime/dtime.tsv"
done
echo "== PHASE 2 done $(date -u +%FT%TZ)"
echo SWEEP_COMPLETE
