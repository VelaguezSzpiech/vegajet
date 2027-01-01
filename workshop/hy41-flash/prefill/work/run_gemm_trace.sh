#!/bin/bash
# run_gemm_trace.sh NAME CARD [EXTRA...]
# PREPARED ONLY — DO NOT RUN while NO-CARDS stands or without coordinator clearance!
# Runs the wave-level Q8 product trace on card 0 or 2 across kv_a, gate_qa_win, out_win, shared_down
# at 96 and 128 rows and chunk sizes 128, 256, 512, 1024 (one card job, RAS checked before & after).
set -euo pipefail
R=/srv/dev/projects/hy41-flash
W=$R/prefill/work
O=/srv/dev-bulk/builds/hy41/prefill/gemm_trace
NAME=${1:?usage: run_gemm_trace.sh NAME CARD [EXTRA...]}
CARD=${2:?usage: run_gemm_trace.sh NAME CARD [EXTRA...]}
shift 2 || true
[[ $CARD =~ ^[02]$ ]] || { echo "card must be 0 or 2"; exit 2; }
[ -e "$W/NO-CARDS" ] && { cat "$W/NO-CARDS"; exit 4; }
(cd "$O" && sha256sum -c --quiet SHA256SUMS.trace) || { echo "SHA256SUMS.trace mismatch"; exit 3; }

ras() {
  for b in 0c 45 48; do
    for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do
      echo -n "$b.$(basename "$f" _err_count)=$(tr -d ' ' <"$f" | tr '\n' ',') "
    done
  done
}
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }

rc=0
VJ_LANE=prefill "$R/card.sh" -c "$CARD" -t 90 \
  -m "fix: wave-level Q8 product trace requested by coordinator 14:26 to locate where base products lose time" \
  -d "Trace per-wave product, partial-sum store, and join times on base Q8 kernels across four shapes and chunk sizes 128 to 1024." \
  "$NAME" -- timeout 75 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 \
  "$O/hy41_prefill_gemm_trace" "$O" --rows 96 128 --csv "$O/$NAME.csv" "$@" || rc=$?

b=$(ras)
printf '%s\t%s\tcard=%s\trows=96,128\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" "$NAME" "$CARD" "$rc" "$b" >> "$W/RAS.tsv"
[ "$a" = "$b" ] || { echo "RAS counters changed after $NAME: $b" | tee "$W/NO-CARDS"; exit 9; }
echo "RAS unchanged"
exit "$rc"
