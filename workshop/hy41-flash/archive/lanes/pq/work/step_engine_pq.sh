#!/bin/bash
# step_engine_pq.sh BATCH NAME MODE [EXTRA...]
# Whole 42-layer 3-card real-weights prefill + decode-after-prefill run with RAS before/after on all 3 cards.
# WAIT for coordinator clearance of READY-ENGINE-3CARD before running (Card 1 participates for the first time).
# MODE:
#   exact32  -> --batch 32 --one-step --all-logits --decode-after 1 on en.i32 (dumps 0,1,16,30,31) + compare_first3.py
#   exact64  -> --batch 64 --allow-large-batch --one-step --all-logits --decode-after 1 on de.i32 (dumps 0,1,16,37,38) + compare_first3.py
#   exact128 -> --batch 128 --allow-large-batch --all-logits --decode-after 1 on tool.i32 (2 chunks, dumps 0,1,16,219,220) + compare_first3.py
#   speed    -> timed run (--batch BATCH, --repeat 3, --decode-after 1, no dump overhead, real tok/s incl. table reads + exchange)
set -euo pipefail
W=/srv/dev/projects/hy41-flash/pq/work
O=/srv/dev-bulk/builds/hy41/pq/engine_pq
R=/srv/dev/projects/hy41-flash
M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
T=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00002-of-00002.gguf
P=$R/ref/work/golden
REF=/srv/dev-bulk/builds/hy41/core/dump-first12

BATCH=${1:-32}; NAME=${2:-eng3-b32}; MODE=${3:-exact32}; shift 3 || true
[[ $BATCH =~ ^(32|64|128)$ ]] || { echo "BATCH must be 32, 64, or 128"; exit 2; }
[ -e "$W/NO-CARDS" ] && { cat "$W/NO-CARDS"; exit 4; }
(cd "$O/mod" && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet) || { echo "engine_v7/mod/SHA256SUMS mismatch"; exit 3; }

ras() {
  for b in 0c 45 48; do
    for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do
      echo -n "$b.$(basename "$f" _err_count)=$(tr -d ' ' <"$f" | tr '\n' ',') "
    done
  done
}
sum() { grep -oE '(ue|ce|de):[0-9]+' <<<"$1" | cut -d: -f2 | paste -sd+ | bc; }

a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
clog=$R/CARD-LOG.tsv
cl_before=$( [ -f "$clog" ] && wc -l <"$clog" || echo 0 )

DUMP="$O/dump-$NAME"
LARGE=()
[ "$BATCH" -ge 64 ] && LARGE=(--allow-large-batch)
CARD_MODE=exact
CASE_NAME=""
ENGINE_ARGS=()
case "$MODE" in
  exact32)
    CASE_NAME=en
    DESC="Run one 32-token real-weight prefill batch plus one decode step across all 42 layers on three cards and compare against decode dumps."
    ENGINE_ARGS=(--batch 32 --context 2048 --one-step --all-logits --decode-after 1 --case "en:$P/en.i32:0,1,16,30,31" --out "$DUMP")
    ;;
  exact64)
    CASE_NAME=de
    DESC="Run one 64-token real-weight prefill batch plus one decode step across all 42 layers on three cards and compare against decode dumps."
    ENGINE_ARGS=(--batch 64 --allow-large-batch --context 2048 --one-step --all-logits --decode-after 1 --case "de:$P/de.i32:0,1,16,37,38" --out "$DUMP")
    ;;
  exact128)
    CASE_NAME=tool
    DESC="Run 128-token real-weight prefill batches plus one decode step across all 42 layers on three cards and compare against decode dumps."
    ENGINE_ARGS=(--batch 128 --allow-large-batch --context 2048 --all-logits --decode-after 1 --case "tool:$P/tool.i32:0,1,16,219,220" --out "$DUMP")
    ;;
  speed)
    CARD_MODE=trace
    DESC="Measure whole 42-layer real-weight prefill tokens per second including exchange, Engram reads, and one decode step on three cards."
    ENGINE_ARGS=(--batch "$BATCH" "${LARGE[@]}" --context 2048 --repeat 6 --ab --case "long:/srv/dev-bulk/builds/hy41/pq/long1920.i32")
    ;;
  *)
    echo "Unknown MODE $MODE (expected exact32|exact64|exact128|speed)"; exit 2 ;;
esac
mkdir -p "$DUMP"

rc=0
VJ_LANE=pq "$R/card.sh" \
  -c 0,1,2 -t 180 -m "$CARD_MODE" -d "$DESC" "$NAME" -- \
  "$R/memguard.sh" 20 \
  env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 \
  "$O/hy41_prefill_engine" \
  --model "$M" --table "$T" --mod "$O/mod" \
  "${ENGINE_ARGS[@]}" "$@" || rc=$?

cl_after=$( [ -f "$clog" ] && wc -l <"$clog" || echo 0 )
b=$(ras)
printf '%s\t%s\tcard=0,1,2\trows=%s\trc=%s\tbefore=%s\tafter=%s\t%s\n' \
  "$(date '+%m-%d %H:%M:%S')" "$NAME" "$BATCH" "$rc" "$(sum "$a")" "$(sum "$b")" "$b" >> "$W/RAS.tsv"
if [ "$a" != "$b" ]; then
  echo "RAS counters changed after $NAME (cards 0,1,2, $BATCH rows): $b" | tee "$W/NO-CARDS"
  exit 9
fi
if [ "$rc" != 0 ]; then
  if [ "$cl_after" = "$cl_before" ]; then
    echo "card.sh refused before start rc=$rc ($NAME, cards 0,1,2, $BATCH rows); no CARD-LOG entry, NO-CARDS not written"
  else
    echo "3-card engine failed after start rc=$rc ($NAME, cards 0,1,2, $BATCH rows)" | tee "$W/NO-CARDS"
  fi
  exit "$rc"
fi
if gpuq status | grep -q 'closed'; then
  echo "gpuq closed after $NAME (cards 0,1,2, $BATCH rows)" | tee "$W/NO-CARDS"
  exit 9
fi
echo "RAS unchanged, sum $(sum "$b")"
if [ -n "$CASE_NAME" ]; then
  python3 -B "$R/prefill/work/compare_first3.py" "$DUMP" "$REF" --cases "$CASE_NAME"
fi
printf 'PASS\t0,1,2\t%s\t%s\n' "$BATCH" "$NAME" >> "$W/STEPS.tsv"
exit 0
