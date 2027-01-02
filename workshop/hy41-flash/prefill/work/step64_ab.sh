#!/bin/bash
# step64_ab.sh CARD NAME SLUG -- 64-row alternating A/B (v5 vs v6) single-card run (card 0 or 2 only; never card 1).
# Verifies proof-64.ok on current files, reads RAS counters on all 3 cards before and after, runs layer_probe --ab 64
# and ffn_probe --ab 64 30 through card.sh -p SLUG with VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 and host PrefillBounds.
set -euo pipefail
W=/srv/dev/projects/hy41-flash/prefill/work
O=/srv/dev-bulk/builds/hy41/prefill/v5
c=${1:-0}; n=${2:-v6-64-c${c}}; slug=${3:-prefill-v6-struct}
[[ $c =~ ^[02]$ ]] || { echo "64-row step-by-step allows card 0 or 2 only (never card 1)"; exit 2; }
[ -e "$W/NO-CARDS" ] && { cat "$W/NO-CARDS"; exit 4; }
(cd "$W" && sha256sum -c --quiet proof-64.ok) || { echo "proof-64.ok does not match current files"; exit 3; }

ras() {
  for b in 0c 45 48; do
    for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do
      echo -n "$b.$(basename "$f" _err_count)=$(tr -d ' ' <"$f" | tr '\n' ',') "
    done
  done
}
sum() { grep -oE '(ue|ce|de):[0-9]+' <<<"$1" | cut -d: -f2 | paste -sd+ | bc; }

a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
clog=/srv/dev/projects/hy41-flash/CARD-LOG.tsv
cl_before=$( [ -f "$clog" ] && wc -l <"$clog" || echo 0 )
rc=0
VJ_LANE=prefill /srv/dev/projects/hy41-flash/card.sh \
  -c "$c" -t 120 \
  -p "$slug" \
  -d "Compare v5 baseline against v6 parallel site, values, score and fused GEMMs alternating at 64 tokens on one card with RAS and double checks." \
  "$n" -- \
  env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 \
  bash -c 'set -euo pipefail; O=$1; "$O/layer_probe" --ab 64 "$O/vj_hy41_prefill_gemm.hsaco" "$O/vj_hy41_prefill_attn.hsaco" && "$O/ffn_probe" --ab 64 30 "$O/vj_hy41_prefill_gemm.hsaco" "$O/vj_hy41_prefill_expert.hsaco" "$O/vj_hy41_prefill_moe.hsaco"' _ "$O" || rc=$?
cl_after=$( [ -f "$clog" ] && wc -l <"$clog" || echo 0 )
b=$(ras)
printf '%s\t%s\tcard=%s\trows=64\trc=%s\tbefore=%s\tafter=%s\t%s\n' \
  "$(date '+%m-%d %H:%M:%S')" "$n" "$c" "$rc" "$(sum "$a")" "$(sum "$b")" "$b" >> "$W/RAS.tsv"
if [ "$a" != "$b" ]; then
  echo "RAS counters changed after $n (card $c, 64 rows): $b" | tee "$W/NO-CARDS"
  exit 9
fi
if [ "$rc" != 0 ]; then
  if [ "$cl_after" = "$cl_before" ]; then
    echo "card.sh refused before start rc=$rc ($n, card $c, 64 rows); no CARD-LOG entry, NO-CARDS not written"
  else
    echo "step failed after start rc=$rc ($n, card $c, 64 rows)" | tee "$W/NO-CARDS"
  fi
  exit "$rc"
fi
if gpuq status | grep -q 'closed'; then
  echo "gpuq closed after $n (card $c, 64 rows)" | tee "$W/NO-CARDS"
  exit 9
fi
echo "RAS unchanged, sum $(sum "$b")"
[ "$rc" = 0 ] && printf 'PASS\t%s\t64\t%s\n' "$c" "$n" >> "$W/STEPS.tsv"
exit "$rc"
