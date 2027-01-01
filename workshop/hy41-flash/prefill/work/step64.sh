#!/bin/bash
# step64.sh CARD NAME -- First 64-row single-card run (owner's step-by-step order: card 0 then card 2; never card 1).
# Verifies proof-64.ok on current files, reads RAS counters on all three cards before and after, runs one real layer
# (attention + HC via layer_probe + MoE FFN via ffn_probe) at 64 rows with VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 and
# host-side PrefillBounds (+ negative fault test) before the first launch.
set -euo pipefail
W=/srv/dev/projects/hy41-flash/prefill/work
O=/srv/dev-bulk/builds/hy41/prefill/v5
c=${1:-0}; n=${2:-v5-64-c${c}}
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
rc=0
VJ_LANE=prefill /srv/dev/projects/hy41-flash/card.sh \
  -c "$c" -t 120 \
  -m "fix: first 64-row run, owner's step-by-step order" \
  -d "Run 64-row attention and FFN prefill layer baseline on one card with host address bounds and check accuracy against double." \
  "$n" -- \
  env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 \
  bash -c 'set -euo pipefail; O=$1; "$O/layer_probe" 64 "$O/vj_hy41_prefill_gemm.hsaco" "$O/vj_hy41_prefill_attn.hsaco" && "$O/ffn_probe" 64 30 "$O/vj_hy41_prefill_gemm.hsaco" "$O/vj_hy41_prefill_expert.hsaco" "$O/vj_hy41_prefill_moe.hsaco"' _ "$O" || rc=$?
b=$(ras)
printf '%s\t%s\tcard=%s\trows=64\trc=%s\tbefore=%s\tafter=%s\t%s\n' \
  "$(date '+%m-%d %H:%M:%S')" "$n" "$c" "$rc" "$(sum "$a")" "$(sum "$b")" "$b" >> "$W/RAS.tsv"
if [ "$a" != "$b" ]; then
  echo "RAS counters changed after $n (card $c, 64 rows): $b" | tee "$W/NO-CARDS"
  exit 9
fi
if [ "$rc" != 0 ]; then echo "step failed rc=$rc ($n, card $c, 64 rows)" | tee "$W/NO-CARDS"; exit "$rc"; fi
if gpuq status | grep -q 'closed'; then
  echo "gpuq closed after $n (card $c, 64 rows)" | tee "$W/NO-CARDS"
  exit 9
fi
echo "RAS unchanged, sum $(sum "$b")"
[ "$rc" = 0 ] && printf 'PASS\t%s\t64\t%s\n' "$c" "$n" >> "$W/STEPS.tsv"
exit "$rc"
