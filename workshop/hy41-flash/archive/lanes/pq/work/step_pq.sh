#!/bin/bash
# step_pq.sh CARD NAME PROOF : one job on card 0 or 2 with 64 and 128 rows: old products beside the even streams in one load per probe, checked against double.
# RAS counters before and after; a new count or a failed run closes the cards for this lane (NO-CARDS). No retry.
set -euo pipefail
W=/srv/dev/projects/hy41-flash/pq/work; R=/srv/dev/projects/hy41-flash; N=/srv/dev-bulk/builds/hy41/pq/${V:-v10}; O=/srv/dev-bulk/builds/hy41/prefill/v5
c=$1; n=$2; p=$3; [[ $c =~ ^[02]$ ]] || { echo "card 0 or 2 only"; exit 2; }
[ -e $W/NO-CARDS ] && { cat $W/NO-CARDS; exit 4; }
(cd $N && sha256sum -c --quiet SHA256SUMS) || { echo "files changed after the CPU check"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
l0=$(wc -l < $R/CARD-LOG.tsv); rc=0
cat > $W/step_pq_inner.sh <<'I'
set -euo pipefail; N=$1; O=$2
NEW="$N/vj_hy41_pq_gemm.hsaco"; ATT="$NEW $N/vj_hy41_pq_cache.hsaco $N/vj_hy41_prefill_attn.hsaco old:$O/vj_hy41_prefill_gemm.hsaco old:$O/vj_hy41_prefill_attn.hsaco"
FFN="$NEW $N/vj_hy41_pq_expert.hsaco $N/vj_hy41_prefill_moe.hsaco old:$O/vj_hy41_prefill_gemm.hsaco old:$O/vj_hy41_prefill_expert.hsaco"
$N/hy41_pq_gemm_probe $O/vj_hy41_prefill_gemm.hsaco $NEW 5632 3072 64 720 960 ofr 5 7
$N/hy41_pq_gemm_probe $O/vj_hy41_prefill_gemm.hsaco $NEW 5632 3072 128 720 960 ofr 5 7
for r in 64 128; do $N/hy41_prefill_layer_probe --ab $r $ATT; $N/hy41_prefill_ffn_probe --ab $r 30 $FFN; done
$N/hy41_prefill_ffn_probe --ab 128 22 $FFN; $N/hy41_prefill_ffn_probe --ab 128 10 $FFN
I
TAIL=200 VJ_LANE=pq $R/card.sh -c $c -t 170 -p "$p" -d "Prompt processing with 64 and 128 tokens at once: evenly shared products beside the old ones, exactness checked, one card." "$n" -- env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 bash $W/step_pq_inner.sh $N $O || rc=$?
b=$(ras); printf '%s\t%s\tcard=%s\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" "$n" "$c" "$rc" "$b" >> $W/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed after $n (card $c): $b" | tee $W/NO-CARDS; exit 9; }
if [ $rc != 0 ] && [ "$(wc -l < $R/CARD-LOG.tsv)" != "$l0" ]; then echo "failed after the start, rc=$rc ($n)" | tee $W/NO-CARDS; fi
echo "RAS unchanged, rc=$rc"; exit $rc
