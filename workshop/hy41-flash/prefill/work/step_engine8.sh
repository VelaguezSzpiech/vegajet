#!/bin/bash
# step_engine8.sh ROWS NAME exact|speed [--split|--even|--both|--with-even]   whole model, three cards, one job. Started by the coordinator only.
# exact: decode the same tokens one by one plus eight one-bit nudges, prefill, compare best tokens, logits, caches; then a decode step on the prefilled caches,
# and layer values against the decode dump of 12-25 (compare_first3.py). Next batch size only after the last one passed on all cards.
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/prefill/work; O=/srv/dev-bulk/builds/hy41/prefill/engine_v8; N=$1; NAME=$2; MODE=$3; WAY=${4:-}; D=$O/dump-$NAME; . $W/engine_args8.sh
[[ $N =~ ^(32|64|128)$ && $MODE =~ ^(exact|speed)$ ]] || { echo "rows 32, 64 or 128; exact or speed"; exit 2; }
[ -e $W/NO-CARDS ] && { cat $W/NO-CARDS; exit 4; }
case $N in 64) need=32;; 128) need=64;; *) need=;; esac
[ -z "$need" ] || grep -qP "^PASS\t0,1,2\t$need\t.*\texact\t${WAY:-whole}$" $W/STEPS8.tsv 2>/dev/null || { echo "no passed exact run with $need rows (${WAY:-whole}) in STEPS8.tsv"; exit 3; }
[ $MODE = exact ] || grep -qP "^PASS\t0,1,2\t$N\t.*\texact\t${WAY:-whole}$" $W/STEPS8.tsv 2>/dev/null || { echo "no passed exact run with $N rows yet"; exit 3; }
(cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
mkdir -p $D; engine_args $N $MODE $D $WAY; M=exact; X="Hy4.1 prefill: read $N prompt tokens at once on the whole model and compare with decoding one by one"; [ $MODE = exact ] || { M=trace; X="Hy4.1 prefill: speed of reading a 1920 token prompt, $N tokens at once, whole model"; }
before=$(wc -l <$R/CARD-LOG.tsv); rc=0
VJ_LANE=prefill $R/card.sh -c 0,1,2 -t 180 -m "$M" -d "$X" $NAME -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); L=$W/cards/$NAME.log; printf '%s\t%s\tcard=0,1,2\trows=%s\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $NAME $N $rc "$b" >> $W/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed after $NAME ($N rows): $b" | tee $W/NO-CARDS; exit 9; }; echo "RAS unchanged"
grep -hE '^(AGAINST|  cache rows|  eight|MEASURED|case .*decode_after)' $L || true
if grep -q '^AGAINST.*: FAIL' $L 2>/dev/null; then echo "RESULT: ran to the end, values DIFFER: next size stays closed"; exit 5; fi
if [ $rc != 0 ]; then [ "$before" = "$(wc -l <$R/CARD-LOG.tsv)" ] && echo "refused before the start, rc=$rc" || echo "engine failed after start rc=$rc ($NAME, $N rows)" | tee $W/NO-CARDS; exit $rc; fi
if [ $MODE = exact ]; then grep -q '^AGAINST.*: PASS' $L; case $N in 32) c=en;; 64) c=de;; 128) c=tool;; esac; [ -n "$WAY" ] || python3 -B $W/compare_first3.py $D /srv/dev-bulk/builds/hy41/core/dump-first12 --cases $c || echo "layer dump of 12-25 differs above 1e-4: read it, not judged"; fi
printf 'PASS\t0,1,2\t%s\t%s\t%s\t%s\n' $N $NAME $MODE "${WAY:-whole}" >> $W/STEPS8.tsv; echo PASS
