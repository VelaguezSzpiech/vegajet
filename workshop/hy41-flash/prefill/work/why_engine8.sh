#!/bin/bash
# why_engine8.sh 64|32 NAME   DIAGNOSIS, not a gate: text de again (64 rows at once, or 32 + 6) with --explain. Same modules and launches as eng8-b64 plus copies
# of the router logits and chosen experts. Never writes a PASS to STEPS8.tsv. Started by the coordinator only. rc 5 (values differ) is expected at 64.
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/prefill/work; O=/srv/dev-bulk/builds/hy41/prefill/engine_why; N=$1; NAME=$2
[[ $N =~ ^(32|64)$ ]] || { echo "rows 32 or 64"; exit 2; }
[ -e $W/NO-CARDS ] && { cat $W/NO-CARDS; exit 4; }
grep -qP "^PASS\t0,1,2\t32\t.*\texact\twhole$" $W/STEPS8.tsv || { echo "no passed exact run with 32 rows"; exit 3; }
(cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed"; exit 3; }
. $W/build_why.sh lib; args $N; set -euo pipefail
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
D=$O/dump-$NAME; mkdir -p $D; A=("${A[@]//$O\/dump-dry/$D}"); before=$(wc -l <$R/CARD-LOG.tsv); rc=0
VJ_LANE=prefill $R/card.sh -c 0,1,2 -t 180 -m exact -d "Hy4.1 prefill: find out why reading 64 tokens at once gives other values than decoding: expert choices compared, decoding repeated with the choices of the prefill" $NAME -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); L=$W/cards/$NAME.log; printf '%s\t%s\tcard=0,1,2\trows=%s\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $NAME $N $rc "$b" >> $W/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed after $NAME: $b" | tee $W/NO-CARDS; exit 9; }; echo "RAS unchanged"
grep -hE '^(AGAINST|  cache rows|  eight|WHY|case .*decode_after)' $L || true
if [ $rc != 0 ] && [ $rc != 5 ]; then [ "$before" = "$(wc -l <$R/CARD-LOG.tsv)" ] && echo "refused before the start, rc=$rc" || echo "engine failed after start rc=$rc ($NAME, $N rows)" | tee $W/NO-CARDS; exit $rc; fi
grep -q '^WHY .*against decoding' $L && echo "DIAGNOSIS COMPLETE rc=$rc"
