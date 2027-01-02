#!/bin/bash
# step_engine11.sh ROWS TEXT NAME [--split]   whole model, three cards, one job; started by the coordinator only. TEXT: code | de | tool | pair (128 and 256 rows).
# Verdict: core/hy41_prefill_judge.hpp (rule of 2026-12-26). rc 6: not finished in the time of one job, start the same command again, finished decodings are kept.
# Second half: every layer alone, fed with the state of decoding (core/hy41_prefill_local.hpp). de carries planted errors in an early, a middle and a late layer,
# each must be caught. tool (130 tokens) is the main text: code and de share their first 15 tokens (chat template), forced choices there are one event, not two. A size passes only with code, de and tool passed: then one PASS line "exact" goes to STEPS8.tsv.
# pair: whole and --split judged first, then speed passes in turns in the same load: whole, split, tiles of 16, --lean --ahead (the last two must give the bits of whole).
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/prefill/work; O=/srv/dev-bulk/builds/hy41/prefill/engine_v11; N=$1; T=$2; NAME=$3; WAY=${4:-}; [ $T != pair ] || WAY=--arms; L=$W/cards/$NAME.log; D=$O/dump-$NAME; . $W/engine_args11.sh
[[ $N =~ ^(32|64|128|256)$ && $T =~ ^(code|de|tool|code\+tool|pair)$ && $WAY =~ ^(|--split|--arms)$ ]] || { echo "64, 128 or 256 rows; code, de, tool or pair"; exit 2; }
[ -e $W/NO-CARDS ] && { cat $W/NO-CARDS; exit 4; }; [ ! -e $L ] || { echo "$NAME exists already, take another name"; exit 2; }
passed() { grep -qP "^PASS\t0,1,2\t$1\t.*\texact\t$2$" $W/STEPS8.tsv; }
need=$((N / 2)); [ $N = 32 ] || passed $need whole || { echo "no passed run with $need rows"; exit 3; }     # one size at a time
[ -z "$WAY" ] || passed $N whole || { echo "whole matrices have not passed with $N rows"; exit 3; }
(cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
mkdir -p $D; engine_args $N $T $D $WAY; before=$(wc -l <$R/CARD-LOG.tsv); rc=0
VJ_LANE=prefill $R/card.sh -c 0,1,2 -t 180 -m exact -d "Hy4.1 prefill: read $N prompt tokens at once on the whole model and compare with decoding one by one, text $T" $NAME -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); printf '%s\t%s\tcard=0,1,2\trows=%s\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $NAME $N $rc "$b" >> $W/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed after $NAME ($N rows): $b" | tee $W/NO-CARDS; exit 9; }; echo "RAS unchanged"
grep -hE '^(AGAINST|JUDGE|PLANT|LOCAL|ARM|MEASURED|HOST|  cache rows|  eight|speed passes|case .*decode_after)' $L || true
if [ $rc = 7 ] && [ -e $L ] && grep -qE "^LOCAL .* rows $N.*: GREY," $L; then echo "RESULT: GREY, no PASS: the rows named above lie between limit and cap. Compute them in the emulator (files grey-*.bin in $D)"; exit 7; fi
[ $rc != 6 ] || { echo "NOT FINISHED: start the same command again with a new NAME"; exit 6; }
if [ $rc = 5 ]; then echo "RESULT: ran to the end, FAIL: next size stays closed"; python3 -B $W/forced.py || true; exit 5; fi
if [ $rc != 0 ]; then [ "$before" = "$(wc -l <$R/CARD-LOG.tsv)" ] && echo "refused before the start, rc=$rc" || echo "engine failed after start rc=$rc ($NAME, $N rows)" | tee $W/NO-CARDS; exit $rc; fi
ok() { [ "$(grep -cE "^JUDGE $1 way $2 rows $N: PASS$" $L)" = 1 ] || { echo "no PASS line of the verdict for $1 $2"; exit 5; }; }
if [ $T = pair ]; then t=tool; [ $N != 64 ] || t=de; ok $t-whole whole; ok $t-split split; printf 'PASS\t0,1,2\t%s\t%s\ttext-pair\t--split\n' $N $NAME >> $W/STEPS8.tsv; echo "PASS pair"; exit 0; fi
python3 -B $W/forced.py || true
w=whole; [ -z "$WAY" ] || w=split; for T in ${T/+/ }; do ok $T $w; part() { [ "$(grep -cE "^LOCAL $T rows $N$1: PASS," $L)" = 1 ] || { echo "layer check: no PASS line$1"; exit 5; }; }
if [ -z "$WAY" ]; then part ""; [ $T != de ] || part " with planted errors"; fi
echo "forced choices: $(grep -cE "^JUDGE   $T way .* forced: pos ([0-9]|1[0-4]) " $L || true) in the first 15 positions (shared by code and de), $(grep -cE "^JUDGE   $T way .* forced: pos (1[5-9]|[2-9][0-9]|[0-9]{3}) " $L || true) behind them"
printf 'PASS\t0,1,2\t%s\t%s\ttext-%s\t%s\n' $N $NAME $T ${WAY:-whole} >> $W/STEPS8.tsv; echo "PASS $T"; done
for t in code de tool; do grep -qP "^PASS\t0,1,2\t$N\t.*\ttext-$t\t${WAY:-whole}$" $W/STEPS8.tsv || { echo "still open for $N rows: $t"; exit 0; }; done
printf 'PASS\t0,1,2\t%s\t%s\texact\t%s\n' $N $NAME ${WAY:-whole} >> $W/STEPS8.tsv; echo "PASS $N rows ${WAY:-whole}: all three texts"
