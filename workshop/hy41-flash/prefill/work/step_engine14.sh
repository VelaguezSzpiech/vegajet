#!/bin/bash
# step_engine14.sh ROWS TEXT NAME [--split] [--second-set FIRST]: FIRST is the run whose FAIL is only scatter (second_set.py decides), one second set per text, size and way.
# step_engine14.sh ROWS TEXT NAME [--split]   whole model, three cards, one job; started by the coordinator only. TEXT: code | de | tool | arms.
# Verdict: core/hy41_prefill_judge.hpp (rule of 2026-12-26). rc 6: not finished in the time of one job, start the same command again, finished decodings are kept.
# Second half: every layer alone, fed with the state of decoding (core/hy41_prefill_local.hpp). de carries planted errors in an early, a middle and a late layer,
# each must be caught. tool (130 tokens) is the main text: code and de share their first 15 tokens (chat template), forced choices there are one event, not two. A size passes only with code, de and tool passed: then one PASS line "exact" goes to STEPS8.tsv.
# --split: judged alone against whole decoding; stops itself after BUDGET seconds (58) with rc 6, the same command with a new name goes on.
# arms: speed passes only, 768 tokens, each arm forwards and backwards with pauses between: whole, --split (only if it has passed with these rows), tiles of 16, --lean --ahead. The last two must give the bits of whole.
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/prefill/work; O=/srv/dev-bulk/builds/hy41/prefill/engine_v14; N=$1; T=$2; NAME=$3; WAY=${4:-}; FIRST=; [ "$WAY" != --second-set ] || { WAY=; FIRST=${5:-none}; }; [ "${5:-}" != --second-set ] || FIRST=${6:-none}; if [ $T = arms ]; then WAY=--arms; grep -qP "^PASS\t0,1,2\t$N\tv1[34]-[^\t]*\ttext-(tool|de)\t--split$" $W/STEPS8.tsv || { WAY=--arms-without-split; echo "--split has not passed with $N rows: speed passes without it"; }; fi; L=$W/cards/$NAME.log; D=$O/dump-$NAME; . $W/engine_args14.sh
[[ $N =~ ^(32|64|128|256)$ && $T =~ ^(code|de|tool|arms)$ && $WAY =~ ^(|--split|--arms|--arms-without-split)$ ]] || { echo "64, 128 or 256 rows; code, de, tool or arms"; exit 2; }
[ -e $W/NO-CARDS ] && { cat $W/NO-CARDS; exit 4; }; [ ! -e $L ] || { echo "$NAME exists already, take another name"; exit 2; }
[[ $NAME =~ ^v14-[a-z0-9-]+$ ]] || { echo "the name must begin with v14-"; exit 2; }
[ -z "$FIRST" ] || { [[ $T =~ ^(code|de|tool)$ && $WAY =~ ^(|--split)$ ]] || { echo "a second set is for code, de or tool"; exit 2; }; w=whole; [ -z "$WAY" ] || w=split; python3 -B $W/second_set.py allow $FIRST $N $T $w || exit 3; }
passed() { local v='v1[34]-[^\t]*'; [ $1 != 32 ] || v='[^\t]*'; grep -qP "^PASS\t0,1,2\t$1\t$v\texact\t$2$" $W/STEPS8.tsv; }
need=$((N / 2)); [ $N = 32 ] || passed $need whole || { echo "no passed run with $need rows"; exit 3; }     # one size at a time
[ -z "$WAY" ] || passed $N whole || { echo "whole matrices have not passed with $N rows"; exit 3; }
(cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
M=exact; X="Hy4.1 prefill: read $N prompt tokens at once on the whole model${WAY:+ with --split} and compare with decoding one by one, text $T"
# seconds: ESTIMATE from v10-b64 (0.035 s a decoded row, 9 decodings, up to 5 more with forced choices) and from the forecast of 0.34 s a batch of 128
case $T in code) n=33;; de) n=38;; tool) n=130;; arms) n=768;; esac
if [ $T = arms ]; then M=trace; X="Hy4.1 prefill: speed of reading 768 prompt tokens, $N at once, whole model, up to four forms in turns"; q=$([ $WAY = --arms ] && echo 8 || echo 6)
  EXPECT="calculation on the cards about $(awk "BEGIN{printf \"%.0f\", $q*768*0.0027}") s ($q passes of 768 tokens), pauses $((2 * (q - 1))) s, before that loading about 30 s"
else EXPECT="calculation on the cards at most $(awk "BEGIN{printf \"%.0f\", $n*0.035*(${FIRST:+20+}14)+5}") s for text $T ($n tokens), fewer with kept decodings; the program stops itself about $BUDGET s after its start, loading (about 30 s) included"; fi
mkdir -p $D; engine_args $N $T $D $WAY ${FIRST:+--second-set}; before=$(wc -l <$R/CARD-LOG.tsv); rc=0
# kept decodings: read once before the cards are taken. Over 10 s: no start (2026-12-26: a busy disk took 16 to 54 s, three starts got nowhere)
[ $T = arms ] || { mkdir -p $STATE; t0=$(date +%s%N); find $STATE/ -xdev -type f -print0 | xargs -0r cat | wc -c > $D/state-bytes; ms=$((($(date +%s%N) - t0) / 1000000)); echo "STATE $(awk '{printf "%.2f", $1/1e9}' $D/state-bytes) GB read in $ms ms"
  [ $ms -le 10000 ] || { echo "STATE TOO SLOW: not started, no card used. $STATE needs a fast disk"; exit 8; }; }
VJ_LANE=prefill $R/card.sh -c 0,1,2 -t 180 -m $M -d "$X" $NAME -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); printf '%s\t%s\tcard=0,1,2\trows=%s\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $NAME $N $rc "$b" >> $W/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed after $NAME ($N rows): $b" | tee $W/NO-CARDS; exit 9; }; echo "RAS unchanged"
grep -hE '^(AGAINST|JUDGE|PLANT|LOCAL|ARM|MEASURED|HOST|  cache rows|  eight|speed passes|case .*decode_after)' $L || true
if [ $rc = 7 ] && [ -e $L ] && grep -qE "^LOCAL .* rows $N.*: GREY," $L; then echo "RESULT: GREY, no PASS: the rows named above lie between limit and cap. Compute them in the emulator (files grey-*.bin in $D)"; exit 7; fi
[ $rc != 8 ] || { grep -hE "^(STATE|NO PROGRESS)" $L; echo "STOP: no use in starting this again before the cause is gone; nothing is judged"; exit 8; }
[ $rc != 6 ] || { echo "NOT FINISHED: start the same command again with a new NAME"; exit 6; }
if [ $rc = 5 ]; then echo "RESULT: ran to the end, FAIL: next size stays closed"; python3 -B $W/forced.py || true; exit 5; fi
if [ $rc != 0 ]; then [ "$before" = "$(wc -l <$R/CARD-LOG.tsv)" ] && echo "refused before the start, rc=$rc" || echo "engine failed after start rc=$rc ($NAME, $N rows)" | tee $W/NO-CARDS; exit $rc; fi
if [ $T = arms ]; then
  for w in tiles16 savings; do [ "$(grep -cE "^ARM $w round [01]: last logits equal bit by bit" $L)" = 2 ] && grep -qE "^ARM $w caches .*: equal bit by bit" $L && ! grep -q '^ARM   all logits are zero' $L || { echo "$w: bits not shown equal to whole"; exit 5; }; done
  for w in whole tiles16 savings $([ $WAY = --arms ] && echo split); do grep -qE "^MEASURED prefill $w batch=$N " $L || { echo "no speed line for $w"; exit 5; }; done
  printf 'PASS\t0,1,2\t%s\t%s\tspeed\t%s\n' $N $NAME "$WAY" >> $W/STEPS8.tsv; echo "PASS arms"; exit 0; fi
if [ -n "$FIRST" ]; then w=whole; [ -z "$WAY" ] || w=split; python3 -B $W/second_set.py same $FIRST $NAME $N $T $w || exit 5; grep -q "^SECOND SET $T way $w rows $N: judged once over all sixteen" $L || { echo "no verdict over sixteen"; exit 5; }; fi
ok() { [ "$(grep -cE "^JUDGE $1 way $2 rows $N: PASS$" $L)" = 1 ] || { echo "no PASS line of the verdict for $1 $2"; exit 5; }; }
python3 -B $W/forced.py || true
w=whole; [ -z "$WAY" ] || w=split; for T in ${T/+/ }; do ok $T $w; part() { [ "$(grep -cE "^LOCAL $T rows $N$1: PASS," $L)" = 1 ] || { echo "layer check: no PASS line$1"; exit 5; }; }
if [ -z "$WAY" ] && [ -n "$FIRST" ]; then echo "layer check: passed in $FIRST"; elif [ -z "$WAY" ]; then part ""; [ $T != de ] || part " with planted errors"; fi
echo "forced choices: $(grep -cE "^JUDGE   $T way .* forced: pos ([0-9]|1[0-4]) " $L || true) in the first 15 positions (shared by code and de), $(grep -cE "^JUDGE   $T way .* forced: pos (1[5-9]|[2-9][0-9]|[0-9]{3}) " $L || true) behind them"
printf 'PASS\t0,1,2\t%s\t%s\ttext-%s\t%s\n' $N $NAME $T ${WAY:-whole} >> $W/STEPS8.tsv; echo "PASS $T"; done
for t in code de tool; do grep -qP "^PASS\t0,1,2\t$N\tv1[34]-[^\t]*\ttext-$t\t${WAY:-whole}$" $W/STEPS8.tsv || { echo "still open for $N rows: $t"; exit 0; }; done
printf 'PASS\t0,1,2\t%s\t%s\texact\t%s\n' $N $NAME ${WAY:-whole} >> $W/STEPS8.tsv; echo "PASS $N rows ${WAY:-whole}: all three texts"
