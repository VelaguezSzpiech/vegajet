#!/bin/bash
# step_engine18.sh ROWS code|de|tool NAME [--split|--values|--dense|--latents|--all64] [--second-set FIRST]   judged run, whole model, three cards, one job; started by the coordinator only. --values: values of the attention core as even streams, other order of sums, so verdict and layer check.
# step_engine18.sh ROWS arms NAME LIST        speed passes in one load, whole first, e.g. whole,sites_v1,values. sites_v1, tiles16 and savings must give the bits of whole (last logits, all cache rows). split and values need their PASS with these rows first.
# Verdict: core/hy41_prefill_judge.hpp (rule of 2026-12-26). rc 6: not finished in the time of one job, start the same command again, finished decodings are kept.
# Second half: every layer alone, fed with the state of decoding (core/hy41_prefill_local.hpp). de carries planted errors in an early, a middle and a late layer,
# each must be caught. tool (130 tokens) is the main text: code and de share their first 15 tokens (chat template), forced choices there are one event, not two. A size passes only with code, de and tool passed: then one PASS line "exact" goes to STEPS8.tsv.
# --split: judged alone against whole decoding; stops itself after BUDGET seconds (58) with rc 6, the same command with a new name goes on.
# whole of this engine has the new sites: its text runs of v13 count only once an arms run here shows sites_v1 bit-equal in the same load.
set -euo pipefail
R=/srv/dev/projects/hy41-flash; W=$R/prefill/work; O=/srv/dev-bulk/builds/hy41/prefill/engine_v18; N=$1; T=$2; NAME=$3; WAY=${4:-}; FIRST=; [ "$WAY" != --second-set ] || { WAY=; FIRST=${5:-none}; }; [ "${5:-}" != --second-set ] || FIRST=${6:-none}; ARMS=; [ $T != arms ] || { ARMS=$WAY; WAY=--arm-list; }; L=$W/cards/$NAME.log; D=$O/dump-$NAME; . $W/engine_args18.sh
[[ $N =~ ^(64|128|256)$ && $T =~ ^(code|de|tool|arms|yard[1-4])$ && $WAY =~ ^(|--split|--values|--all64|--dense|--latents|--products|--full64|--arm-list)$ ]] || { echo "64, 128 or 256 rows; code, de, tool or arms"; exit 2; }
way=whole; case $WAY in --split) way=split;; --values) way=values;; --all64) way=all64;; --dense) way=dense;; --latents) way=latents;; --products) way=products;; --full64) way=full64;; esac
# dense products: no verdict before replay and layer check in the emulator have passed with the piece lengths of these rows (order of 2026-12-26). DENSE-OK holds the numbers of rows that have.
[[ $T = arms || ! $WAY =~ ^--(all64|dense|latents|products|full64)$ ]] || grep -qx "$N" $W/DENSE-OK 2>/dev/null || { echo "dense with $N rows: layer check in the emulator has not passed yet, no verdict run"; exit 3; }
# New series (decision of 2026-12-26): verdicts of --dense and --all64 only with the yardstick over four texts, confirmed beforehand, and after the state test has passed with this engine.
[[ $T = arms || ! $WAY =~ ^--(all64|dense|latents|products|full64)$ ]] || { [ -e $W/YARDSTICK-OK ] && [ "$(tail -1 $W/state_test18.log 2>/dev/null)" = "STATE TEST PASS" ] && [ $W/state_test18.log -nt $O/hy41_prefill_engine ]; } || { echo "no verdict run of $WAY: the yardstick over four texts is not confirmed or the state test has not passed with this engine"; exit 3; }
[ $T != arms ] || [[ $ARMS =~ ^(whole|exact64)(,(sites_v1|values|tiles16|savings|split|dense|latents|math64|all64|relay|exact64|products|full64|fullmath))+$ ]] || { echo "arms: whole first, then sites_v1, values, tiles16, savings, split"; exit 2; }
python3 -B $W/modcheck.py check $W/../src $O/mod || exit 3
# New series (full64): judged are de and code by the rule as before and yard1 to yard4 by the yardstick, each text ONCE, then the sum over the four texts. The full old tool prompt runs along as information and decides nothing.
if [[ $T = yard* ]]; then [ "$WAY" = --full64 ] && [ $N = 64 ] || { echo "the yardstick is for --full64 with 64 rows"; exit 2; }
  (cd $W/../src && git diff --quiet HEAD -- tests/data/hy41_yardstick core/hy41_prefill_judge.hpp core/hy41_prefill_local.hpp) || { echo "texts or limits are not as committed"; exit 3; }; fi
[[ $T = arms || $WAY != --full64 ]] || ! grep -qP "^(PASS|FAIL)\t0,1,2\t$N\tv18-[^\t]*\ttext-$T\t--full64$" $W/STEPS8.tsv || { echo "$T is already judged: one series, no repeat"; exit 3; }
[ -e $W/NO-CARDS ] && { cat $W/NO-CARDS; exit 4; }; [ ! -e $L ] || { echo "$NAME exists already, take another name"; exit 2; }
[[ $NAME =~ ^v18-[a-z0-9-]+$ ]] || { echo "the name must begin with v18-"; exit 2; }
[ -z "$FIRST" ] || { [[ $T =~ ^(code|de|tool)$ && $WAY =~ ^(|--split|--values|--all64|--dense|--latents|--products|--full64)$ ]] || { echo "a second set is for code, de or tool"; exit 2; }; w=$way; python3 -B $W/second_set.py allow $FIRST $N $T $w || exit 3; }
passed() { local v='v1[345678]-[^\t]*'; [ $1 != 32 ] || v='[^\t]*'; grep -qP "^PASS\t0,1,2\t$1\t$v\texact\t$2$" $W/STEPS8.tsv; }
need=$((N / 2)); [ $N = 32 ] || passed $need whole || { echo "no passed run with $need rows"; exit 3; }     # one size at a time
UNJUDGED=; for w in split values dense latents math64 all64 products full64 fullmath; do [[ ,$ARMS, != *,$w,* ]] || grep -qP "^PASS\t0,1,2\t$N\tv1[5678]-[^\t]*\ttext-(tool|de|code)\t--$w$" $W/STEPS8.tsv || UNJUDGED+=" $w"; done; [ -z "$UNJUDGED" ] || echo "UNJUDGED arms, speed only, no value is approved:$UNJUDGED"      # decision of the coordinator, 2026-12-26
[ -z "$WAY" ] || passed $N whole || { echo "whole matrices have not passed with $N rows"; exit 3; }
(cd $O && sha256sum -c --quiet SHA256SUMS.engine) || { echo "build changed"; exit 3; }
ras() { for b in 0c 45 48; do for f in /sys/bus/pci/devices/0000:$b:00.0/ras/{umc,gfx,sdma,mmhub}_err_count; do echo -n "$b.$(basename $f _err_count)=$(tr -d ' ' <$f | tr '\n' ',') "; done; done; }
a=$(ras); [ "$(wc -w <<<"$a")" = 12 ] || { echo "RAS counters not readable"; exit 3; }
M=exact; X="Hy4.1 prefill: read $N prompt tokens at once on the whole model${WAY:+ with $WAY} and compare with decoding one by one, text $T"
# seconds: ESTIMATE from v10-b64 (0.035 s a decoded row, 9 decodings, up to 5 more with forced choices) and from the forecast of 0.34 s a batch of 128
case $T in code) n=33;; de) n=38;; tool|yard[1-4]) n=130;; arms) n=${ARMTOK:-384}; export ARMTOK=$n; [[ $n =~ ^(384|1920)$ ]] || { echo "ARMTOK: 384 or 1920"; exit 2; };; esac
if [ $T = arms ]; then M=trace; X="Hy4.1 prefill: speed of reading $n prompt tokens, $N at once, whole model, forms in turns: $ARMS"; q=$((2 * $(tr , "\n" <<<$ARMS | wc -l)))
  [ $n -le 384 ] || { [ $q -le 6 ] && [ ${PAUSE:-1} -ge 12 ]; } || { echo "over $n positions at most 3 arms and PAUSE=12 or more (heat, v17-b64-arms1920)"; exit 2; }
  EXPECT="calculation on the cards about $(awk "BEGIN{printf \"%.0f\", $q*$n*($n > 384 ? 0.0032 : 0.0027)}") s ($q passes of $n tokens), pauses $(((q - 1) * ${PAUSE:-1})) s, before that loading about 30 s"
else EXPECT="calculation on the cards at most $(awk "BEGIN{printf \"%.0f\", $n*0.035*(${FIRST:+20+}14)+5}") s for text $T ($n tokens), fewer with kept decodings; the program stops itself about $BUDGET s after its start, loading (about 30 s) included"; fi
mkdir -p $D; engine_args $N $T $D $WAY $ARMS ${FIRST:+--second-set}; before=$(wc -l <$R/CARD-LOG.tsv); rc=0
# kept decodings: read once before the cards are taken. Over 10 s: no start (2026-12-26: a busy disk took 16 to 54 s, three starts got nowhere)
[ $T = arms ] || { mkdir -p $STATE; t0=$(date +%s%N); find $STATE/ -xdev -type f -print0 | xargs -0r cat | wc -c > $D/state-bytes; ms=$((($(date +%s%N) - t0) / 1000000)); echo "STATE $(awk '{printf "%.2f", $1/1e9}' $D/state-bytes) GB read in $ms ms"
  [ $ms -le 10000 ] || { echo "STATE TOO SLOW: not started, no card used. $STATE needs a fast disk"; exit 8; }; }
VJ_LANE=prefill $R/card.sh -c 0,1,2 -t 180 -m $M -d "$X" $NAME -- $R/memguard.sh 20 env VJ_VRAM_KERNARG=1 VJ_CODE_VRAM=1 $O/hy41_prefill_engine "${A[@]}" || rc=$?
b=$(ras); printf '%s\t%s\tcard=0,1,2\trows=%s\trc=%s\t%s\n' "$(date '+%m-%d %H:%M:%S')" $NAME $N $rc "$b" >> $W/RAS.tsv
[ "$a" = "$b" ] || { echo "RAS counters changed after $NAME ($N rows): $b" | tee $W/NO-CARDS; exit 9; }; echo "RAS unchanged"
[ -z "${UNJUDGED:-}" ] || echo "UNJUDGED:$UNJUDGED"
grep -hE '^(YARD|JUDGED|DECODINGS|STATE|TURNS|PASS SPEED|PASS PART|AGAINST|JUDGE|PLANT|LOCAL|ARM|MEASURED|HOST|  cache rows|  eight|speed passes|case .*decode_after)' $L || true
if [ $rc = 7 ] && [ -e $L ] && grep -qE "^LOCAL .* rows $N.*: GREY," $L; then echo "RESULT: GREY, no PASS: the rows named above lie between limit and cap. Compute them in the emulator (files grey-*.bin in $D)"; exit 7; fi
[ $rc != 8 ] || { grep -hE "^(STATE|NO PROGRESS)" $L; echo "STOP: no use in starting this again before the cause is gone; nothing is judged"; exit 8; }
[ $rc != 6 ] || { echo "NOT FINISHED: start the same command again with a new NAME"; exit 6; }
if [[ $rc = 5 && $WAY = --full64 && $T = tool ]]; then echo "INFORMATION tool: outside the old rule. Decides nothing in this series"; exit 0; fi
if [[ $rc = 5 && $WAY = --full64 && $T != arms ]]; then printf 'FAIL\t0,1,2\t%s\t%s\ttext-%s\t%s\n' $N $NAME $T $WAY >> $W/STEPS8.tsv; echo "$T: FAIL, final, the series is over"; fi
if [ $rc = 5 ]; then echo "RESULT: ran to the end, FAIL: next size stays closed"; python3 -B $W/forced.py || true; exit 5; fi
if [ $rc != 0 ]; then [ "$before" = "$(wc -l <$R/CARD-LOG.tsv)" ] && echo "refused before the start, rc=$rc" || echo "engine failed after start rc=$rc ($NAME, $N rows)" | tee $W/NO-CARDS; exit $rc; fi
if [ $T = arms ]; then
  # against whole in the same direction, time of the cards over the whole pass. Rule of 2026-12-26 for the even values: under 15 us a token in one of the two directions = OUT.
  awk -v T=$n -v base=${ARMS%%,*} '/^PASS SPEED /{r=$5; w=$3; for(i=1;i<=NF;i++){if($i=="cards")c=$(i+1); if($i=="wall")a=$(i+1)}; C[w,r]=c; A[w,r]=a; d[r]=$6; if(!(w in s)){s[w]=1; o[++n]=w}}
    END{for(i=1;i<=n;i++){w=o[i]; if(w==base)continue; m=1e9; t="SAVES " w " against " base ":"; for(r=0;r<2;r++) if(((w,r) in C)&&((base,r) in C)){x=C[base,r]-C[w,r]; if(x<m)m=x; t=t sprintf(" %s cards %.1f wall %.1f us/tok;",d[r],x,A[base,r]-A[w,r])} else m=-1e9; if(m<-1e8)t=t " a direction is missing"; else if(w=="values")t=t (m<15?" under 15: OUT":" at least 15 in both: stays in"); else if(w=="latents"&&T==1920&&base=="whole")t=t (m<30?" under 30: OUT for good":" at least 30 in both: KEEP"); print t}
      if((("products",0) in C)&&(("dense",0) in C)&&(("products",1) in C)&&(("dense",1) in C)){x=C["dense",0]-C["products",0]; y=C["dense",1]-C["products",1]; print "SAVES products against dense: " d[0] " " x ", " d[1] " " y " us/tok on the cards; " ((x<y?x:y)<40?"under 40: OUT":"at least 40 in both: KEEP")}}' $L
  for w in ${ARMS//,/ }; do grep -qE "^MEASURED prefill $w batch=$N " $L || { echo "no speed line for $w"; exit 5; }; [[ $w =~ ^(sites_v1|tiles16|savings|relay|exact64)$ ]] || continue
    [ "$(grep -cE "^ARM $w round [01]: last logits equal bit by bit" $L)" = 2 ] && grep -qE "^ARM $w caches .*: equal bit by bit" $L && ! grep -q '^ARM   all logits are zero' $L || { echo "$w: bits not shown equal to whole"; exit 5; }; done
  for pq in all64:dense full64:fullmath; do x=${pq%:*} y=${pq#*:}; [[ ,$ARMS, = *,$x,* && ,$ARMS, = *,$y,* ]] || { [[ ,$ARMS, != *,$x,* ]] || { echo "$x without its partner $y: bits not shown"; exit 5; }; continue; }
    [ "$(grep -cE "^ARM $x round [01] against $y: last logits equal bit by bit" $L)" = 2 ] && grep -qE "^ARM ($x|$y) round 0 against $y: .* three cards, [1-9][0-9.]* MB: equal bit by bit" $L && ! grep -qE "^ARM ($x|$y) .*DIFFER" $L || { echo "$x: bits not shown equal to $y"; exit 5; }; done
  printf 'PASS\t0,1,2\t%s\t%s\tspeed\t%s\n' $N $NAME "$ARMS${UNJUDGED:+ UNJUDGED:$UNJUDGED}" >> $W/STEPS8.tsv; echo "PASS arms"; exit 0; fi
if [ -n "$FIRST" ]; then w=$way; python3 -B $W/second_set.py same $FIRST $NAME $N $T $w || exit 5; grep -q "^SECOND SET $T way $w rows $N: judged once over all sixteen" $L || { echo "no verdict over sixteen"; exit 5; }; fi
ok() { [ "$(grep -cE "^JUDGE $1 way $2 rows $N: PASS$" $L)" = 1 ] || { echo "no PASS line of the verdict for $1 $2"; exit 5; }; }
python3 -B $W/forced.py || true
w=$way; for T in ${T/+/ }; do ok $T $w; part() { [ "$(grep -cE "^LOCAL $T rows $N$1: PASS," $L)" = 1 ] || { echo "layer check: no PASS line$1"; exit 5; }; }
if [ "$WAY" != --split ] && [ -n "$FIRST" ]; then echo "layer check: passed in $FIRST"; elif [ "$WAY" != --split ]; then part ""; [ $T != de ] || part " with planted errors"; fi
echo "forced choices: $(grep -cE "^JUDGE   $T way .* forced: pos ([0-9]|1[0-4]) " $L || true) in the first 15 positions (shared by code and de), $(grep -cE "^JUDGE   $T way .* forced: pos (1[5-9]|[2-9][0-9]|[0-9]{3}) " $L || true) behind them"
[[ $WAY != --full64 || $T != tool ]] || { echo "INFORMATION tool: inside the old rule. Decides nothing in this series"; exit 0; }
printf 'PASS\t0,1,2\t%s\t%s\ttext-%s\t%s\n' $N $NAME $T ${WAY:-whole} >> $W/STEPS8.tsv; echo "PASS $T"; done
texts="code de tool"; [ "$WAY" != --full64 ] || texts="code de yard1 yard2 yard3 yard4"
for t in $texts; do grep -qP "^PASS\t0,1,2\t$N\tv1[345678]-[^\t]*\ttext-$t\t${WAY:-whole}$" $W/STEPS8.tsv || { echo "still open for $N rows: $t"; exit 0; }; done
if [ "$WAY" = --full64 ]; then python3 -I $W/yard_sum.py $N full64 $W/STEPS8.tsv $W/cards | tee $W/cards/yardstick-$NAME.txt; [ ${PIPESTATUS[0]} = 0 ] || { printf 'FAIL\t0,1,2\t%s\t%s\tyardstick\t%s\n' $N $NAME $WAY >> $W/STEPS8.tsv; echo "YARDSTICK FAIL, final"; exit 5; }; fi
printf 'PASS\t0,1,2\t%s\t%s\texact\t%s\n' $N $NAME ${WAY:-whole} >> $W/STEPS8.tsv; echo "PASS $N rows ${WAY:-whole}: texts: $texts"
