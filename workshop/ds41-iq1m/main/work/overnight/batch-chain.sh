#!/bin/bash
# batch-chain.sh: after the first batch (bat4a, bat4b) has passed against the normal run norm4_*, submits the three deliberate failures and judges them.
W=/srv/dev/projects/ds41-iq1m/clload/work; C=$W/cards; cd $W; L='LOGITS'
ends(){ while systemctl --user is-active -q "$@"; do sleep 5; done; }
lg(){ grep -a "^$L" "$1" | sort; }
end(){ echo "$(date +%H:%M) BATCH CHAIN: $*"; [ "${1:0:4}" = PASS ]; exit; }
good(){ # LOG [attached]: ended well, exact at both widths, same logits as the normal run
  [ "$(tail -1 $1)" = rc=0 ] || { echo "$1: $(tail -1 $1)"; return 1; }
  [ -z "$2" ] || grep -aq 'HOLDER ATTACHED' $1 || { echo "$1: not attached, ran alone"; return 1; }
  [ "$(grep -acE 'EXACT m=(1|6) .*PASS' $1)" -ge 2 ] || { echo "$1: no EXACT PASS for both widths"; return 1; }
  [ -n "$(lg $1)" ] && [ "$(lg $1)" = "$(lg $N)" ] || { echo "$1: LOGITS missing or different from the normal run"; return 1; }; }
ends ds41-bat4a ds41-bat4b
for i in $(seq 360); do N=$(ls $C/norm4_*.log 2>/dev/null | while read f; do grep -aq '^prefill comparison PASS' $f && echo $f; done | tail -1); [ -n "$N" ] && break; sleep 10; done
[ -n "$N" ] || end "FAIL no normal run to compare with"
o=$(good $C/bat4a.log 1 && good $C/bat4b.log 1) || end "FAIL first batch: $o"
echo "$(date +%H:%M) first batch PASS, submitting the deliberate failures"
u(){ n=$1; d=$2; w=$3; shift 3; systemd-run --user --collect -q --unit=ds41-$n ${w:+--setenv=WRAP=$w} $W/batch.sh $n "$d" "$@"; }
u bad1 "Deliberate failure: a test with the wrong card limit must be refused by the shared loading and run alone afterwards" "" VJ_IQ_CARD_LIMIT_GIB=30.3
u bad2 "Deliberate failure: a test is killed while it runs, the batch has to clean up the cards afterwards" $W/killmid.sh
u bad3 "Short decode test after a killed one; it has to load normally and give the known results" ""
sleep 3; ends ds41-bad1 ds41-bad2 ds41-bad3
grep -aq 'HOLDER MISS' $C/bad1.log $XDG_RUNTIME_DIR/gpuq-batch/lead.log || end "FAIL bad1: wrong key was not refused"
o=$(good $C/bad1.log) || end "FAIL bad1 alone: $o"
grep -aq 'killed on purpose' $C/bad2.log && [ "$(tail -1 $C/bad2.log)" = rc=137 ] || end "FAIL bad2: $(tail -1 $C/bad2.log), expected a kill and rc=137"
o=$(good $C/bad3.log) || end "FAIL bad3: $o"
end "PASS first batch and all three deliberate failures; opt-in in card.sh can be switched on after reading lead.log (CHECK OK, STOPPED released=yes)"
