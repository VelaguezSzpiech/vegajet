#!/bin/bash
# recheck2.sh BUILD NAME: recheck.sh for the module of any build; old result kept as cpu2.before-NAME.log. Needed after a failed card run (card_gate.py: a comparison newer than the failure).
cd "$(dirname "$0")"; T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; N=$T/$1/mod/vj_ds41_iq1m_dense_p8.hsaco; B=$T/$1/mod/vj_ds41_iq1m_dense_m6_f32.hsaco; [ -f $B ] || B=$PWD/../pre49/mod/vj_ds41_iq1m_dense_m6_f32.hsaco
o=o/re.$(date +%m%d%H%M); mkdir -p $o; n=cpu2.new; names=(q_b o_a o_b - o_b1 o_a1 q_b1)
echo "comparison of $(date '+%F %T'), simulator $(tail -1 sim2/VERSIONS | cut -d' ' -f1), real weights of cards 0 and 1, random activations, module $(sha256sum $N | cut -c1-12) of build $1 against vj_ds41_iq1m_dense_q5k_m6_f32 ($(sha256sum $B | cut -c1-12))" > $n
for m in 2 3 4 5 6; do for s in 0 1 2 4 5 6; do h=1; [[ $s == 0 || $s == 6 ]] && h=0
 python3 -I wait_cards.py; systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 env PART_FILL=7 SIM_WORKERS=3 SUMMARY=$PWD/$o/$m$s.json $PWD/sim2/forecast $PWD/cmp $B $m $s "p8=$N:0:$h" > $o/$m$s.txt 2>&1
 r=$(grep -E "^\S+ M=$m .* diff 0 of [0-9]+ .*PASS$" $o/$m$s.txt) || { echo "BAD $m $s"; tail -3 $o/$m$s.txt; exit 1; }
 echo "VERIFY ${names[$s]} rows$m $(sed -E 's/.* diff 0 of ([0-9]+) .*/\1/' <<<"$r") values diff 0 real=1 bitEq=1 PASS" >> $n; done; done
echo "scalar loads in flight:" >> $n; python3 $T/dm/tools/scalar_in_flight.py $T/d3/obj/p8.s p8_ | grep ^vj_ > $o/flight; [[ $(grep -c PASS $o/flight) == 11 ]] || { echo "BAD flight"; exit 1; }; cat $o/flight >> $n
cp -p cpu2.log cpu2.before-$2.log; cp $n cpu2.log; echo DONE; wc -l cpu2.log
