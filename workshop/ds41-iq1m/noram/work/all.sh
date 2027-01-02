cd /srv/dev/projects/ds41-iq1m/noram/work
until [ $(cat ref_in.*.log | grep -c '^ref-') = 4 ]; do sleep 2; pgrep -f ref_in.py >/dev/null || [ $(cat ref_in.*.log | grep -c '^ref-') = 4 ] || { echo "input export failed"; tail -3 ref_in.*.log; exit 1; }; done
r(){ for t in 1 2 3; do n=$1; [ $t = 1 ] || n=$1.$t; bash q2.sh $n $2 $3 $4 $5; grep -q 'T1 capture complete' cards/$n.log && return; echo "$n failed"; grep -qE 'MEASURED' cards/$n.log && return; sleep 10; done; }
r q-ref1 ref-code,ref-multi_turn_chat full,k83,giga 4 160
r q-ref2 ref-technical,ref-prose full,k83,giga 4 160
r q-code test-code full,k90,k83,giga 6 130
r q-prose test-prose full,k90,k83,giga 6 130
r q-think thinking,tool-calls full,k83,giga 5 130
r q-math maths,german full,k83,giga 5 130
