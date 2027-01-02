#!/bin/bash
# Guard of the card programs: unit test, then the real program under strace, where opening /dev/kfd or /dev/dri fails by injection
cd /srv/dev/projects/ds41-iq1m/clprefill/work; . ./env.sh; export TMPDIR=$PWD/tmp; S=guard1; B=guard1/out; mkdir -p $B
g++ -std=c++17 -O1 -I$S -o $B/test_card_permission $S/tests/test_card_permission.cpp && $B/test_card_permission || exit 1
nice -n19 g++ -std=c++17 -O2 -DNDEBUG -fopenmp -Ipre33/build/generated -I$S -I$S/include -I$S/tools -I/usr/include/libdrm -c $S/tools/iq_tile_prefill.cpp -o $B/t.o || exit 1
nice -n19 g++ -o $B/iq_tile_prefill $B/t.o $(ls pre33/obj/*.o | grep -vE 'iq_prefill_decode|iq_tile_prefill') -fopenmp -lpthread -ldl || exit 1
bad=0
# control: the trace sees and blocks an opening of the driver
strace -f -qq -e trace=open,openat -e inject=open,openat:error=EACCES:when=1+ -P /dev/kfd -o $B/control.st cat /dev/kfd > /dev/null 2>&1; grep -q 'dev/kfd.*INJECTED' $B/control.st && echo 'PASS control: opening is seen and blocked' || { echo FAIL control; exit 1; }
c(){ local n=$1 rc=$2 text=$3; shift 3; env -u DRY -u VJ_ALLOW_GPU VJ_IQ_TILE_ARMS=0,2,3a VJ_IQ_REPS=5 "$@" strace -f -qq -e trace=open,openat,ioctl -e inject=open,openat:error=EACCES:when=1+ -P /dev/kfd -P /dev/dri/renderD128 -P /dev/dri/renderD129 -P /dev/dri/renderD130 -P /dev/dri/renderD131 -o $B/$n.st $B/iq_tile_prefill "$G" "$P" ${M:-pre33/mod} in/fit-code.in 1280 1200 > $B/$n.log 2>&1 </dev/null; local r=$?
 local k=$(wc -l < $B/$n.st); if [ $r = $rc ] && grep -q "$text" $B/$n.log && [ $k = 0 ]; then echo "PASS $n rc=$r driver calls 0"; else echo "FAIL $n rc=$r driver calls $k"; tail -2 $B/$n.log | cut -c1-200; bad=1; fi; }
c none 2 "needs VJ_ALLOW_GPU=1"; c zero 2 "needs VJ_ALLOW_GPU=1" VJ_ALLOW_GPU=0; c unknown 2 "not known here" DRY=2 VJ_ALLOW_GPU=1
c dry 0 "DRY PASS" DRY=1; c dry_allowed 0 "DRY PASS" DRY=1 VJ_ALLOW_GPU=1; M=dry c dry_word 0 "DRY PASS"
[ $bad = 0 ] && echo "guard PASS" || echo "guard FAIL"; exit $bad
