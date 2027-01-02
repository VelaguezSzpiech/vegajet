#!/bin/bash
# run_cpu_c13.sh   CPU tests for the state behind build c13. Start under the memory and processor limits.
W=/srv/dev/projects/ds41-iq1m/clrace3/work; cd $W/../src; export TMPDIR=$W/tmp
run() { local n=$1; shift; if timeout 900 "$@" >$W/tmp/$n.out 2>&1; then echo "PASS $n"; else echo "FAIL $n rc=$?"; tail -3 $W/tmp/$n.out; fi; }
for t in test_ram_early test_ram_index test_ram_links test_ram_dispatch test_ram_rolling test_spec_replay_sides; do g++ -std=c++17 -O1 -g -fsanitize=address,undefined -I. -Iinclude tests/$t.cpp -o $W/tmp/$t -lpthread && run $t $W/tmp/$t || echo "FAIL build $t"; done
$W/run_slot_mutants.sh 2>/dev/null
echo DONE
