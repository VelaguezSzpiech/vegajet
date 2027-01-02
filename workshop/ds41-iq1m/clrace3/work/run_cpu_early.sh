#!/bin/bash
# all CPU tests of the early fetch and the word choice; log work/cpu_early_fetch.log
cd /srv/dev/projects/ds41-iq1m/clrace3/src; LOG=../work/cpu_early_fetch.log
bash ../work/build.sh c10 /srv/dev/projects/ds41-iq1m/clmega/work/mod/m17
echo "cpu_early_fetch: tree $(git rev-parse --short HEAD), $(git status --short | wc -l) changed files, $(date '+%F %T')" > $LOG
run() { timeout 170 ../work/tmp/$1 >> $LOG 2>&1; echo "$([ $? = 0 ] && echo PASS || echo FAIL) $1 $2" >> $LOG; }
for t in test_ram_early test_ram_index test_ram_links test_ram_dispatch test_ram_rolling; do rm -f ../work/tmp/$t; g++ -std=c++17 -O1 -g -fsanitize=address,undefined -I. -Iinclude tests/$t.cpp -o ../work/tmp/$t -lpthread; run $t "(address and undefined-behaviour checks on)"; done
for t in test_iq_flow_m6 test_iq_prefill_flow_m6 test_iq_p2p_chain_m6 test_iq_m6_step test_dspark_lazy_commit; do rm -f ../work/tmp/$t; g++ -std=c++17 -O2 -fopenmp -DVEGAJET_CPU_ONLY -I../work/gbuild/generated -I. -Iinclude -Itools -I/usr/include/libdrm tests/$t.cpp $(ls ../work/obj/*.o | grep -v iq_prefill_decode) -o ../work/tmp/$t -lpthread -ldl; run $t; done
echo DONE >> $LOG
