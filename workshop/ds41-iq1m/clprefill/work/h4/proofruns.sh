#!/bin/bash
# Proof of four tokens ahead: strips as in the 1,200-token prompt (608 tokens for B and A of the query and output, 448 + 160 for the output product), real weights, published simulator
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export SIM_WORKERS=2 SIM_NOPAUSE=1 SIM_MEM_GB=4 REAL=1; M=${1:-pre33/mod}
for j in q5k_4096:608 q5k_3072:448 q5k_1280:608; do o=${j%:*}; t=${j#*:}; ONLY=$o TOK=$t SUMMARY=$PWD/h4/p-$o.json systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast h4/dn $M h4/b > h4/p-$o.log 2>&1 </dev/null; echo "$o $t rc=$?"; grep -E "RESULT|dense |FAILED" h4/p-$o.log; done
