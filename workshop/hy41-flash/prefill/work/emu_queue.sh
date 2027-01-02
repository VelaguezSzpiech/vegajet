#!/bin/bash
# emu_queue.sh   order of the coordinator, 2026-12-26: lane split's dense check first, then kv_a, then the even values; one after the other, only through heavy.sh
cd /srv/dev/projects/hy41-flash/prefill/work
while pgrep -f '(^|/)bash \./dflow\.sh' > /dev/null || pgrep -f 'split9/p128/dense/flow ' > /dev/null; do sleep 10; done; echo "$(date +%T) dense check of lane split has ended"
./kv_chain.sh > kv.log 2>&1; echo "$(date +%T) kv_a: $(grep -cE '^LOCAL .* PASS' kv.log) layers PASS, $(grep -cE '^LOCAL .* (FAIL|GREY)' kv.log) not, $(grep -c '^rc=' kv.log) runs with an error"
./values_chain.sh > values.log 2>&1; echo "$(date +%T) even values: $(grep -cE '^LOCAL .* PASS' values.log) layers PASS, $(grep -cE '^LOCAL .* (FAIL|GREY)' values.log) not, $(grep -c '^rc=' values.log) runs with an error"
