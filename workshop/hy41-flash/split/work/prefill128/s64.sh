#!/bin/bash
# s64.sh   item 2: joined launches at 64 rows, piece lengths, simulator only
cd /srv/dev/projects/hy41-flash/split/work/prefill128; while pgrep -f "python3 -B vsim.py" >/dev/null; do sleep 5; done
N=64 ../../../sim.sh timeout 3400 python3 -B gj.py j3 qa_gate:512+kv_a:256 qa_gate:1024+kv_a:256 qa_gate:1536+kv_a:384 qa_gate:256+kv_a:128 out:512 out:1408 out:2816 out:1024 rd_sh:256+router:128 rd_sh:512+router:256 rd_sh:768+router:384 sh_down:128 sh_down:256 sh_down:512
echo DONE
