#!/bin/bash
# One-card baseline of the claude lane's first run (build2). first.sh was run without extra arguments as far as its log shows.
cd /srv/dev/projects/qwen4-race/gate/math_engine; C=/srv/dev/projects/qwen4-race/claude
exec python3 -B tools/build_baseline.py --log $C/work/bench/first.log --engine $C/build2/vj_q4_engine --kernels $C/build2 --stages ../work/qwen4_stages.json \
 --command "CARDS=0 gq3.sh q4-claude-first (2026-12-22 11:31): $(tail -n +3 $C/work/bench/first.sh | tr '\n' ' ' | tr -s ' ')" \
 --weights-sums /srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL/SHA256SUMS --model qwen4_35b_a3b_udq4kxl_replica --out ${1:?file}
