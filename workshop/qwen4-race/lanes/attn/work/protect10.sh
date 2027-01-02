#!/bin/bash
# Prerequisite for any future evaluation of the bundle. CPU only. Run after applying SAFE10.patch.
set -euo pipefail
ulimit -c 0
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
if nice -n 19 python3 work/dpp_guard10.py work/bundle10.isa; then echo 'FAIL missed known unsafe control'; exit 1; fi
nice -n 19 bash ../kbuild.sh attn vj_q4_attn
$R/lib/llvm/bin/llvm-objdump -d --mcpu=gfx906 "$O/vj_q4_attn.co" | awk '/^[0-9a-f]+ <vj_q4_/{f=($0~/index_dpp|values_lane|full_pipe/)}f' >work/fix10.isa
for k in index_dpp values_lane full_pipe; do grep -q "<vj_q4_$k>:" work/fix10.isa; done
nice -n 19 python3 work/dpp_guard10.py work/fix10.isa
nice -n 19 g++ -std=c++20 -ffp-contract=off -Isrc -O2 src/swarm-probe/attn_tiles.cpp -o "$O/check10"
nice -n 19 "$O/check10"
nice -n 19 g++ -std=c++20 -ffp-contract=off -mfma -Isrc -O3 work/real10.cpp -o "$O/real10all"
nice -n 19 "$O/real10all" 10
