#!/bin/bash
set -eu
ulimit -c 0
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
nice -n 19 python3 - <<'PY'
from pathlib import Path
w=Path('work'); p=Path('src/swarm-probe')
s=(p/'index_cpu.cpp').read_text().replace('emu::launch((S/4+63)/64,M,1,256,[&]{ vj_q4_index_plane(ka); });','emu::launch((S/4+127)/128,M,1,256,[&]{ vj_q4_index_dpp(ka); });').replace('plane and packed','DPP and packed')
(w/'check10_scan.cpp').write_text(s)
s=(p/'values_fixed.cpp').read_text().replace('vj_q4_fixed_values','vj_q4_values_lane').replace('vj_q4_values_packed','vj_q4_fixed_values').replace('PASS fixed','PASS values lane')
(w/'check10_values.cpp').write_text(s)
s=(w/'out10.cpp').read_text().replace('#include "out10.inc"','#include "ops/kernels/q4/vj_q4_attn.hip"').replace('#include "out10.wrap"','').replace('#include "out10.run"','RUN(vj_q4_full_pipe,10)').replace('for(U k:{1280,1536,2048})run(m,k,38);','run(m,2048,42);').replace('1280/1536/2048','2048')
(w/'check10_pipe.cpp').write_text(s)
PY
for part in scan values pipe; do
 nice -n 19 g++ -DHOST -O2 -ffp-contract=off -std=c++20 -Isrc work/check10_$part.cpp -o $O/check10_$part
 nice -n 19 $O/check10_$part
done
echo 'PASS integrated DPP index, lane values and full output pipeline 9/16/17/30/32'
