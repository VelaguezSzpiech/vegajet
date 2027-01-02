#!/bin/bash
set -eu
ulimit -c 0
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
nice -n 19 bash ../kbuild.sh attn vj_q4_attn >work/k10safe.log
$R/lib/llvm/bin/llvm-objdump -d --mcpu=gfx906 "$O/vj_q4_attn.co" | awk '/^[0-9a-f]+ <vj_q4_/{f=($0~/index_dpp/)}f' >work/safe10.isa
nice -n 19 g++ -std=c++20 -ffp-contract=off -Isrc -O2 src/swarm-probe/attn_tiles.cpp -o $O/check10
nice -n 19 $O/check10
python3 - <<'PY'
from pathlib import Path
s=Path('src/swarm-probe/index.cpp').read_text().replace('S = 120832','S = 122880').replace('#include <vector>','#include <vector>\n#include <cstring>')
s=s.replace('        vj_q4_index_plane<<<dim3((S/4+63)/64,M),256>>>(ka);','''        std::vector<float> old(M*kQsaMaxBlocks),newv(old.size());
        if(hipMemset((void*)ka.partial,0,old.size()*4))std::abort();
        vj_q4_index_plane<<<dim3((S/4+63)/64,M),256>>>(ka);
        if(hipDeviceSynchronize()||hipMemcpy(old.data(),(void*)ka.partial,old.size()*4,hipMemcpyDeviceToHost))std::abort();
        if(hipMemset((void*)ka.partial,0,old.size()*4))std::abort();
        vj_q4_index_dpp<<<dim3((S/4+127)/128,M),256>>>(ka);
        if(hipDeviceSynchronize()||hipMemcpy(newv.data(),(void*)ka.partial,old.size()*4,hipMemcpyDeviceToHost))std::abort();
        if(memcmp(old.data(),newv.data(),old.size()*4))std::abort();
        puts("PASS old and new device scan buffers match");''')
Path('work/safe10.cpp').write_text(s)
PY
nice -n 19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -Wno-cuda-compat -x hip work/safe10.cpp -o $O/safe10 -Wl,-rpath,$R/lib
for m in 8 14 4; do
 log=work/safe10_$m.log
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/safe10 $m 3 >"$log" 2>&1 || { tail -12 "$log";exit 1; }
 if grep -qE 'TIME INVALID|SIMULATOR FAILED' "$log"; then echo 'TIME INVALID'; exit 1; fi
 grep -E '^vj|^PASS' "$log"
done
