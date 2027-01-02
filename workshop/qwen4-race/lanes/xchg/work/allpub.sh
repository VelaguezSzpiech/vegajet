#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg; R=/srv/dev/opt/therock-7.12
export TMPDIR=$O OPENBLAS_NUM_THREADS=1 SIM_WORKERS=3
model=(/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit/*.gguf)
base=$(nice -n 19 python3 -B - "${model[0]}" <<'PY'
import sys
sys.path.insert(0,'../../claude/src/tools/qwen4');import q4_gguf
t=q4_gguf.read(sys.argv[1])[2]['blk.0.ssm_out.weight']; assert t['type']=='Q8_0' and t['dims']==[4096,2048];print(t['offset'])
PY
)
nice -n 19 python3 -B work/allpub.py
nice -n 19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -Isrc -x hip -Wno-unused-value -std=c++20 $O/allpub.cpp -o $O/allpub -Wl,-rpath,$R/lib
nice -n 19 $R/lib/llvm/bin/llvm-objdump --offloading $O/allpub
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/allpub.0.hipv4-amdgcn-amd-amdhsa--gfx906 >work/allpub.gate || grep FAIL work/allpub.gate
for m in 30 16; do
 tail -1 /srv/dev/projects/irongate/sim/VERSIONS
 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/allpub $m "${model[0]}" "$base"
done
