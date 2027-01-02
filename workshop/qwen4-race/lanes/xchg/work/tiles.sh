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
k=${1:-tiles}; src=work/tiles.cpp
if [ "$k" = early ]; then nice -n 19 python3 -B work/early.py; src=$O/early.cpp; fi
nice -n 19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -Isrc -x hip -Wno-unused-value -std=c++20 $src -o $O/$k -Wl,-rpath,$R/lib
for m in 30 16; do
 tail -1 /srv/dev/projects/irongate/sim/VERSIONS
 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/$k $m "${model[0]}" "$base"
done
