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
if [[ $1 == cpu ]]; then
 nice -n 19 g++ -ffp-contract=off -std=c++20 -O2 -Isrc src/swarm-probe/early_out.cpp -o $O/check10
 for m in 9 16 17 30 32 33 65 96; do nice -n 19 $O/check10 $m "${model[0]}" "$base"; done
else
 nice -n 19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -Isrc -x hip -Wno-unused-value -DGPU_PROBE -std=c++20 src/swarm-probe/early_out.cpp -o $O/sim10 -Wl,-rpath,$R/lib
 for m in 30 16; do
  tail -1 /srv/dev/projects/irongate/sim/VERSIONS
  nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/sim10 $m "${model[0]}" "$base"
 done
fi
