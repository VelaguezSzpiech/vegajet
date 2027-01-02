#!/bin/bash
set -euo pipefail
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg
R=/srv/dev/opt/therock-7.12
export TMPDIR=$O OPENBLAS_NUM_THREADS=1 SIM_WORKERS=3
nice -n 19 g++ -std=c++20 -ffp-contract=off -O2 -Isrc -I$R/include src/swarm-probe/raw_inputs.cpp /srv/dev-bulk/builds/qwen4-swarm/*.o -pthread -o $O/raw_cpu
nice -n 19 $O/raw_cpu /srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit/*.gguf_file $O/sample.bin
if [[ ${1:-} == sim ]]; then
 nice -n 19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -Isrc -x hip -Wno-unused-value -DGPU_PROBE -std=c++20 src/swarm-probe/raw_inputs.cpp -o $O/raw_gpu -Wl,-rpath,$R/lib
 for m in 16 30; do nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/raw_gpu $m $O/sample.bin; done
fi
