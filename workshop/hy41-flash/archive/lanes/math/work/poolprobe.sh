#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/math/src
B=/srv/dev-bulk/builds/hy41/math/pool; mkdir -p $B
export ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH TMPDIR=$B
# Isolate the unchanged plain kernel to keep unrelated symbols out of the one-card probe.
python3 -B - "$B" <<'PY'
from pathlib import Path
import sys
s=Path('ops/kernels/vj_hy41_step.hip').read_text(); i=s.index('KERNEL(256) vj_hy41_index_store('); j=s.index('\n}',i)+2
Path(sys.argv[1],'old.hip').write_text(s[:s.index('DEV float bf2f(')]+s[i:j]+'\n')
PY
hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -I. -fuse-cuid=none -std=c++17 -o $B/old.bundle $B/old.hip
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$B/old.bundle --output=$B/old.hsaco --unbundle
python3 -B tools/vj_strict_gate.py --max-vgpr 48 --src $B/old.hip $B/old.hsaco
cp $B/../base.hsaco $B/
(cd $B; for f in old.hsaco base.hsaco; do echo "$(sha256sum "$f"|cut -d' ' -f1) $(stat -c%s "$f") $f"; done >base.sums)
cmake -S . -B $B/cmake -DVEGAJET_CPU_ONLY=ON |tail -1
F="-std=c++20 -O2 -I. -Iinclude -I$B/cmake/generated -ffunction-sections -fdata-sections -pthread"
g++ $F -c core/hsaco_gate.cpp -o $B/hsaco_gate.o
g++ $F tools/hy41_pool4_probe.cpp $B/hsaco_gate.o $B/../{kfd_runtime,hsaco_bundle,gpu_select,host_preflight,grid_planner,vram_planner}.o -Wl,--gc-sections -o $B/probe
