#!/bin/bash
# Run from the lane workspace. CPU-only build/check; --simulate enables CPU ISA simulation.
set -euo pipefail
CXX=${CXX:-clang++}
HIPCC=${HIPCC:-/opt/rocm/bin/hipcc}
LLVM=${LLVM:-/opt/rocm/llvm/bin}
python3 work/make_radix81.py
"$HIPCC" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -Isrc -Isrc/include work/radix81.hip -o work/radix81.bundle
"$LLVM/clang-offload-bundler" --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=work/radix81.bundle --output=work/radix81.hsaco --unbundle
python3 src/tools/vj_strict_gate.py --max-vgpr 48 --src work/radix81.hip work/radix81.hsaco
"$CXX" -O2 -std=c++17 -ffp-contract=off -fsanitize=address,undefined -Isrc -Isrc/include -DBASELINE -c work/radix81_bridge.cpp -o work/radix81_base.o
"$CXX" -O2 -std=c++17 -ffp-contract=off -fsanitize=address,undefined -Isrc -Isrc/include -c work/radix81_bridge.cpp -o work/radix81_new.o
"$CXX" -O2 -std=c++17 -fsanitize=address,undefined work/radix81_check.cpp work/radix81_base.o work/radix81_new.o -o work/radix81_check
python3 - <<'PY'
import json,subprocess
v=json.load(open('work/table_input.json'))
subprocess.run(['work/radix81_check',v['file'],str(v['offset'])],check=True)
PY
python3 work/round3_bound.py
if [[ ${1:-} != --simulate ]]; then exit 0; fi
"$HIPCC" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -Isrc -Isrc/include src/ops/kernels/vj_ds41_iq1m_gu_row1_f32.hip -o work/radix81_baseline.bundle
"$LLVM/clang-offload-bundler" --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=work/radix81_baseline.bundle --output=work/radix81_baseline.hsaco --unbundle
"$CXX" -O2 -std=c++17 -ffp-contract=off -Isrc -Isrc/include -c work/radix81_bridge.cpp -o work/radix81_pack.o
"$CXX" -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -Isrc -Isrc/include work/radix81_probe.cpp work/radix81_pack.o -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -o work/radix81_probe
python3 - <<'PY'
import json,os,subprocess
v=json.load(open('work/table_input.json'))
env=os.environ.copy();env.update(VJ_ALLOW_GPU='1',SIM_WORKERS='3',SUMMARY=os.path.abspath('work/radix81_sim.json'))
subprocess.run(['work/sim-bankmask/forecast','work/radix81_probe',v['file'],str(v['offset']),'work/radix81_baseline.hsaco','work/radix81.hsaco'],env=env,check=True)
PY
