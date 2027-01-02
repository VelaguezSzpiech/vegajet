#!/bin/bash
# Run from lane root. Rejected experiment; CPU builds/checks only, no card run.
set -euo pipefail
CXX=${CXX:-clang++}
HIPCC=${HIPCC:-/opt/rocm/bin/hipcc}
LLVM=${LLVM:-/opt/rocm/llvm/bin}
python3 work/make_native_trits.py
"$HIPCC" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -DVJ_ROW1_UNROLL=1 -DVJ_ROW1_AHEAD=0 -DVJ_ROW1_VGPR=48 -Isrc -Isrc/include work/native_trits.hip -o work/native_trits_v48.bundle
"$LLVM/clang-offload-bundler" --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=work/native_trits_v48.bundle --output=work/native_trits_v48.hsaco --unbundle
python3 src/tools/vj_strict_gate.py --max-vgpr 48 --src work/native_trits.hip work/native_trits_v48.hsaco
"$LLVM/llvm-objdump" -d --mcpu=gfx906 work/native_trits_v48.hsaco > work/native_trits_v48.isa
"$CXX" -O2 -std=c++17 -ffp-contract=off -fsanitize=address,undefined -Isrc -Isrc/include -DBASELINE -c work/native_trits_bridge.cpp -o work/native_trits_base.o
"$CXX" -O2 -std=c++17 -ffp-contract=off -fsanitize=address,undefined -Isrc -Isrc/include -c work/native_trits_bridge.cpp -o work/native_trits_new.o
for test in check extra; do
 "$CXX" -O2 -std=c++17 -fsanitize=address,undefined work/native_trits_${test}.cpp work/native_trits_base.o work/native_trits_new.o -o work/native_trits_${test}
done
python3 - <<'PY'
import json,subprocess
v=json.load(open('work/native_trits_input.json'))
for t in ('check','extra'):subprocess.run(['work/native_trits_'+t,v['file'],str(v['offset'])],check=True)
PY
python3 work/native_trits_bound.py
if [[ ${1:-} != --simulate ]]; then exit 0; fi
"$HIPCC" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -Isrc -Isrc/include src/ops/kernels/vj_ds41_iq1m_gu_row1_f32.hip -o work/radix81_baseline.bundle
"$LLVM/clang-offload-bundler" --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=work/radix81_baseline.bundle --output=work/radix81_baseline.hsaco --unbundle
"$CXX" -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -Isrc -Isrc/include work/native_trits_probe.cpp -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -o work/native_trits_probe
python3 - <<'PY'
import json,os,subprocess
v=json.load(open('work/native_trits_input.json'))
env=os.environ.copy();env.update(VJ_ALLOW_GPU='1',SIM_WORKERS='3',SUMMARY=os.path.abspath('work/native_trits_sim_guard.json'))
subprocess.run(['work/sim-bankmask/forecast','work/native_trits_probe',v['file'],str(v['offset']),'work/radix81_baseline.hsaco','work/native_trits_v48.hsaco'],env=env,check=True)
PY
