#!/usr/bin/env bash
set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=/opt/rocm-6.4.1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
t=vj_ds41_iq1m_prefill_idx
f=../src/ops/kernels/$t.hip
d=trials/56; mkdir -p "$d"
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -I../src -I../src/ops/kernels -fuse-cuid=none -std=c++17 -o idx56.bundle "$f"
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=idx56.bundle --output="$d/$t.hsaco" --unbundle
llvm-objdump -d "$d/$t.hsaco" >idx56.isa
printf 'vj_ds41_iq1m_prefill_score_m=48\nvj_ds41_iq1m_prefill_select_m=48\n' >idx56.kernargs
./bin/vj_isa_scan "$d/$t.hsaco"
G=../../gate/math_engine
nice -n19 python3 -B "$G/tools/iron_rule_compiler_gate.py" --hw "$G/specs/hw/3x_mi50_gfx906.json" --hsaco "$d/$t.hsaco" --proposal ../src/proofs/iq-prefill-idx6/compiler_score.json --actual-block 256 >idx56_score.compiler
nice -n19 python3 -B "$G/tools/iron_rule_compiler_gate.py" --hw "$G/specs/hw/3x_mi50_gfx906.json" --hsaco "$d/$t.hsaco" --proposal ../src/proofs/iq-prefill-idx6/compiler_select.json --actual-block 256 >idx56_select.compiler
python3 -B -c 'import json,sys
for p in sys.argv[1:]:
    d=json.load(open(p)); print(p, d["verdict"], d.get("actual",{}).get("vgpr_count"), d.get("actual",{}).get("lds_bytes"))
    assert d["verdict"]=="VERIFIED_1TO1"' idx56_score.compiler idx56_select.compiler
