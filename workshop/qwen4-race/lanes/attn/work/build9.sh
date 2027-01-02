#!/bin/bash
set -euo pipefail
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
B=$R/lib/llvm/bin
nice -n 19 python3 work/screen9gen.py
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -Wno-cuda-compat -x hip"
for m in screen9 screen9out; do
 nice -n 19 $R/bin/hipcc $F --genco work/$m.cpp -o $O/$m.hsaco
 $B/clang-offload-bundler --type=o --unbundle --input=$O/$m.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/$m.co
 VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py $O/$m.co >work/$m.gate
 grep -E 'vj_q4_gdn_defer|sched_1024_1_1_0_0|sched_512_(1_1|0_0)_1_0|lo4_6_1_16_2|out_rows|FAIL' work/$m.gate
 nice -n 19 $R/bin/hipcc $F work/$m.cpp -o $O/$m -Wl,-rpath,$R/lib -pthread
done
nice -n 19 $B/llvm-objdump -d --mcpu=gfx906 $O/screen9.co | awk '/^[0-9a-f]+ <.*>:/ {p=$2} p ~ /vj_q4_gdn_defer|vj_q4_sched_1024_1_1_0_0|vj_q4_sched_512_(1_1|0_0)_1_0/ && /v_frexp_/ {print p,$1}' >work/screen9.isa
test "$(grep -c 'v_frexp_exp_i32_f64' work/screen9.isa)" = 4
test "$(grep -c 'v_frexp_mant_f32' work/screen9.isa)" = 4
echo PASS
