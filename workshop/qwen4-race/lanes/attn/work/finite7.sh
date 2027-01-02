#!/bin/bash
# Timing-only estimator, never a card binary. Do not copy these files into a module folder.
set -euo pipefail
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn/finite
mkdir -p "$O"
R=/srv/dev/opt/therock-7.12
B=$R/lib/llvm/bin
src=${SOURCE:-work/gdn6.cpp}
F="--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -std=c++20 -Isrc -Wno-unused-value -Wno-cuda-compat -x hip"
nice -n 19 $R/bin/hipcc $F --cuda-device-only -S $src -o $O/exact.s
nice -n 19 python3 - "$O" <<'PY'
import sys,re,pathlib
root=pathlib.Path(sys.argv[1]);s=(root/'exact.s').read_text();p='v_frexp_exp_i32_f64_e32';q='v_cvt_f32_f64_e32'
assert s.count(p)>0
print('ESTIMATE only:',s.count(p),'instructions substituted (one per scalar softplus path)')
# Both source operands are from the same positive normal float 1+exp(x)
# (bounded synthetic input). Use the requested 64-bit conversion, then
# reconstruct its exponent and mantissa exactly for this restricted domain.
s,n=re.subn(r'v_frexp_exp_i32_f64_e32 (v\d+), (v\[\d+:\d+\])',r'v_cvt_f32_f64_e32 \1, \2\n\tv_lshrrev_b32_e32 \1, 23, \1\n\tv_subrev_u32_e32 \1, 126, \1',s)
s,m=re.subn(r'v_frexp_mant_f32_e32 (v\d+), (v\d+)',r'v_and_b32_e32 \1, 0x7fffff, \2\n\tv_or_b32_e32 \1, 0x3f000000, \1',s)
assert n==m and n>0 and 'v_frexp_' not in s
(root/'estimate.s').write_text(s)
PY
for v in exact estimate; do
 nice -n 19 $B/clang -target amdgcn-amd-amdhsa -mcpu=gfx906 -nogpulib -c "$O/$v.s" -o "$O/$v.o"
 nice -n 19 $B/ld.lld -shared --threads=2 -o "$O/$v.co" "$O/$v.o"
done
VEGAJET_ROCM_PATH=$R nice -n 19 python3 src/tools/vj_strict_gate.py "$O/exact.co" >work/estimate7.gate || true
grep -E 'stage_gate|replay_|defer_' work/estimate7.gate
nice -n 19 $B/clang-offload-bundler -type=o -bundle-align=4096 -targets=host-x86_64-unknown-linux-gnu,hipv4-amdgcn-amd-amdhsa--gfx906 -input=/dev/null -input=$O/estimate.co -output=$O/estimate.hipfb
nice -n 19 $R/bin/hipcc $F --cuda-host-only -Xclang -fcuda-include-gpubinary -Xclang $O/estimate.hipfb "$src" -o $O/estimate -Wl,-rpath,$R/lib
export TEST="$(awk '/^vj_q4_(replay|defer)_/&&/PASS/{printf "%s ",$1}' work/estimate7.gate)"
test -n "$TEST"
for m in ${CASES:-30:12 16:12 30:10 16:10}; do
 log=work/${PREFIX:-finite7}_${m/:/_}.log
 echo 'ESTIMATE ONLY: v_cvt_f32_f64 + bitfield exponent/mantissa for positive normals, both arms, not a numerical check.' >"$log"
 SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/estimate ${m%:*} ${m#*:} >>"$log" 2>&1 || { tail -12 "$log";exit 1; }
 if grep -Eq 'TIME INVALID|SIMULATOR FAILED' "$log"; then tail -12 "$log";exit 1;fi
 grep '^vj' "$log"
done
