#!/usr/bin/env bash
set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=/opt/rocm-6.4.1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
f=../src/ops/kernels/vj_ds41_iq1m_m6_f16a.hip
G=../../gate/math_engine
d=${OUT:-iq-m6-f16a-v2}
mkdir -p "$d" build
ops=(cvt gu down m6s1)
types=(19 29 16 17 22)
if [ $# -ge 1 ]; then ops=($1); shift; fi
if [ $# -ge 1 ]; then types=("$@"); fi

compile_one() {
  local t="$1" typ="$2" op_n="$3" kbytes="$4" lds="$5" check_op="$6"
  local a="build/$t"
  nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 \
    -DVJ_IQ_TYPE=$typ -DVJ_IQ_OP=$op_n -o "$a.bundle" "$f"
  nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
    --input="$a.bundle" --output="$d/$t.hsaco" --unbundle
  echo "$t=$kbytes" >"$a.kernargs"
  llvm-objdump -d "$d/$t.hsaco" >"$a.isa"
  python3 -B ../src/tests/check_iq_m6_isa.py "$check_op" <"$a.isa"
  local W=$PWD
  (cd ../src && nice -n19 python3 -B tools/vj_strict_gate.py --max-vgpr 40 \
    --gate-bin-dir "$W/bin" --src ops/kernels/vj_ds41_iq1m_m6_f16a.hip --kernarg-map "$W/$a.kernargs" "$W/$d/$t.hsaco")
  cat >"$a.compiler.json" <<EOF
{
  "kernel_symbol": "$t",
  "verdict": "PROVED",
  "code_constraints": {
    "max_vgpr": 40, "max_sgpr": 102, "max_lds_bytes": $lds, "max_spills": 0,
    "max_text_bytes": 24575, "max_flat_load": 0, "max_s_bfe_i64": 0,
    "max_v_mul_lo_u32": 0, "min_waves_per_simd": 6
  },
  "abi": {"kernarg_bytes": $kbytes, "hidden_block_count_x_offset": null},
  "block_size": 256
}
EOF
  nice -n19 python3 -B "$G/tools/iron_rule_compiler_gate.py" \
    --hw "$G/specs/hw/3x_mi50_gfx906.json" --hsaco "$d/$t.hsaco" \
    --proposal "$a.compiler.json" --actual-block 256 >"$a.compiler.out"
  python3 -B -c "
import json
r = json.load(open('$a.compiler.out'))
m = r.get('actual', {})
print(f'{r[\"verdict\"]:14s} $t vgpr={m.get(\"vgpr_count\")} sgpr={m.get(\"sgpr_count\")} lds={m.get(\"lds_bytes\")} text={m.get(\"text_bytes\")} spills={m.get(\"spills\")} bar={m.get(\"barriers\")} vm={m.get(\"vm_waits\")} lgkm={m.get(\"lgkm_waits\")}')
assert r['verdict'] == 'VERIFIED_1TO1', r
"
}

for op in "${ops[@]}"; do
  if [ "$op" = cvt ]; then
    compile_one vj_ds41_iq1m_cvt_f32_f16_m6 19 2 40 0 f16a-cvt
    continue
  fi
  n=0; kbytes=48; sym_op="gu_m6"; check_op="f16a-gu"
  if [ "$op" = down ]; then n=1; kbytes=56; sym_op="down_m6"; check_op="f16a-down"; fi
  if [ "$op" = m6s1 ]; then n=3; kbytes=48; sym_op="gu_m6s1"; check_op="f16a-s1"; fi
  for typ in "${types[@]}"; do
    case $typ in
      19) q=iq1s;   lds=4096;;
      29) q=iq1m;   lds=4096;;
      16) q=iq2xxs; lds=2048;;
      17) q=iq2xs;  lds=3072;;
      22) q=iq2s;   lds=5120;;
      *) echo "bad typ $typ"; exit 2;;
    esac
    compile_one "vj_ds41_iq1m_${sym_op}_f16a_${q}" "$typ" "$n" "$kbytes" "$lds" "$check_op"
  done
done
(cd "$d" && python3 -B -c "
import hashlib, glob
lines = []
for fn in sorted(glob.glob('*.hsaco')):
    b = open(fn, 'rb').read()
    lines.append(f'{hashlib.sha256(b).hexdigest()} {len(b)} {fn}')
open('SHA256SUMS', 'w').write('\n'.join(lines) + '\n')
print(f'Wrote SHA256SUMS ({len(lines)} files)')
")
