#!/usr/bin/env bash
set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=/opt/rocm-6.4.1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
f=../src/ops/kernels/vj_ds41_iq1m_m6_f32.hip
G=../../gate/math_engine
arm=$1; d=$2
mkdir -p "$d" build
maxv=40; minw=6; tiled=0
if [ "$arm" = B ]; then maxv=64; minw=4; tiled=1; fi
for typ in 19 17; do
  case $typ in 19) q=iq1s; lut=4096;; 17) q=iq2xs; lut=3072;; esac
  lds=$((lut+6144))
  t=vj_ds41_iq1m_gu_m6_f32_$q
  a=build/v6${arm}_$t
  nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 \
    -DVJ_IQ_TYPE=$typ -DVJ_IQ_OP=0 -DVJ_IQ_V6_TILED=$tiled -o "$a.bundle" "$f"
  nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
    --input="$a.bundle" --output="$d/$t.hsaco" --unbundle
  echo "$t=48" >"$a.kernargs"
  llvm-objdump -d "$d/$t.hsaco" >"$a.isa"
  python3 -B ../src/tests/check_iq_m6_isa.py gu <"$a.isa"
  W=$PWD
  skip=""; if [ "$arm" = B ]; then skip="--skip-manifest"; fi
  (cd ../src && nice -n19 python3 -B tools/vj_strict_gate.py --max-vgpr $maxv --target-vgpr $maxv $skip \
    --gate-bin-dir "$W/bin" --src ops/kernels/vj_ds41_iq1m_m6_f32.hip --kernarg-map "$W/$a.kernargs" "$W/$d/$t.hsaco")
  cat >"$a.compiler.json" <<JSON
{
  "kernel_symbol": "$t",
  "verdict": "PROVED",
  "code_constraints": {
    "max_vgpr": $maxv, "max_sgpr": 102, "max_lds_bytes": $lds, "max_spills": 0,
    "max_text_bytes": 24575, "max_flat_load": 0, "max_s_bfe_i64": 0,
    "max_v_mul_lo_u32": 0, "min_waves_per_simd": $minw
  },
  "abi": {"kernarg_bytes": 48, "hidden_block_count_x_offset": null},
  "block_size": 256
}
JSON
  nice -n19 python3 -B "$G/tools/iron_rule_compiler_gate.py" \
    --hw "$G/specs/hw/3x_mi50_gfx906.json" --hsaco "$d/$t.hsaco" \
    --proposal "$a.compiler.json" --actual-block 256 >"$a.compiler.out"
  python3 -B -c "
import json
r=json.load(open('$a.compiler.out')); m=r.get('actual',{})
print(f'{r[\"verdict\"]:14s} $t vgpr={m.get(\"vgpr_count\")} sgpr={m.get(\"sgpr_count\")} lds={m.get(\"lds_bytes\")} text={m.get(\"text_bytes\")} spills={m.get(\"spills\")} bar={m.get(\"barriers\")} vm={m.get(\"vm_waits\")} lgkm={m.get(\"lgkm_waits\")}')
assert r['verdict']=='VERIFIED_1TO1', r
"
done
(cd "$d" && python3 -B -c "
import hashlib,glob
lines=[]
for fn in sorted(glob.glob('*.hsaco')):
 b=open(fn,'rb').read(); lines.append(f'{hashlib.sha256(b).hexdigest()} {len(b)} {fn}')
open('SHA256SUMS','w').write('\n'.join(lines)+'\n'); print('SHA256SUMS',len(lines))
")
