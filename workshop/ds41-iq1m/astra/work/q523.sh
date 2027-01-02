set -eu
export TMPDIR=$PWD HOME=$PWD PYTHONDONTWRITEBYTECODE=1 ROCM_PATH=/opt/rocm-6.4.1
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
G=../../gate/math_engine
mkdir -p q523
t=vj_ds41_iq1m_dense_f32
f=../src/ops/kernels/$t.hip
a=q523/$t
b=../../main/work/hs23/$t.hsaco
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -I../src -fuse-cuid=none -std=c++17 -o $a.bundle $f
nice -n19 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$a.bundle --output=$a.hsaco --unbundle
awk '/^vj_/{print $1"="$2}' ${f%.hip}.kernargs >$a.kernargs
nice -n19 python3 -B ../src/tools/vj_strict_gate.py --max-vgpr 40 --gate-bin-dir $PWD/bin --src $f --kernarg-map $a.kernargs $a.hsaco || echo STRICT_FAIL
llvm-objdump -d $a.hsaco >$a.isa
python3 -B - $a $b <<'PY'
import json,sys,hashlib,os
a,b=sys.argv[1:]
p=dict(verdict=json.load(open('q523proof.log'))['verdict'],block_size=256,baseline_sha256=hashlib.sha256(open(b,'rb').read()).hexdigest(),code_constraints=dict(max_vgpr=40,max_sgpr=102,max_spills=0,max_text_bytes=24575,max_flat_load=0,max_s_bfe_i64=0,min_waves_per_simd=6),kernels=[])
for line in open(a+'.kernargs'):
 t,n=line.strip().split('=');p['kernels'].append(dict(kernel_symbol=t,kernarg_bytes=int(n),min_x4_loads=int('q5k' in t)))
json.dump(p,open(a+'.json','w'),indent=2)
PY
nice -n19 python3 -B $G/tools/iron_rule_compiler_gate.py --hw $G/specs/hw/3x_mi50_gfx906.json --hsaco $a.hsaco --baseline-hsaco $b --proposal $a.json --actual-block 256 >$a.compiler || echo COMPILER_FAIL
python3 -B -c 'import json,sys;d=json.load(open(sys.argv[1]));print(d.get("verdict"),d.get("drift_items",d))' $a.compiler
