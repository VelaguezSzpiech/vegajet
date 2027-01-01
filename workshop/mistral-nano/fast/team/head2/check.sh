#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
P=/srv/dev/projects/m5n-fast
B=/srv/dev-bulk/builds/m5n/fast
capture=/srv/dev-bulk/builds/m5n/release/work/diag/real10.bin
export TMPDIR="$PWD/tmp" VJ_ALLOW_GPU=0 VEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12
export HOME="$TMPDIR" XDG_CACHE_HOME="$TMPDIR" HIP_PLATFORM=amd PYTHONDONTWRITEBYTECODE=1
export PATH="$VEGAJET_ROCM_PATH/bin:$VEGAJET_ROCM_PATH/lib/llvm/bin:/opt/rocm/llvm/bin:$PATH"
mkdir -p tmp obj/gate
build() {
    local rc=0
    "$@" || rc=$?
    sha256sum --quiet -c "$B/PROTECTED.sha256" || exit 1
    echo "PROTECTED PASS after $1 (build rc=$rc)"
    return "$rc"
}
flags=(-I. -I"$P" -I"$P/ops/kernels/m5n" -DM5N_LONG_SWARM -DM5N_PACKED -DM5N_TEN -DM5N_WIDE30 -std=c++17 -O3)
hip=(hipcc --offload-arch=gfx906 -fuse-cuid=none "${flags[@]}")
src=ops/kernels/m5n/vj_m5n_draft_w4.hip
out=obj/long20_draft_w4
case ${1:-all} in
kernel|all)
    build "${hip[@]}" --genco -x hip "$src" -o "$out.hsaco"
    build clang-offload-bundler --type=o --unbundle --input="$out.hsaco" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out.co"
    llvm-objdump -d --mcpu=gfx906 "$out.co" > "$out.isa"
    llvm-readelf --notes "$out.co" > "$out.notes"
    cmp "$B/joint/merged/ops/kernels/hsaco_gates.txt" "$P/ops/kernels/hsaco_gates.txt"
    cp "$B/joint/merged/bin/"{vj_isa_scan,vj_hsaco_gate} obj/gate/
    grep '^vj_m5n_draft_w4_m' "$P/tools/m5n/compact_abi.txt" > obj/abi.txt
    python3 -B "$P/tools/vj_strict_gate.py" --max-vgpr 40 --no-atomics --src "$src" --kernarg-map obj/abi.txt --require-abi-set --gate-bin-dir obj/gate "$out.co"
    ir="$B/gates/work/ir"
    for m in 1 2 3 4; do
        printf '{"kernels":[{"name":"vj_m5n_draft_w4_m%d","max_vgpr":40,"max_flat_load":0,"max_spills":0}]}' "$m" > "obj/m$m.json"
        python3 -B "$ir/tools/iron_rule_compiler_gate.py" --hw "$ir/specs/hw/3x_mi50_gfx906.json" --proposal "obj/m$m.json" --hsaco "$out.co" > "obj/iron$m.json" || test "$?" -eq 2
    done
    python3 -B - <<'PY'
import hashlib, json, re
from pathlib import Path
co=Path('obj/long20_draft_w4.co').read_bytes()
isa=Path('obj/long20_draft_w4.isa').read_text()
print('Static contracts only; speed verdict open, no promotion.')
for m in range(1,5):
    d=json.load(open(f'obj/iron{m}.json'))
    assert d['hsaco_sha256']==hashlib.sha256(co).hexdigest()
    assert d['drift_items']==[dict(metric='verdict',expected='PROVED',actual=None,op='==')], d
    a=d['actual']; name=f'vj_m5n_draft_w4_m{m}'
    assert a['name']==name and a['kernarg_bytes']==40
    assert not any(a[key] for key in ('lds_bytes','scratch_bytes','sgpr_spill_count','vgpr_spill_count'))
    body=re.split(r'<vj_m5n_draft_w4_m[1-4]>:',isa)[m]
    def used(p):
        return 1+max(map(int,re.findall(fr'\b{p}(?:\[\d+:)?(\d+)\b',body)))
    # gfx906 target-any reserves VCC and XNACK pairs beyond explicit s registers.
    v,s=used('v'),used('s')+4
    assert v==a['vgpr_count']<=40 and s==a['sgpr_count']
    assert a['allocated_vgpr']==(v+3)//4*4 and a['encoded_sgpr']==(s+7)//8*8
    code=[(int(addr,16),op.strip()) for op,addr in re.findall(r'([^\n]+?)// ([0-9A-Fa-f]+):',body)]
    end,br=next((i,op) for i,op in code if op.startswith('s_cbranch_scc'))
    start=end+4*(1+int(br.split()[1])-65536)
    loop=[op for i,op in code if start<=i<=end]
    assert sum(op.startswith('v_dot4_i32_i8') for op in loop)==32*m
    assert sum(op.startswith('v_fma') for op in loop)==4*m
    assert sum(op.startswith('buffer_load_dwordx4') for op in loop)==4
    assert sum(op.startswith('buffer_load_ushort') for op in loop)==4
    assert not any('vmcnt(0)' in op or op.startswith('v_mov') for op in loop)
    print(f'PASS M{m} compiler constraints and register agreement V{v} S{s}; {len(loop)} instructions per 4 blocks, no vmcnt(0) or v_mov in loop')
PY
    ;;
cpu|probe) ;;
*) exit 2 ;;
esac
if [[ ${1:-all} == cpu || ${1:-all} == all ]]; then
    build g++ -O2 -std=c++20 -I. -I"$P" -DCHECK_DRAFT_PLANES -Wall -Wextra -Wno-unknown-pragmas -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie tests/test_m5n_draft_w4.cpp -o obj/cpu
    obj/cpu "$capture"
    build g++ -O3 -march=native -std=c++20 -I. -I"$P" -DCHECK_DRAFT_FULL_SHAPES -DCHECK_DRAFT_PLANES tests/test_m5n_draft_w4.cpp -o obj/shapes
    obj/shapes "$capture"
fi
if [[ ${1:-all} == probe || ${1:-all} == all ]]; then
    build "${hip[@]}" "$P/tools/m5n/draft_w4_probe.hip" -o obj/probe
    build "${hip[@]}" -std=c++20 "$P/tests/m5n_fast_head_bench.hip" -o obj/cold
    if [[ ${1:-all} == all ]]; then
        python3 -B - "$out.co" obj/probe <<'PY'
import re, struct, subprocess, sys
from pathlib import Path
co, probe = (Path(s).read_bytes() for s in sys.argv[1:])
if not co or probe.count(co) != 1:
    raise SystemExit('probe does not embed exactly one copy of strict-gated code object')
print('PASS strict-gated .co byte-identical inside probe')
bench=Path('obj/cold').read_bytes()
syms=subprocess.check_output(['llvm-readelf','-sW',sys.argv[1]],text=True)
entries=set(re.findall(r'(\w+) +(\d+) FUNC +GLOBAL PROTECTED +(\d+) (vj_m5n_draft_w4_m\d)',syms))
assert len(entries)==4
shoff=struct.unpack_from('<Q',co,40)[0]
for addr,n,idx,name in sorted(entries):
    base,off=struct.unpack_from('<QQ',co,shoff+64*int(idx)+16)
    pos=int(addr,16)-base+off
    assert int(n)>0 and bench.count(co[pos:pos+int(n)])==1
    print('PASS gated function bytes in cold bench',name,n)
PY
    fi
fi
