#!/bin/bash
set -euo pipefail
export TMPDIR=$PWD/tmp
repo=$PWD/../repo
mkdir -p tmp
exec 9<../locks/compile_0.lock
flock 9
for test in parity verify_macro_fuse_cpu rms_quant_cpu; do
 src=$repo/tests/test_ds41_$test.cpp
 if [[ $test == parity ]]; then src=parity.cpp; fi
 nice -n15 g++ -std=c++20 -ffp-contract=off -O2 -I. -I"$repo" "$src" -o tmp/$test
 tmp/$test
done > cpu.log
flock -u 9
python3 -B "$repo/tools/vj_strict_gate.py" --gate-bin-dir "$repo/build-gpu" --kernarg-map abi.map \
 --src ops/kernels/vj_ds41_verify_router_onepass.hip --src ops/kernels/vj_ds41_verify_macro_router.hip \
 --src ops/kernels/vj_ds41_verify_hc_collapse_v2.hip --src ops/kernels/vj_ds41_rms_quant.hip \
 --src ops/kernels/vj_ds41_verify_micro_batch.hip --src ops/kernels/vj_dspark_straight.hip hsaco/*.hsaco >gate.log
python3 -B - <<'PY'
import hashlib,pathlib,re,subprocess
names=['vj_verify_macro_router','vj_verify_pmc_pre6','vj_verify_pmc_hc6','vj_ds41_micro_rms','vj_dspark_tile_q8_wave']
log=open('gate.log').read()
for name in names:
 row=next(l for l in log.splitlines() if l.startswith(name+' '))
 v,s,lds,scr,text,flat,mul,bfe=map(int,row.split()[1:9]);assert v<=40 and text<=16384 and lds<=32768 and not (scr or flat or bfe) and 'PASS' in row
 print(row)
lines=[]
for p in sorted(pathlib.Path('hsaco').glob('*.hsaco')):
 meta=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readobj','--notes',str(p)],text=True)
 assert 'gfx906' in meta
 for key in ['sgpr_spill_count','vgpr_spill_count','private_segment_fixed_size']:
  assert set(re.findall(r'\.'+key+r':\s*(\d+)',meta))=={'0'}
 lines.append(f'{hashlib.sha256(p.read_bytes()).hexdigest()} {p.stat().st_size} {p.name}\n')
assert len(lines)==4
pathlib.Path('SHA256SUMS').write_text(''.join(lines))
PY
git -C "$repo" apply --check "$PWD/verify_router_hc_crush.patch"
(cd "$repo" && GIT_OPTIONAL_LOCKS=0 bash tools/privacy_audit.sh) >privacy.log
printf 'PASS: CPU, gate, metadata, patch check, privacy\n'
