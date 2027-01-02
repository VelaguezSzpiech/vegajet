#!/bin/bash
set -eu
export VJ_ALLOW_GPU=0 TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
exec 9</tmp/vj-compile-2.lock
flock 9
printf 'vj_ds41_sol_dual_bf16=160\nvj_ds41_raw_wob_mega_bf16=368\n' > hc.kernargs
for k in vj_ds41_{sol_dual,raw_wob_mega}_bf16; do
  nice -n 15 python3 ../fast_lab/fast_compile_gate.py --no-pch --json --max-vgpr 40 --kernarg-map hc.kernargs ops/kernels/$k.hip $k.hsaco > $k.json || { head -c 1500 $k.json; exit 1; }
  nice -n 15 python3 ../repo/tools/vj_strict_gate.py --max-vgpr 40 --kernarg-map hc.kernargs $k.hsaco
done
python3 - <<'PY'
import json, msgpack, subprocess
for line in open('hc.kernargs'):
    k,abi=line.strip().split('=')
    g=json.load(open(k+'.json'))
    assert g['ok'] and g['vgpr']<=40 and g['text']<=16384 and not g['hazards']
    assert not g['kernels'][0]['mul_u32'] and not g['kernels'][0]['scratch']
    note=subprocess.check_output(['readelf','-n',k+'.hsaco'],text=True).split('description data: ')[1]
    m,=msgpack.unpackb(bytes.fromhex(note))['amdhsa.kernels']
    assert m['.name']==k and m['.args'][0]['.size']==int(abi)
    assert not any(m[f'.{r}gpr_spill_count'] for r in 'sv')
    hidden=[a['.offset'] for a in m['.args'] if a['.value_kind']=='hidden_block_count_x']
    assert hidden==[int(abi)] or (not hidden and m['.kernarg_segment_size']==int(abi))
    print(k,'spills=0 hidden_x=',hidden,'explicit=',abi)
PY
