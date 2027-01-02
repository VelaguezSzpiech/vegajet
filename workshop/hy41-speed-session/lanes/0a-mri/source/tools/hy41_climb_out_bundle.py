#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Combine disjoint rows modules on a fixed worst rank. PACKAGE=1 validates other uses."""
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys
root=Path(os.environ['HY_BUILDS']); D=root/'astra3'; E=root/'split9/engg'
base=json.loads((D/'obase/results.json').read_text()); times=base['times'].copy()

def cost(t):
    return max(sum(rate*count*t[f'{rank}-{k}-{l}'] for k,rate in [(2,16),(3,14),(4,31)] for l,count in [(0,12),(2,30)])/75 for rank in range(3))

arms=sys.argv[1:]; assert arms and len({arm[1] for arm in arms})==len(arms)
for v in arms:
    assert v.startswith('o') and v[1:].isdigit() and v[1] in '234'
    k=v[1]; mod=D/v/f'rows_k{k}.hsaco'; path=D/v/'results.json'
    assert mod.stat().st_mtime<=path.stat().st_mtime
    log=Path(v+'.log').read_text()
    assert int(v[2:])>=70, 'score only standalone W16 variants'
    assert 'FAIL' not in log and 'hsaco gate PASS:' in log and 'PASS: 1 of 1 kernels' in log
    assert log.count('partly masked 0, in a loop 0')==1 and log.count(' equal\n')==3
    db=json.loads(path.read_text()); assert db['version']==base['version'] and db['bits']==base['bits']
    for rank in range(3):
        for l in (0,2):
            key=f'{rank}-{k}-{l}'; times[key]=db['times'][key]
saved=cost(base['times'])-cost(times); print(f'{12275-saved:.3f}',flush=True)
if os.getenv('PACKAGE'):
    assert saved>=15
    scripts=Path(__file__).parent
    for v in arms:
        k=v[1]; fn=f'rows_k{k}.hsaco'
        for name in ('q8s16',):
            kernel=f'vj_hy41_rows_{name}_k{k}'
            subprocess.run([sys.executable,'-B',scripts/'hy41_fp_check.py',f'{D/v/fn}:{kernel}',f'{E}/mod/{fn}:{kernel}'],check=True,stdout=sys.stderr)
    # The normal scoring objects have stock names. Never stage one for a load.
    subprocess.run(['bash',scripts/'hy41_climb_out_variant.sh',*arms],check=True,stdout=sys.stderr)
