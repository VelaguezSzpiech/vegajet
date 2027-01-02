#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Score and package disjoint verifier GU modules only after gates and exact K2-4."""
from pathlib import Path
import hashlib, json, os, shutil, sys
D=Path(os.environ['HY_BUILDS'])/'astra3'
E=D.parent/'split9'/'engg'
args=sys.argv[1:]; assert args
seen=set(); delta=0.; modules=[]
for arm in args:
    assert arm.startswith('g') and arm[1:].isdigit()
    fmt=arm[1:3]; assert fmt not in seen; seen.add(fmt)
    count={'23':12,'21':11,'22':9,'16':5,'18':3}[fmt]
    module=D/arm/f'vj_hy41_gu_s64_rows_{fmt}_o.hsaco'
    log=Path(arm+'.log').read_text()
    assert all(s in log for s in ('hsaco gate PASS:', 'FP check PASS:', 'partly masked 0, in a loop 0', 'PASS: 1 of 1 kernels'))
    assert 'FAIL' not in log and log.count(' equal\n')==3
    assert module.stat().st_mtime<=(D/arm/'gu.json').stat().st_mtime
    def estimate(order):
        ref=D/('gbase'+fmt+order); v=D/(arm+order)
        for k in (2,3,4):
            x=(v/f'{k}.bin').read_bytes()
            assert len(x)==k*(32768+64) and x==(ref/f'{k}.bin').read_bytes()
        base,t=[json.loads((d/'gu.json').read_text()) for d in (ref,v)]
        assert len(base)==len(t)==3
        return count*sum(n*(a-b) for n,a,b in zip((16,14,31),base,t))/75
    saved=estimate(''); assert saved>0
    delta+=saved; modules.append(module)
    print(arm,'estimated saving',round(saved,3),file=sys.stderr)
    if os.getenv('PACKAGE'):
        reverse=estimate('-3210'); assert reverse>0
        print(arm,'reverse saving',round(reverse,3),file=sys.stderr)
print(f'{12294-delta:.3f}')
if os.getenv('PACKAGE'):
    assert delta>=15
    out=D/('bundle-'+'-'.join(args)); mod=out/'mod'; mod.mkdir(parents=True)
    shutil.copyfile(E/'pack-krow-sp.txt',out/'pack-krow-sp.txt')
    with (mod/'SHA256SUMS').open('w') as f:
        for src in modules:
            data=src.read_bytes(); (mod/src.name).write_bytes(data)
            print(hashlib.sha256(data).hexdigest(),len(data),src.name,file=f)
            shutil.copyfile(src.parent/'gu.hip',out/(src.stem+'.hip'))
