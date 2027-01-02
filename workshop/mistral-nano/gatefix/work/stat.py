#!/usr/bin/env python3
"""stat.py A.s [B.s] [kernel filter]: static instruction classes per kernel."""
import re,sys,collections
def load(p):
    d={};k=None
    for l in open(p):
        m=re.match(r'^[0-9a-f]+ <(\w+)>:',l)
        if m:
            k=m[1] if not m[1].startswith('L') else k
            d.setdefault(k,[]);continue
        t=l.split('//')[0].split()
        if k and t and not l.startswith(('Disas','/')): d[k].append(t)
    return d
def cls(t):
    o=t[0]
    if o.startswith('flat'): return 'flat'
    if o.startswith('global_load') or o.startswith('buffer_load'): return 'gload'
    if o.startswith('global_'): return 'gstore'
    if o.startswith(('scratch','buffer')): return 'scratch'
    if o.startswith('ds_swizzle') or o.startswith('ds_bperm') or o.startswith('ds_perm'): return 'shfl'
    if o.startswith('ds_'): return 'lds'
    if o.startswith('s_waitcnt'): return 'wait'
    if o.startswith('s_barrier'): return 'barrier'
    if o.startswith('s_load'): return 'sload'
    if o.startswith(('s_cbranch','s_branch')): return 'branch'
    if o.startswith('v_mov_b32') : return 'vmov'
    if re.match(r'v_(fma|mac|mad)_(f32|legacy|f16)',o) : return 'fma'
    if o.startswith('v_'): return 'valu'
    if o in('s_nop',) : return 'nop'
    return 'salu'
C=['total','valu','fma','vmov','salu','sload','gload','gstore','flat','lds','shfl','wait','barrier','branch','scratch','nop']
if __name__=='__main__':
    fs=[a for a in sys.argv[1:] if a.endswith('.s')]; flt=[a for a in sys.argv[1:] if not a.endswith('.s')]
    D=[load(f) for f in fs]
    print('%-26s'%''+' '.join('%7s'%c for c in C))
    for k in D[0]:
        if not k or not k.startswith('vj_') or (flt and k not in flt): continue
        for d in D:
            if k in d:
                c=collections.Counter(map(cls,d[k]));c['total']=len(d[k])
                print('%-26s'%k[-26:]+' '.join('%7d'%c[x] for x in C))
