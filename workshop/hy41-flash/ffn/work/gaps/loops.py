import re,collections,sys
def ins(f,fn):
    o=[];on=False
    for l in open(f):
        m=re.match(r'^[0-9a-f]+ <(.+)>:',l)
        if m: on=m[1]==fn; continue
        if on and l.startswith('\t'):
            q=l.split('//'); a=int(q[1].split(':')[0],16); t=re.search(r'<\w+\+0x([0-9a-f]+)>',l); o.append((a,q[0].split()[0],int(t[1],16) if t else None))
    return o
for f,fn in (('dense.s','vj_hy41_pre_diag'),('gemm.s','vj_hy41_pre_gemm_q8')):
    I=ins(f,fn); base=I[0][0]
    for a,op,t in I:
        if op.startswith('s_cbranch') and t is not None and t+base<a: 
            body=[x for x in I if t+base<=x[0]<=a]; c=collections.Counter('fmac' if 'fmac' in o or 'mac_f32' in o or 'fma_' in o else 'valu' if o[0]=='v' else 'glob' if o.startswith('global') or o.startswith('flat') else 'wait' if o=='s_waitcnt' else 'salu' for _,o,_ in body)
            print(fn,hex(t),hex(a-base),len(body),dict(c), collections.Counter(o for _,o,_ in body if o[0]=='v' and 'mac' not in o).most_common(7))
        if op=='s_branch' and t is not None and t+base<a: print('   branch back',hex(t),hex(a-base))
