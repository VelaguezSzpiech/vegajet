"""split.py ASM KERNEL TL...: instructions of one wave per group, per weight and row, and where its time goes"""
import collections,re,sys
ins={}; on=False
for l in open(sys.argv[1]):
    m=re.match(r'([0-9a-f]+) <(.*)>:',l)
    if m: on=m[2]==sys.argv[2]; continue
    m=re.match(r'\s+(\S+)(.*?)//\s*([0-9A-F]+):',l)
    if on and m: ins[int(m[3],16)]=(m[1],m[2].strip())
def cls(op,a):
    if op.startswith(('v_fma_f32','v_fmac_f32')): return 'fma'
    if op.startswith('v_cvt'): return 'cvt'
    if op.startswith('ds_'): return 'lds'
    if op.startswith('global_') : return 'vmem'
    if op.startswith('s_load'): return 'smem'
    if op=='s_barrier': return 'barrier'
    if op=='s_waitcnt': return 'wait'
    if op.startswith('v_mul') and 'f32' in op: return 'mul'
    if op.startswith('v_add') and 'f32' in op: return 'fadd'
    if op.startswith('v_fma_mix'): return 'mix'
    if op.startswith('v_'): return 'v_other'
    return 'scalar'
for f in sys.argv[3:]:
    cnt=collections.Counter(); tim=collections.Counter(); other=collections.Counter(); g=set()
    for l in open(f):
        a,pc,s,e=l.split(); g.add(a); op,arg=ins[int(pc,16)]; c=cls(op,arg); cnt[c]+=1; tim[c]+=float(e)-float(s)
        if c in('v_other','fma','vmem','lds'): other[op]+=1
    n=len(g); print(f,'groups',n); T=sum(tim.values())
    print('  per wave:',{k:round(v/n,1) for k,v in cnt.most_common()}); print('  share of wave time:',{k:round(v/T*100,1) for k,v in tim.most_common()}); print('  ',[(k,round(v/n,1)) for k,v in other.most_common(16)])
