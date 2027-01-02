# loops.py FILE.s KERNEL : backward branches = loops, with instruction classes per loop body
import re,sys,collections
t=open(sys.argv[1]).read(); b=t[t.index('<'+sys.argv[2]+'>:'):]; b=b[:b.index('\n\n')] if '\n\n' in b else b
I=[]
for l in b.splitlines()[1:]:
    m=re.match(r'\s+(\S+)\s*(.*?)\s*// ([0-9A-F]+):',l)
    if m: I.append((int(m[3],16),m[1],m[2]))
at={a:i for i,(a,_,_) in enumerate(I)}; base=I[0][0]
def cls(o):
    if o.startswith('s_nop'): return 'nop'
    if o.startswith(('s_waitcnt','s_barrier')): return 'wait'
    if o.startswith(('s_load','s_buffer')): return 'smem'
    if o.startswith('s_'): return 'salu'
    if o.startswith('ds_'): return 'lds'
    if o.startswith(('global_','flat_','buffer_')): return 'vmem'
    if 'dpp' in o: return 'dpp'
    if o.startswith(('v_readlane','v_readfirst','v_writelane')): return 'lane'
    if o.startswith(('v_fma','v_mac','v_mad_f','v_mad_mix')): return 'fma'
    return 'valu'
print(len(I),'instructions', dict(collections.Counter(cls(o) for _,o,_ in I)))
for i,(a,o,x) in enumerate(I):
    if o.startswith(('s_cbranch','s_branch')):
        m=re.search(r'<\S+\+0x([0-9a-f]+)>',x+' '); 
        n=re.match(r'(\d+)',x)
        off=int(n[1]); off=off-65536 if off>32767 else off; tgt=a+4+4*off
        if tgt<=a and tgt in at:
            j=at[tgt]; c=collections.Counter(cls(o2) for _,o2,_ in I[j:i+1]); print(f'loop +{tgt-base:#x}..+{a-base:#x}: {i-j+1} instr',dict(c))
