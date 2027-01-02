# hazard.py FILE.s [KERNEL]: wait states a GFX9 (gfx906) needs and the simulator does not model; walks every path (branches followed) up to 6 states back.
#  A VALU writes SGPR/VCC -> VMEM/FLAT/GLOBAL reads that SGPR: 5     B VALU writes VGPR -> DPP reads it: 2      C VALU writes EXEC -> DPP: 5
#  D VALU writes SGPR/VCC -> v_readlane/v_writelane lane select: 4   E VALU writes VCC -> v_div_fmas: 4          F VMEM/FLAT store of >8 bytes, data VGPR rewritten next: 1
#  G v_readlane/VALU writes SGPR -> SMEM reads: none on GFX9 (interlocked)   H s_mov m0 -> LDS add/interp 1 (m0 unused here)
import re,sys
t=open(sys.argv[1]).read()
def regs(x):
    out=set()
    for k,a,b,c in re.findall(r'\b([sv])(?:\[(\d+):(\d+)\]|(\d+))\b',x):
        if c: out.add((k,int(c)))
        else: out|={(k,i) for i in range(int(a),int(b)+1)}
    if re.search(r'\bvcc\b',x): out|={('s',106),('s',107)}
    if re.search(r'\bexec\b',x): out|={('s',126),('s',127)}
    return out
names=re.findall(r'^[0-9a-f]+ <([^>]+)>:',t,re.M)
total=0
for name in names:
    if len(sys.argv)>2 and sys.argv[2]!=name: continue
    b=t[t.index('<'+name+'>:'):]; b=b.split('\n\n')[0]; I=[]
    for l in b.splitlines()[1:]:
        m=re.match(r'\s+(\S+)\s*(.*?)\s*// ([0-9A-F]+):',l)
        if m: I.append((int(m[3],16),m[1],m[2]))
    at={a:i for i,(a,_,_) in enumerate(I)}; pre=[[] for _ in I]
    D=[]
    for i,(a,o,x) in enumerate(I):
        if not o.startswith(('s_branch','s_endpgm','s_setpc')) and i+1<len(I): pre[i+1].append(i)
        if o.startswith(('s_cbranch','s_branch')):
            n=int(re.match(r'(\d+)',x)[1]); n-=65536*(n>32767); j=at.get(a+4+4*n)
            if j is not None: pre[j].append(i)
        p=[y.strip() for y in re.split(r',(?![^\[]*\])',re.sub(r'(op_sel|quad_perm|row_|bank_|dst_sel|src\d_sel|offset|wave_).*','',x))]
        valu=o.startswith('v_'); store='store' in o or o=='ds_write'; dst=set(); src=set()
        if valu:
            nd=1; dst=regs(p[0])
            if re.match(r'v_(add|sub|subrev|addc|subb)_co|v_div_scale|v_mad_(u|i)64',o) and len(p)>1: dst|=regs(p[1]); nd=2
            if o.startswith('v_cmpx'): dst|={('s',126),('s',127)}
            src=regs(','.join(p[nd:]))
        elif o.startswith(('global_','flat_','buffer_','scratch_')): src=regs(','.join(p if store or 'atomic' in o else p[1:])); dst=set() if store else regs(p[0])
        D.append((valu,dst,src,p,o,x))
    def back(i,need,hit):   # does any path reach a hit with fewer than `need` wait states in between
        seen=set(); st=[(j,0) for j in pre[i]]
        while st:
            j,w=st.pop()
            if w>=need or (j,w) in seen: continue
            seen.add((j,w))
            if hit(j): return j,w
            o,x=I[j][1],I[j][2]; w2=w+(int(x.split()[0],0)+1 if o=='s_nop' else 1)
            st+=[(k,w2) for k in pre[j]]
        return None
    bad=[]
    for i,(valu,dst,src,p,o,x) in enumerate(D):
        s={r for r in src if r[0]=='s'}
        def chk(kind,need,hit):
            r=back(i,need,hit)
            if r: bad.append((kind,I[i][0]-I[0][0],o+' '+x,I[r[0]][1]+' '+I[r[0]][2],r[1],need))
        if o.startswith(('global_','flat_','buffer_')) and s: chk('A',5,lambda j:D[j][0] and D[j][1]&s)
        if 'dpp' in o or 'quad_perm' in x or 'row_' in x or 'wave_' in x:
            v=regs(p[1]) if len(p)>1 else set(); chk('B',2,lambda j:D[j][0] and D[j][1]&v); chk('C',5,lambda j:D[j][0] and ('s',126) in D[j][1])
        if o.startswith(('v_readlane','v_writelane')) and len(p)>2:
            v=regs(p[2]); chk('D',4,lambda j:D[j][0] and D[j][1]&v) if v else None
        if o.startswith('v_div_fmas'): chk('E',4,lambda j:D[j][0] and ('s',106) in D[j][1])
    total+=len(bad); print(name,len(I),'instructions,',len(bad),'missing wait states'); [print('  ',*b) for b in bad[:12]]
print('PASS' if not total else 'FAIL'); sys.exit(total>0)
