# live.py FILE.s KERNEL : vector registers in use per instruction (flow analysis); peaks with the registers and where each was last written
import re,sys
t=open(sys.argv[1]).read(); b=t[t.index('<'+sys.argv[2]+'>:'):].split('\n\n')[0]
I=[]
for l in b.splitlines()[1:]:
    m=re.match(r'\s+(\S+)\s*(.*?)\s*// ([0-9A-F]+):',l)
    if m: I.append((int(m[3],16),m[1],m[2]))
at={a:i for i,(a,_,_) in enumerate(I)}
def regs(x):
    s=set()
    for m in re.finditer(r'\bv\[(\d+):(\d+)\]|\bv(\d+)\b',x): s|=set(range(int(m[1]),int(m[2])+1)) if m[1] else {int(m[3])}
    return s
D=[];U=[];S=[]
for i,(a,o,x) in enumerate(I):
    p=x.split(',',1); d,u=set(),set()
    if o.startswith(('global_store','ds_write','ds_add','buffer_store','v_cmp','v_readlane','v_readfirst')) or (o.startswith('ds_') and 'read' not in o and 'permute' not in o): u=regs(x)
    elif o.startswith(('v_','ds_','global_load','buffer_load')):
        d=regs(p[0]); u=regs(p[1]) if len(p)>1 else set()
        if o.startswith(('v_fmac','v_mac','v_writelane')) or ('dpp' in o and ('bank_mask:0xf' not in x or 'row_mask:0xf' not in x)) : u|=d
    else: u=regs(x) if o.startswith('global') else set()
    D.append(d);U.append(u); s=[i+1] if o not in('s_branch','s_endpgm') else []
    if o.startswith(('s_cbranch','s_branch')):
        k=int(re.match(r'(\d+)',x)[1]); k=k-65536 if k>32767 else k; s.append(at[a+4+4*k])
    S.append([j for j in s if j<len(I)])
L=[set() for _ in I]; ch=True
while ch:
    ch=False
    for i in range(len(I)-1,-1,-1):
        out=set().union(*[L[j] for j in S[i]]) if S[i] else set(); n=(out-D[i])|U[i]
        if n!=L[i]: L[i]=n; ch=True
n=[len(x) for x in L]
step=int(sys.argv[3]) if len(sys.argv)>3 else 60
for i in range(0,len(I),step): w=n[i:i+step]; k=i+w.index(max(w)); print(f'{i:5d} max {max(w)} at {k}: {I[k][1]} {I[k][2][:50]}', 'barrier' if any(I[j][1]=='s_barrier' for j in range(i,min(i+step,len(I)))) else '')
for k in map(int,sys.argv[4:]):
    print(f'== at {k}')
    for v in sorted(L[k]):
        w=[i for i in range(k,-1,-1) if v in D[i]][:1]; r=[i for i in range(k,len(I)) if v in U[i]][:1]
        print(f'v{v}<-{w[0] if w else "?"}:{I[w[0]][1][:22] if w else ""} ->{r[0] if r else "back"}',end=' | ')
    print()
