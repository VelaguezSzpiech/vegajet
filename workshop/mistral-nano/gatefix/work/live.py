#!/usr/bin/env python3
"""live.py FILE.co kernel [top]: VGPR liveness from the disassembly. Prints pressure peaks (local maxima) with source
lines (needs -gline-tables-only for lines) and, for the highest peak, where each live register was last written."""
import re,sys,subprocess
co,k=sys.argv[1:3]; top=int(sys.argv[3]) if len(sys.argv)>3 else 6
want=int(sys.argv[4]) if len(sys.argv)>4 else -1
t=subprocess.run(['/srv/dev/opt/therock-7.12/lib/llvm/bin/llvm-objdump','-d','-l','--no-show-raw-insn','--disassemble-symbols='+k,co],capture_output=True,text=True).stdout
ins=[];labels={};line='?'
def regs(op):
    m=re.fullmatch(r'[-|]*v(\d+)\|?',op.strip().split(' ')[0]) or None
    out=[]
    for a,b in re.findall(r'\bv\[?(\d+)(?::(\d+))?',op): out+=range(int(a),int(b or a)+1)
    return out
for l in t.splitlines():
    if l.startswith(';'): line=l[2:].split('/')[-1]; continue
    m=re.match(r'^<(L\d+)>:',l) or re.match(r'^[0-9a-f]* ?<(L\d+)>:',l)
    if m: labels[m[1]]=len(ins); continue
    if not l.startswith('\t'): continue
    s=l.split('//')[0].strip(); pc=int(re.search(r'// ([0-9A-F]+):',l)[1],16); labels[pc]=len(ins)
    if not s: continue
    op,_,rest=s.partition(' '); a=[x.strip() for x in rest.split(',')] if rest else []
    d=[];u=[]
    if op.startswith(('ds_write','s_','buffer_store','global_store','flat_store','scratch_store','v_cmp','v_readlane','v_readfirstlane')) or op.startswith('v_cmpx'):
        for x in a: u+=regs(x)
    elif a:
        d=regs(a[0])
        for x in a[1:]: u+=regs(x)
        if op.startswith(('v_mac','v_fmac','v_writelane')) or 'UNUSED_PRESERVE' in s or 'op_sel_hi' in s or '_d16' in op: u+=d
        if op.startswith('v_mov_b32_dpp') : pass
        if op.startswith('v_swap'): u+=d
    tgt=None
    if op.startswith(('s_cbranch','s_branch')):
        v=int(rest.split()[0]); v-=65536 if v>32767 else 0; tgt=pc+4+4*v
    ins.append((s,op,set(d),set(u),tgt,line))
n=len(ins); out=[set() for _ in ins]; inn=[set() for _ in ins]
succ=[]
for i,(s,op,d,u,tg,l) in enumerate(ins):
    c=[]
    if op=='s_branch': c=[labels[tg]]
    elif op=='s_endpgm': c=[]
    else:
        if i+1<n: c.append(i+1)
        if tg: c.append(labels[tg])
    succ.append(c)
ch=True
while ch:
    ch=False
    for i in range(n-1,-1,-1):
        o=set().union(*[inn[j] for j in succ[i]]) if succ[i] else set()
        ii=(o-ins[i][2])|ins[i][3]
        if o!=out[i] or ii!=inn[i]: out[i]=o;inn[i]=ii;ch=True
P=[len(out[i]|ins[i][2]) for i in range(n)]
if want>=0: best=[want]
else:
    # peaks separated by at least 60 instructions
    order=sorted(range(n),key=lambda i:-P[i]); best=[]
    for i in order:
        if all(abs(i-j)>60 for j in best): best.append(i)
        if len(best)==top: break
for i in best: print('pressure %d at #%d  %s   [%s]'%(P[i],i,ins[i][0],ins[i][5]))
i=best[0]; L=out[i]|ins[i][2]
print('live at #%d:'%i)
for r in sorted(L):
    j=i
    while j>=0 and r not in ins[j][2]: j-=1
    print('  v%-3d def #%-5d %-70s %s'%(r,j,ins[j][0][:70] if j>=0 else 'entry',ins[j][5] if j>=0 else ''))
