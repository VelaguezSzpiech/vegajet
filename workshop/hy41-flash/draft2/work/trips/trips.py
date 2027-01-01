#!/usr/bin/env python3
"""trips.py DUMP MOD OUT [KERNEL-SUBSTRING...]   memory trips one after the other in every live kernel, from executed code (simulator timeline, one thread, dry).
One launch per (kernel, grid, what), arguments of the real list. now: a load is one trip deeper than every load a wait has already forced to be there.
need: one trip deeper than the loads its address registers come from. Differences are trips that only the order of the code makes serial."""
import os,re,struct,sys,subprocess,glob
from collections import defaultdict
sys.path.insert(0,'/srv/dev/projects/irongate/sim')
import numpy as np, card, isa
DUMP,MOD,OUT=sys.argv[1:4]; only=sys.argv[4:]; WAVES=[int(x) for x in os.environ.get('WAVES','0,1').split(',')]
mem,runs=[],{}
for s in open(DUMP):
    p=s.split()
    if p[1]!='0': continue
    if p[0]=='MEM': mem.append((int(p[2]),int(p[3])))
    else: runs.setdefault((p[3],p[5],p[4]),[0,p])[0]+=1
mem.sort(); starts=np.array([m[0] for m in mem],np.uint64)
def owner(v):
    i=int(np.searchsorted(starts,np.uint64(v),'right'))-1
    return mem[i] if i>=0 and mem[i][0]<=v<mem[i][0]+mem[i][1] else None
fn,path={},{}
for f in sorted(glob.glob(MOD+'/*.hsaco')):
    c=isa.Code(f)
    for k in c.kd: fn.setdefault(k,c); path.setdefault(k,f)
def disasm(f):
    t={}
    for l in subprocess.run(['/opt/rocm-6.4.1/llvm/bin/llvm-objdump','-d',f],capture_output=True,text=True).stdout.splitlines():
        m=re.match(r'\s+(\S.*?)\s*// ([0-9A-F]+):',l)
        if m: t[int(m[2],16)]=re.sub(' +',' ',m[1])
    return t
def regs(o):
    o=o.strip().strip('-|'); m=re.match(r'^([vs])\[(\d+):(\d+)\]$',o)
    if m: return [m[1]+str(i) for i in range(int(m[2]),int(m[3])+1)]
    if re.match(r'^[vs]\d+$',o): return [o]
    return ['vcc'] if o.startswith('vcc') else ['m0'] if o=='m0' else ['scc'] if o=='scc' else []
def parse(t):
    a=t.split(' ',1); n=a[0]; ops=re.split(r',\s*',re.sub(r'\s+(offset|glc|slc|dst_sel|op_sel|quad_perm|row_|src).*$','',a[1])) if len(a)>1 else []
    return n,ops
def analyse(tl,txt):
    end=defaultdict(float); lo=1<<62                       # two passes: the timeline of the head has 5 million lines
    for l in open(tl):
        a=l.split(); k=int(a[0]); end[k]=max(end[k],int(a[3])/1725); lo=min(lo,int(a[1],16))
    order=sorted(end,key=lambda k:end[k]); res=[]; keep={order[-1],order[len(order)//2]}; g=defaultdict(list)
    for l in open(tl):
        a=l.split()
        if int(a[0]) in keep: g[int(a[0])].append((int(a[1],16),int(a[2])/1725,int(a[3])/1725))
    base=0 if lo in txt else lo-min(txt)
    for k in (order[-1],order[len(order)//2]):
        rd=defaultdict(int); vm=[]; sm=[]; done=0; nmax=dmax=0; stall=defaultdict(lambda:[0.,0,'']); nl=0
        for ad,s,e in g[k]:
            t=txt.get(ad-base)
            if not t: continue
            n,ops=parse(t)
            if n=='s_waitcnt':
                q=re.search(r'vmcnt\((\d+)\)',t); r=re.search(r'lgkmcnt\((\d+)\)',t); what=''
                if q:
                    while len(vm)>int(q[1]): d,what=vm.pop(0); done=max(done,d)
                if r:
                    while len(sm)>int(r[1]):
                        d,w=sm.pop(0); done=max(done,d); what=what or w
                if e-s>.05: z=stall[ad-base]; z[0]+=e-s; z[1]+=1; z[2]=what
                continue
            srcs=[x for o in ops[1:] for x in regs(o)]; load=re.match(r'(global_load|buffer_load|flat_load|s_load)',n) or ('atomic' in n and 'glc' in t)
            if n.startswith(('v_fmac','v_mac')) or 'store' in n: srcs+=regs(ops[0])
            dd=max([rd[x] for x in srcs]+[0])
            if load:
                nd=done+1; nl+=1; dd+=1; nmax=max(nmax,nd); dmax=max(dmax,dd); (sm if n.startswith('s_') else vm).append((nd,t[:44]))
            elif n.startswith('ds_') and 'store' not in n and ('read' in n): sm.append((done,'ds'))
            elif n.startswith('ds_write'): sm.append((done,'ds'))
            if ops and 'store' not in n and not n.startswith(('ds_write','s_cbranch','s_cmp','s_barrier','s_branch')):
                for x in regs(ops[0]): rd[x]=dd
                if n.startswith(('v_add_co','v_addc_co','v_cmp')) : rd['vcc']=dd
        top=sorted(stall.items(),key=lambda z:-z[1][0])[:7]
        res.append((k,min(r[1] for r in g[k]),end[k],nl,nmax,dmax,sum(z[0] for _,z in stall.items()),[(hex(a),round(z[0],2),z[1],z[2]) for a,z in top]))
    ends=[end[k] for k in order]
    return ends,res
cache={}
for (k,gx,what),(count,p) in sorted(runs.items()):
    if only and not any(o in k for o in only): continue
    if k not in fn or 'site4' in k or k in('vj_hy41_site','vj_hy41_hc_site','vj_hy41_split_pick2'): print(k,'skipped (waits for cards)'); continue
    gx,gy,block=int(p[5]),int(p[6]),int(p[7]); ka=bytes.fromhex(p[8])
    own=sorted({owner(v) for v in struct.unpack(f'<{len(ka)//8}Q',ka[:len(ka)//8*8])}-{None})
    segs=[(a,np.zeros((n+4095)&~4095,np.uint8)) for a,n in own]
    if k=='vj_hy41_split_first2': segs+=[(v,np.zeros(1<<20,np.uint8)) for v in sorted({v&~4095 for v in struct.unpack_from('<2Q',ka,200) if v and not owner(v)})]
    txt=cache.setdefault(path[k],None) or cache.__setitem__(path[k],disasm(path[k])) or cache[path[k]]
    for w in WAVES:
        if w*64>=block: continue
        os.environ['SIM_TL']=OUT; os.environ['SIM_TLW']=str(w)
        try: f=card.launch(fn[k],k,ka,(gx*block,gy,1),(block,1,1),segs,threads=1)
        except Exception as e: print(k,'FAILED',str(e)[:200],flush=True); break
        tl=OUT+'.'+str(gx*gy); ends,res=analyse(tl,txt); os.unlink(tl)
        print(f'== {k[8:]} x{count} grid {gx} block {block} wave {w}: {f["us"]:.2f} us; groups end first {ends[0]:.1f} median {ends[len(ends)//2]:.1f} last {ends[-1]:.1f}')
        for name,r in zip(('last','median'),res): print(f'   {name} group {r[0]}: {r[1]:.1f} -> {r[2]:.1f} us, loads {r[3]}, trips now {r[4]} need {r[5]}, waiting {r[6]:.1f} us;',*[f'\n        {a} {us} us in {n}x for {w}' for a,us,n,w in r[7]],flush=True)
