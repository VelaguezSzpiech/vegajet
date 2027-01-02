# chain.py MODULE TIMELINE ...   trips one after the other and the longest waits, in the last and the median group of one launch (functions of trips.py)
import os,re,sys,subprocess
from collections import defaultdict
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
a=sys.argv[1:]
for m,t in zip(a[::2],a[1::2]):
    ends,res=analyse(t,disasm(m)); print('==',os.path.basename(m),'last end %.1f'%ends[-1])
    for (k,s0,e0,nl,now,need,w,top),n in zip(res,('last','median')):
        print(f'  {n} group {k}: {s0:.1f} -> {e0:.1f} us, loads {nl}, trips now {now} need {need}, waiting {w:.1f} us of its waves'); [print('     ',*x) for x in top]
