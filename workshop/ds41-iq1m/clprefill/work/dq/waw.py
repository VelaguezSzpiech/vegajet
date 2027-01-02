"""waw.py ASM KERNEL-SUBSTRING: scalar registers with a load on its way that are read, written or loaded again before s_waitcnt lgkmcnt covers it.
Scalar loads return in any order: two loads into the same register race. Follows every branch once per different state (sets of registers in flight)."""
import re,sys
def regs(a):
    r=set()
    for m in re.finditer(r'\bs\[(\d+):(\d+)\]|\bs(\d+)\b',a): r|=set(range(int(m[1]),int(m[2])+1)) if m[1] else {int(m[3])}
    return r
K={}; cur=None
for l in open(sys.argv[1]):
    m=re.match(r'[0-9a-f]+ <(.*)>:',l)
    if m: cur=K.setdefault(m[1],[]); continue
    m=re.match(r'\s+(\S+)\s*(.*?)\s*//\s*([0-9A-F]+):\s*(\S+)',l)
    if m and cur is not None: cur.append((int(m[3],16),m[1],m[2]))
bad=0
for k,ins in K.items():
    if sys.argv[2] not in k: continue
    at={p:i for i,(p,_,_) in enumerate(ins)}; seen=set(); todo=[(0,frozenset())]; found={}
    while todo:
        i,f=todo.pop()
        while i<len(ins):
            if (i,f) in seen: break
            seen.add((i,f)); p,op,a=ins[i]
            if op=='s_waitcnt' and 'lgkmcnt(0)' in a: f=frozenset(); i+=1; continue
            t=regs(a)
            if t&f: found.setdefault(p,(op,a,sorted(t&f)))
            if op.startswith('s_load'):
                f=f|regs(a.split(',')[0])
            if op=='s_endpgm': break
            if op=='s_branch' or op.startswith('s_cbranch'):
                o=int(a.split()[0]); o-=65536 if o>32767 else 0; j=at.get(p+4+4*o)
                if op=='s_branch': i=j; continue
                todo.append((j,f))
            i+=1
    print(k,'states',len(seen),'PASS' if not found else 'FAIL'); bad+=bool(found)
    for p,x in list(found.items())[:4]: print('   %x'%p,*x)
sys.exit(bad>0)
