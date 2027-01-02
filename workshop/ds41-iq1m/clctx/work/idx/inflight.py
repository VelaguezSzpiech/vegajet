# inflight.py FILE.s [KERNEL...] : scalar loads still under way. Every register that a scalar load will write is followed through all paths until s_waitcnt lgkmcnt(0);
# an instruction that reads it gets the old value, one that writes it is overwritten later by the load. gfx9: loads return in any order, so only lgkmcnt(0) is an end.
import re,sys
R=re.compile(r'\bs\[(\d+):(\d+)\]|\bs(\d+)\b|\b(vcc)(?:_lo|_hi)?\b')
def regs(x):
    s=set()
    for m in R.finditer(x):
        s|=set(range(int(m[1]),int(m[2])+1)) if m[1] else {int(m[3])} if m[3] else {'vcc'}
    return s
def kernel(b):
    I=[]
    for l in b.splitlines()[1:]:
        m=re.match(r'\s+(\S+)\s*(.*?)\s*// ([0-9A-F]+):(.*)',l)
        if m: I.append((int(m[3],16),m[1],m[2],m[4]))
    at={a:i for i,(a,*_) in enumerate(I)}; base=I[0][0]; seen={}; todo=[(0,frozenset())]; bad={}
    while todo:
        i,st=todo.pop()
        while i<len(I):
            if i in seen and st<=seen[i]: break
            st=frozenset(st|seen.get(i,frozenset())); seen[i]=st; a,op,x,rest=I[i]; pend=dict(st); 
            if op=='s_waitcnt':
                m=re.search(r'lgkmcnt\((\d+)\)',x)
                if (m and int(m[1])==0) or re.fullmatch(r'0',x.strip()): pend={}
            else:
                u=regs(x)
                for r in u&set(pend): bad.setdefault((a,op,x),set()).add((r,pend[r]))
                if op.startswith('s_load') or op.startswith('s_buffer_load'):
                    for r in regs(x.split(',')[0]): pend[r]=a
            st=frozenset(pend.items())
            if op=='s_endpgm': break
            m=re.search(r'<[^>+]+(?:\+0x([0-9a-f]+))?>',rest)
            if op.startswith('s_branch') or op.startswith('s_cbranch'):
                t=at.get(base+(int(m[1],16) if m and m[1] else 0))
                if t is None: print('  unknown target',hex(a)); break
                if op=='s_branch': i=t; continue
                todo.append((t,st))
            i+=1
    return bad,len(I)
t=open(sys.argv[1]).read(); err=0
for m in re.finditer(r'^[0-9a-f]+ <(\w+)>:',t,re.M):
    if sys.argv[2:] and m[1] not in sys.argv[2:]: continue
    bad,n=kernel(t[m.start():].split('\n\n')[0]); err+=len(bad)
    print(f'{m[1]}: {n} instructions, {len(bad)} use a register of a load under way')
    for (a,op,x),r in sorted(bad.items())[:12]: print(f'   {a:x}: {op} {x[:70]}  registers {sorted(str(q[0]) for q in r)[:6]} of the load at {sorted({hex(q[1]) for q in r})}')
print('FAIL' if err else 'PASS'); sys.exit(bool(err))
