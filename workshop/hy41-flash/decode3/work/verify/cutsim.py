import sys; sys.path[:0]=['/srv/dev/projects/irongate/sim','/srv/dev/projects/hy41-flash/decode3/work/en2new']
from real import *
E='/srv/dev-bulk/builds/hy41/decode3/en3k/'; fn=load(['/srv/dev-bulk/builds/hy41/decode3/hand-en3k/mod']); print(card.version())
for k in (2,3,4):
    m=Mem(E+f'new-c1-k{k}.txt'); x=next(r for r in m.runs if r[1]==5 and 'split_first2' in r[2]); ka=bytearray(x[7])
    seg=[struct.unpack_from('<3Q6I',ka,48*i) for i in range(3)]
    if k==2: print('segments: rows, wg_end, q, rem, shape', [s[3:] for s in seg])
    for a in struct.unpack_from('<2Q',ka,200):
        if not m.owner(a): m.all.append((a&~0xffff,1<<20))
    m.all.sort(); m.st=np.array([a for a,_ in m.all],np.uint64)
    off=next(o for o in range(24,48,4) if [struct.unpack_from('<I',ka,48*i+o)[0] for i in range(3)][2]==x[4]); e=[struct.unpack_from('<I',ka,48*i+off)[0] for i in range(3)]
    def run(ends):
        q=bytearray(ka); [struct.pack_into('<I',q,48*i+off,v) for i,v in enumerate(ends)]; return m.launch(fn,(*x[:4],ends[2],*x[5:7],bytes(q)),{'dram':520.})
    qoff=off+4; R=[168,520]
    def cut(qr,qd,shared=True):
        q=bytearray(ka); n0=-(-R[0]//qr); n1=n0+-(-R[1]//qd); n2=n1+(e[2]-e[1] if shared else 0)
        for i,v in enumerate((n0,n1,n2)): struct.pack_into('<I',q,48*i+off,v)
        struct.pack_into('<I',q,qoff,qr); struct.pack_into('<I',q,48+qoff,qd)
        return m.launch(fn,(*x[:4],n2,*x[5:7],bytes(q)),{'dram':520.})['us']
    print(f'rows {k}: rows a group (router, routed_down), with shared / without:',' | '.join(f'{a},{b}: {cut(a,b):.2f} / {cut(a,b,False):.2f}' for a,b in ((16,16),(8,16),(8,8))),flush=True)
