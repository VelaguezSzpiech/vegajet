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
    f=run(e); r=run([e[0],e[1],e[1]]); s=run([0,0,e[2]-e[1]]); o=run([e[0],e[0],e[0]])
    print(f'rows {k}: groups {e}, all {f["us"]:.2f} us, router and routed_down {r["us"]:.2f}, shared gate/up {s["us"]:.2f}, router alone {o["us"]:.2f}',flush=True)
