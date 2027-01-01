"""firstbits.py   ffn_first with 8 rows a sending group against today's 16: every byte the launch writes, on the same made-up weights (finite) and inputs. Simulator d6476e8ccf61."""
import sys; sys.path[:0]=['/srv/dev/projects/irongate/sim','/srv/dev/projects/hy41-flash/decode3/work/en2new']
from real import *
E='/srv/dev-bulk/builds/hy41/decode3/en3k/'; fn=load(['/srv/dev-bulk/builds/hy41/decode3/hand-en3k/mod']); print(card.version())
for k in (2,3,4):
    res=[]
    for q in (16,8):
        m=Mem(E+f'new-c1-k{k}.txt',seed=7); x=next(r for r in m.runs if r[1]==5 and 'split_first2' in r[2]); b=bytearray(x[7])
        for a in struct.unpack_from('<2Q',b,200):
            if not m.owner(a): m.all.append((a&~0xffff,1<<20))
        m.all.sort(); m.st=np.array([a for a,_ in m.all],np.uint64)
        n0=-(-168//q); n1=n0+-(-520//q)
        if q==8:
            for i,v in enumerate((n0,n1,240)): struct.pack_into('<I',b,48*i+28,v)
            struct.pack_into('<I',b,32,8); struct.pack_into('<I',b,80,8); struct.pack_into('<2I',b,128,512//(240-n1),512%(240-n1))
        for v in struct.unpack(f'<{len(b)//8}Q',b[:len(b)//8*8]): 
            if v>=1<<40: m.get(v)
        old={a:s.copy() for a,s in m.seg.items() if len(s)<64_000_000}; r=m.launch(fn,(*x[:7],bytes(b)))
        res.append({a:s.copy() for a,s in m.seg.items()}); ch={a:int((s!=old[a]).sum()) for a,s in m.seg.items() if a in old}
        ys=[struct.unpack_from('<Q',b,48*i+16)[0] for i in range(3)]; print(k,q,round(r['us'],2),'bytes changed',{hex(a):n for a,n in ch.items() if n},'finite',all(np.isfinite(m.view(y,2048 if i==2 else (672,2080)[i],np.float32)).all() for i,y in enumerate(ys)),flush=True)
    print('rows',k,'EQUAL' if all((res[0][a]==res[1][a]).all() for a in res[0]) and res[0].keys()==res[1].keys() else 'DIFFERENT',flush=True)
