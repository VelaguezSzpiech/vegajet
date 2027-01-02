import struct,glob,json
T={}
for f in sorted(glob.glob('/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*.gguf')):
    d=open(f,'rb')
    r=lambda n:d.read(n)
    u32=lambda:struct.unpack('<I',r(4))[0]; u64=lambda:struct.unpack('<Q',r(8))[0]; s=lambda:r(u64())
    assert r(4)==b'GGUF'; u32(); nt=u64(); nk=u64(); size={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    def val(t):
        if t==8: s()
        elif t==9:
            e=u32(); n=u64()
            if e==8:
                for _ in range(n): s()
            else: d.seek(size[e]*n,1)
        else: d.seek(size[t],1)
    for _ in range(nk): s(); val(u32())
    for _ in range(nt):
        n=s().decode(); k=u32(); r(8*k); t=u32(); u64()
        if 'exps' in n: T[n]=t
g={}; 
for n,t in T.items():
    l=int(n.split('.')[1]); g.setdefault(l,{})[n.split('.')[2]]=t
json.dump(g,open('types.json','w')); import collections as C
N={19:'iq1s',29:'iq1m',17:'iq2xs',16:'iq2xxs',41:'q1_0'}
for l in sorted(g): print(l,{k[4:8]:N.get(t,t) for k,t in g[l].items()},end='; ')
