import re,sys,struct,glob,collections
# weight formats per layer from the gguf headers
T={12:'q4k',14:'q5?',16:'iq2xxs',17:'iq2xs',19:'iq1s',24:'iq1m',28:'iq2s',29:'iq2m',30:'bf16',1:'f16',0:'f32',8:'q8',13:'q5ks'}
sz={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
ty={}
for fn in sorted(glob.glob('/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/*.gguf')):
    f=open(fn,'rb'); R=lambda s:struct.unpack('<'+s,f.read(struct.calcsize('<'+s)))[0]
    f.read(4);R('I');nt=R('Q');nk=R('Q')
    S=lambda:f.read(R('Q')).decode('utf8','replace')
    def V(t):
        if t==8: S()
        elif t==9:
            a=R('I');c=R('Q')
            if a in sz: f.seek(sz[a]*c,1)
            else:
                for _ in range(c): V(a)
        else: f.seek(sz[t],1)
    for _ in range(nk): S(); V(R('I'))
    for _ in range(nt):
        n=S();d=R('I');f.seek(8*d,1);t=R('I');R('Q')
        a=re.match(r'blk\.(\d+)\.ffn_(gate|up|down)_exps',n)
        if a: ty[int(a[1]),a[2]]=T.get(t,str(t))
F=collections.defaultdict(dict)
for x in open(sys.argv[1],errors='replace'):
    a=re.match(r'FLOWL (\d+) r(\d+) n(\d+) p16 (.*)',x)
    if a: F[int(a[3]),int(a[1])][int(a[2])]=[int(i.split(':')[0]) for i in a[4].split()]
print('formats gate/up/down:',' '.join(f"{l}:{ty.get((l,'gate'))}/{ty.get((l,'up'))}/{ty.get((l,'down'))}" for l in range(40)))
def show(n,l):
    m=collections.defaultdict(list)
    for r,es in F[n,l].items():
        for e in es: m[e].append(r)
    print(f'n={n} L{l} {ty.get((l,"gate"))}/{ty.get((l,"down"))}:',' '.join(f"{e}<{''.join(map(str,v))}>" for e,v in sorted(m.items()) if len(v)>1))
for n,l in [(2,12),(2,13),(4,13),(2,28),(2,29),(4,28),(4,29),(4,1),(4,2),(3,2),(6,2),(4,16),(4,17),(4,18),(6,35),(6,36),(6,20),(6,33)]: show(n,l)
