import sys,re,collections
tl,dis,ker=sys.argv[1:4]
ins={};on=0
for l in open(dis):
    m=re.match(r'^([0-9a-f]+) <(\S+)>:',l)
    if m: on=m[2]==ker; base=int(m[1],16); continue
    if on:
        m=re.search(r'^\s+(\S.*?)\s+// ([0-9A-F]+):',l)
        if m: ins[int(m[2],16)]=m[1]
R=[(int(a),int(b,16),float(c),float(d)) for a,b,c,d in (l.split()[:4] for l in open(tl))]
g=[r for r in R if r[0]==0]
off=0 if min(r[1] for r in g) in ins else min(ins)-min(r[1] for r in g)
W=collections.Counter()
for r in g: W[int(r[1]+off)]+=r[3]-r[2]
T=sum(W.values());print('total',T,'n',len(g))
for a,c in sorted(W.most_common(40)): print(hex(a),round(100*c/T,1),ins.get(a,'?')[:80])
