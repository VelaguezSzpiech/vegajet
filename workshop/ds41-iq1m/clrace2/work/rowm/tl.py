import sys,re,collections
f,asm=sys.argv[1:3]
ins={}
for l in open(asm):
    m=re.match(r'\s+(\S.*?)\s+// 0*([0-9A-F]+):',l)
    if m: ins[int(m[2],16)]=m[1]
per=collections.defaultdict(list)
for l in open(f):
    g,a,s,e=l.split(); per[int(g)].append((int(a,16),float(s),float(e)))
c=collections.Counter(); n=collections.Counter(); tot=0; ends=[]; starts=[]
for g,x in per.items():
    starts.append(x[0][1]); ends.append(x[-1][2])
    for i,(a,s,e) in enumerate(x):
        nx=x[i+1][1] if i+1<len(x) else e
        k=ins.get(a,'?').split()[0]
        c[k]+=nx-s; n[k]+=1; tot+=nx-s
N=len(per); print('waves',N,'mean cycles',tot/N,'start min/max',min(starts),max(starts),'end min/mean/max',min(ends),sum(ends)/N,max(ends))
for k,v in c.most_common(14): print('%-26s n/wave %7.1f cycles/wave %8.0f  each %.1f'%(k,n[k]/N,v/N,v/n[k]))
g=per[0]; w=[]
for i,(a,s,e) in enumerate(g):
    nx=g[i+1][1] if i+1<len(g) else e
    if nx-s>60: w.append((round(s),round(nx-s),hex(a),ins.get(a,'?')[:60]))
print(len(w)); [print(z) for z in w[:40]]
