# MEASURED busy time per kernel by row count (rows come from the M line before the packets). Mean over the traced steps, card with the longest sum.
import sys,collections
B=collections.defaultdict(lambda:collections.defaultdict(float)); C=collections.defaultdict(lambda:collections.defaultdict(int)); st=collections.defaultdict(set); sp={}
rows=None; sid=0; last=None
for l in open(sys.argv[1]):
    c=l.rstrip('\n').split('\t')
    if c[0]=='M':
        if (c[1],c[2])!=last or c[3]=='begin': sid+=c[3]=='begin'; last=(c[1],c[2])
        rows=int(c[2])
    elif c[0]=='P' and c[4]!='BARRIER':
        k=(rows,c[2]); n=c[4].split('@')[0].replace('vj_ds41_iq1m_',''); s,e=int(c[10]),int(c[11])
        B[k][n]+=(e-s)/25; C[k][n]+=1; st[k].add(sid)
        a=sp.setdefault((sid,c[2],rows),[s,e]); a[0]=min(a[0],s); a[1]=max(a[1],e)
R=sorted({r for r,_ in B}); print('traced steps',{r:len(st[r,'0']) for r in R},'span ms',{r:round(sorted((v[1]-v[0])/25e3 for k,v in sp.items() if k[2]==r)[len(st[r,'0'])*3//2],2) for r in R})
for rk in '012':
    print('card',rk,'busy ms',{r:round(sum(B[r,rk].values())/len(st[r,rk])/1e3,2) for r in R})
    names=set().union(*[B[r,rk] for r in R]); f=lambda n,r:B[r,rk][n]/len(st[r,rk]) if n in B[r,rk] else 0
    for n in sorted(names,key=lambda n:-max(f(n,r) for r in R))[:26]: print('  %-34s'%n,'  '.join('m%d %6.0f us x%-3d'%(r,f(n,r),C[r,rk][n]/len(st[r,rk])) for r in R))
