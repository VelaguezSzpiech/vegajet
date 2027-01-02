# layers 1 and 14 up to the end of the engram part: per card busy by kernel, idle, transfers; and which card ends last in every chunk
import collections,struct
M=collections.defaultdict(list);C={};P=collections.defaultdict(list)
for q in open('/srv/dev/projects/ds41-iq1m/clpipe/work/fa24.tsv'):
    v=q.rstrip('\n').split('\t')
    if v[0]=='M': M[int(v[1])].append((v[3],int(v[4])))
    elif v[0]=='C': C[int(v[1]),int(v[2])]=tuple(map(int,v[3:7]))
    elif v[0] in 'PA' and v[4]!='BARRIER': P[int(v[1]),int(v[2])].append(v)
for l in (1,14):
    m=M[l]; lo=m[0][1]; e=[]; 
    for r in range(3):
        g0,h0,g1,h1=C[l,r]; f=lambda g:(h0+(int(g)-g0)*(h1-h0)/(g1-g0)-lo)/1e6
        a=sorted((f(v[10]),f(v[11]),v[4][13:],int(v[6])) for v in P[l,r]); hc=next(x for x,y,n,_ in a if n=='hcmix'); e.append((a,hc))
        k=collections.Counter()
        for x,y,n,_ in a:
            if y<=hc+.01: k[n]+=y-x
        print('layer',l,'card',r,'hcmix starts %.2f'%hc,{n:round(t,1) for n,t in k.items()},'idle %.1f'%(hc-sum(k.values())))
    # chunks: groups of q5k_2048 split by copies from the host
    for r in range(3):
        a,hc=e[r]; s=[]; cur=None
        for x,y,n,g in a:
            if y>hc+.01: break
            if n=='q5k_2048':
                if cur is None: cur=[x,y,0]
                cur[1]=y; cur[2]+=g*16
            elif cur and n=='copy' and x-cur[1]>.15: s.append(cur); cur=None
            elif cur and n=='engram': s.append(cur); cur=None
        if cur: s.append(cur)
        print('  card',r,'chunks start-end(rows):',' '.join('%.1f-%.1f(%d)'%tuple(c) for c in s))
