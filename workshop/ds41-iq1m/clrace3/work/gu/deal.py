import sys,collections as C
def deal(rows,G=120,W=12):
    g=[[0,0] for _ in range(G)]; at=0
    for kind in (0,1):
        for m in rows:
            for _ in range(24*(m//2 if kind==0 else m%2)):
                k,r=divmod(at,G); g[G-1-r if k&1 else r][kind]+=1; at+=1
    return g
for l in open('routes.txt'):
    f=l.split(); rows=[len(x) for x in f[3:]]; g=deal(rows)
    print(f[0],f[1],'rows',sum(rows),C.Counter(map(tuple,g)).most_common(5),'per unit weight',C.Counter(8*(g[i][0]+g[i+1][0])+4*(g[i][1]+g[i+1][1]) for i in range(0,120,2)).most_common(4))
