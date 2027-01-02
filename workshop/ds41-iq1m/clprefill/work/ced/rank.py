"""Card time per kernel, layers 0-19 and 20-39, mean and max of the three cards, from a tile trace (40 ns ticks)."""
import sys,re,collections
f=sys.argv[1];T=collections.defaultdict(lambda:[[0]*3,[0]*3]);N=collections.Counter()
for l in open(f):
    x=l.rstrip('\n').split('\t')
    if x[0]!='P': continue
    h=int(x[1])%40>=20;n=x[4].split('@')[0].replace('vj_ds41_tile_','')
    T[n][h][int(x[2])]+=(int(x[11])-int(x[10]))/25e3;N[n]+=1
print('%-18s %7s | %6s %6s %6s mean %6s | mean 20-39'%('kernel','launch','c0','c1','c2',''))
for n,v in sorted(T.items(),key=lambda q:-sum(q[1][0])):
    if sum(v[0])/3>1.5: print('%-18s %7d | %6.1f %6.1f %6.1f mean %6.1f | %6.1f'%(n,N[n],*v[0],sum(v[0])/3,sum(v[1])/3))
for h in(0,1): print('sum',h,[round(sum(v[h][c] for v in T.values())) for c in range(3)])
