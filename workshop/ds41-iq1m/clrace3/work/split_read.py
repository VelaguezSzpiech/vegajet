"""split_read.py: choice of the split from split_sim.log. ms per step = measured wait of the passes with 64 slots (p1m 4.07 ms, m1m 1.02) scaled; gain = the smaller one of counting experts and counting MB on the slowest link."""
R={}
for l in open('split_sim.log'):
    p=l.split('|'); h=tuple(p[0].split())
    if h[0] in('FULL','T132','T56'): R[h]=[tuple(map(float,x.split())) for x in p[1:]]
    else: print(l.strip())
F=lambda n:R[('FULL',str(n),'4546560','0')]; T=['p12k','fit-code','fit-prose','test-code','test-prose']; us=.24*.84
def gain(b,v): return [us*b[i][0]*min(1-v[i][0]/b[i][0],1-v[i][1]/b[i][1]) for i in range(5)]
f=lambda g:' '.join(f'{n} {x:.2f}' for n,x in zip(T,g))
print('wait at 64 full, scaled, ms:',f([us*x[0] for x in F(64)])); print('132 full against 64 full, ms per step:',f(gain(F(64),F(132)))); print('64 full against 56 full:',f(gain(F(56),F(64))))
for mem,ref in((132,64),(56,56)):
    r=[(h[1:],gain(F(ref),v)) for h,v in R.items() if h[0]==f'T{mem}']; print(f'--- memory of {mem} full slots in two sizes, against {ref} full')
    for name,key in(('best for p12k',lambda x:x[1][0]),('best for the four long texts',lambda x:sum(x[1][1:])),('best sum of both',lambda x:x[1][0]/max(y[1][0] for y in r)+sum(x[1][1:])/max(sum(y[1][1:]) for y in r))):
        for h,g in sorted(r,key=key,reverse=True)[:4]: print(f'{name}: {h[0]} full + {h[2]} of {int(h[1])/1e6:.3f} MB: {f(g)}')
print('--- sensitivity, memory of 132: every split tried'); r=[(h[1:],gain(F(64),v)) for h,v in R.items() if h[0]=='T132']
for i,n in enumerate(T): g=sorted(x[1][i] for x in r); print(f'{n}: worst split {g[0]:.2f}, best {g[-1]:.2f}, chosen 56 + 135 of 2.550: '+', '.join(f'{x[1][i]:.2f}' for x in r if x[0][0]=='56' and abs(int(x[0][1])/1e6-2.55)<.002))
print('splits worse than 64 full somewhere:',sum(min(x[1])<0 for x in r),'of',len(r))
