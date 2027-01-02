import sys,collections as C,statistics as S
P=[]
for l in open(sys.argv[1]):
    f=l.rstrip('\n').split('\t')
    if f[0]=='P': P.append((f[1],f[2],f[4].replace('vj_ds41_iq1m_','').split('@')[0],int(f[5]),int(f[6]),(int(f[11])-int(f[10]))*0.04))
runs=C.Counter(p[0] for p in P); wide={r for r in runs if any(p[0]==r and p[2].startswith('gu_m6_f32_iq1s') for p in P)}
print('runs',len(runs),'six rows',len(wide),sorted(wide)[:3])
d=C.defaultdict(list)
for r,c,n,gx,gy,t in P:
    if r in wide and (n.startswith('gu_') or n.startswith('down_')): d[c,n].append((t,gx,gy))
for (c,n),v in sorted(d.items()): print(c,n,'per step %.1f'%(len(v)/len(wide)),'us each %.1f'%S.median(t for t,_,_ in v),'sum/step %.0f'%(sum(t for t,_,_ in v)/len(wide)),'grids',C.Counter((a//256,b) for _,a,b in v).most_common(2))
