import numpy as np
exec(open('survey2.py').read().split('firsts=[]')[0])
RR={n:read('survey/s1.'+n) for n in ('code1','prose2','prose1full','code1full')}
for n,p,l in (('code1',40,38),('code1',40,39)):
    for k in (0,1): w=RR[n][p,l,k][1]; print(n,p,l,'one six'.split()[k],{i:round(x,5) for i,x in w.items()},'sum %.4f'%sum(w.values()))
print('largest relL2:',sorted(((v,)+k for k,v in rel.items()),reverse=True)[:6])
print('exchanges: text pos layer | lost weights | new weights | sum one, six | common change')
for n,R in RR.items():
    for p in sorted({k[0] for k in R}):
        for l in range(40):
            a,b=R[p,l,0][1],R[p,l,1][1]
            if set(a)!=set(b):
                c=[abs(b[i]/a[i]-1) for i in a if i in b]
                print('  ',n,p,l,['%.4f'%a[i] for i in a if i not in b],['%.4f'%b[i] for i in b if i not in a],'%.3f %.3f'%(sum(a.values()),sum(b.values())),'%.1e'%max(c or [0]),'relL2 %.1e'%rel[n,p])
A,Bb=RR['code1'],RR['code1full']; same=[p for p in range(6,140) if (p,0,0) in A and (p,0,0) in Bb and all((A[p,l,0][0]==Bb[p,l,0][0]).all() for l in range(40))]; print('positions where code1 and code1full have identical one-row windows:',len(same),same[:5],same[-3:])
for err in (3e-7,6e-7):
    t=[]
    for (p,l,k),v in RR['code1full'].items():
        if k==0:
            x=np.abs(val(v[0])); s=2.**(np.repeat(v[0][512:].astype(int),32)-127); sp=2.**(np.floor(np.log2(np.maximum(x/s,2**-6))))/8*s; t.append((np.sqrt(2/np.pi)*err*np.sqrt((x*x).mean())/sp).sum())
    print('ESTIMATE flips per position at relative error %.0e: %.2f'%(err,40*np.mean(t)))
fl=[l for n,R in RR.items() for p in {k[0] for k in R} for l in [next((l for l in range(40) if (R[p,l,0][0]!=R[p,l,1][0]).any()),None)] if l is not None]; print('first flipped layer histogram by 5:',np.histogram(fl,bins=range(0,41,5))[0],'positions with any flip',len(fl))
print('candidates near 1e-4 and 3e-3, one flip first:')
for (n,p),v in sorted(rel.items(),key=lambda x:x[1]):
    if 8e-5<v<1.3e-4 or 2.8e-3<v<3.2e-3:
        l=next((l for l in range(40) if (RR[n][p,l,0][0]!=RR[n][p,l,1][0]).any()),None)
        if l is not None: x,y=RR[n][p,l,0][0],RR[n][p,l,1][0]; i=np.nonzero(x!=y)[0]; print('  ',n,p,'%.2e'%v,'layer',l,'values',[(int(j),int(x[j]),int(y[j])) for j in i[:3]])
