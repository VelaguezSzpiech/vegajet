import re,sys,numpy as np
L=[l.rstrip('\n') for l in open(sys.argv[1],errors='replace')]
flips=[];rows=[];cur=[];
for l in L:
    if l.startswith('FLIP'):
        m=re.match(r'FLIP follows=(\d) (\w+) layer=(\d+) at=(\d+) value=(\d+) before rounding=(\S+) boundary=(\S+) relative distance=(\S+) code reference=(-?\d+) step=(-?\d+)',l); cur.append((m[2],int(m[3]),int(m[4]),int(m[5]),float(m[6]),float(m[7]),float(m[8]),int(m[9]),int(m[10])))
    elif l.startswith('CONTROL'):
        m=re.match(r'CONTROL (\S+) pos=(\d+) follows=(\S+) relL2=(\S+) .*of a layer=(\S+)',l); rows.append((m[1],int(m[2]),m[3],float(m[4]),float(m[5]),cur)); cur=[]
    elif l.startswith(('ONE CODE','MUST FAIL')): cur=[]
good=[r for r in rows if r[2] in('six','one')]
w=[(f,r) for r in good for f in r[5] if f[0]=='window']; a=np.array([abs(f[4]-f[5]) for f,_ in w]); b=np.array([f[5] for f,_ in w]); rel=np.array([f[6] for f,_ in w]); st=np.array([abs(f[7]-f[8]) for f,_ in w])
print('window codes',len(w),'steps',np.bincount(st),'relative > 1e-4:',(rel>1e-4).sum()); print('absolute distance in units of the block scale (block maximum 224..448): median %.1e 99%% %.1e max %.1e'%(np.median(a),np.percentile(a,99),a.max()))
for lo,hi in ((0,.02),(.02,.2),(.2,2),(2,20),(20,500)):
    s=(b>=lo)&(b<hi); print('  boundary',lo,hi,'n',s.sum(),*(['abs max %.1e rel max %.1e'%(a[s].max(),rel[s].max())] if s.any() else []))
for f,r in [(f,r) for r in good for f in r[5] if f[0]!='window']: print('compressed/key',r[:4],f)
print('largest absolute distances:'); 
for i in np.argsort(-a)[:8]: print('  %.2e'%a[i],w[i][1][:5],w[i][0])
print('steps >1:',[(w[i][1][:4],w[i][0]) for i in np.nonzero(st>1)[0]][:10])
print('above 1e-6:'); 
for r in good:
    if r[3]>1e-6: print('  ',r[:5],'codes',len(r[5]))
print('router layer above 1e-5:',[r[:5] for r in good if r[4]>1e-5])
