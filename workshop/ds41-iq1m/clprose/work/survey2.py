import sys; sys.argv=[sys.argv[0]]
import numpy as np
exec(open('survey.py').read().split('tot=collections')[0])
rel={}
for l in open('cards/survey1.log',errors='replace'):
    if l.startswith('SURVEY '): t=l.split(); rel[t[1],int(t[2][4:])]=float(t[3][6:])
def val(w): # window row as real values
    c=w[:512]; return np.where(c&128,-1,1)*e4m3(c&127)*2.**(np.repeat(w[512:].astype(int),32)-127)
firsts=[];big=[];clean=[]
for n in ('code1','prose2','prose1full','code1full'):
    R=read('survey/s1.'+n)
    for p in sorted({k[0] for k in R}):
        r=rel[n,p]; f=None; prof=[]
        for l in range(40):
            a,b=R[p,l,0],R[p,l,1]; d=np.abs(sg(a[0][:512])-sg(b[0][:512])); va,vb=val(a[0]),val(b[0])
            e=np.linalg.norm(va-vb)/np.linalg.norm(va); same=set(a[1])==set(b[1])
            w=max([abs(b[1][i]/a[1][i]-1) for i in a[1] if i in b[1]] or [9]); prof.append((l,int((d>0).sum()),int(d.max()),e,w,same))
            if f is None and d.any(): f=(l,int((d>0).sum()),int(d.max()),e,w,prof[-2][4] if l else 0)
            if a[2] is not None:
                for k,c in ((0,a),(1,b)):
                    x=exact(*c[2][:4],p); m=np.nonzero(codes(x[2])!=nib(c[2][4]))[0]
                    for i in m: print('WRONG CODE',n,p,l,'one six'.split()[k],i,repr(x[2][i]),'code',nib(c[2][4])[i],'exact',codes(x[2])[i],'distance %.2e'%np.abs(B-abs(x[2][i])).min())
        if r>1e-3: firsts.append((n,p,r)+f)
        if f is None: clean.append(r)
        if (n,p) in (('code1',40),('code1',44),('code1',45),('code1',46),('code1',8)): 
            print(n,p,'relL2 %.1e'%r); print('  layer:values/step/window relL2/expert weight change/same experts'); print('  '+' '.join('%d:%d/%d/%.0e/%.0e/%d'%x for x in prof))
print('jumps',len(firsts),'of',len(rel)); F=firsts
print('first window difference: values==1 and step==1:',sum(x[4]==1 and x[5]==1 for x in F),' others:',[x for x in F if not(x[4]==1 and x[5]==1)][:20])
print('expert-weight change in the layer before / at first difference: max %.1e / %.1e'%(max(x[8] for x in F),max(x[7] for x in F)))
r=np.array(list(rel.values())); print('relL2 histogram',{t:int((r>t).sum()) for t in (1e-6,1e-5,1e-4,1e-3,1e-2,1e-1)}); print('positions with no window difference anywhere',len(clean),'max relL2',max(clean or [0]))
for n in ('code1','prose2','prose1full','code1full'): print(n,'jumps/100: %.1f'%(100*np.mean([v>1e-3 for (m,_),v in rel.items() if m==n])))
