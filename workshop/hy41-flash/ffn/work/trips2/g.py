# g.py ANN [GROUP|last|median] FROM TO : lines of a group; summary: first global_load, last load wait, barrier wait, end
import sys
G={}
for l in open(sys.argv[1]):
    a,t=l.rstrip('\n').split('\t'); g,ad,s,n=a.split()[:4]; G.setdefault(int(g),[]).append((int(s)/1725,int(n)/1725,t))
E=sorted(G,key=lambda g:G[g][-1][1]); w=sys.argv[2]; g=E[-1] if w=='last' else E[len(E)//2] if w=='median' else int(w)
r=G[g]; fl=next(i for i,x in enumerate(r) if x[2].startswith('global_load')); b=max(i for i,x in enumerate(r) if x[2]=='s_barrier'or 's_barrier' in x[2]) if any('s_barrier' in x[2] for x in r) else -1
print('group',g,'n',len(r),'start %.2f first load %.2f barrier %.2f end %.2f'%(r[0][0],r[fl][0],r[b][0],r[-1][1]), 'ends',['%.1f'%G[E[int(q*(len(E)-1))]][-1][1] for q in (0,.1,.25,.5,.75,.9,1)])
f,t=float(sys.argv[3]),float(sys.argv[4])
for s,n,x in r:
    if f<=s<=t: print('%.2f %.2f %s'%(s,n,x[:88]))
