"""One phase of one layer window on all cards, consecutive equal launches merged: python3 layer_view.py FILE.tsv STEP PHASE"""
import sys
from collections import defaultdict
f,S,ph=sys.argv[1],int(sys.argv[2]),sys.argv[3]
P=defaultdict(list);C={};M=[]
for l in open(f):
    t,s,r,*a=l.split()
    if int(s)!=S: continue
    if t=='P':P[int(r)].append((a[1].replace('vj_ds41_tile_',''),int(a[2]),int(a[3]),int(a[7]),int(a[8])))
    elif t=='C':C[int(r)]=tuple(map(int,a))
    elif t=='M':M.append((a[0],int(a[1])))
i=[n for n,_ in M].index(ph);a,b=M[i][1],M[i+1][1];print('phase %.2f ms'%((b-a)/1e6))
for r in range(3):
    g0,h0,g1,h1=C[r];k=(h1-h0)/(g1-g0);out=[]
    for n,x,y,s,e in P[r]:
        if n=='BARRIER':continue
        s=(h0+(s-g0)*k-a)/1e6;e=(h0+(e-g0)*k-a)/1e6
        if e<0 or s>(b-a)/1e6:continue
        if n=='copy':n='copy%.1fMB'%(x*16/1e6) if x>256 else 'stamp/wait'
        if out and out[-1][0]==n and s-out[-1][2]<.02:out[-1][2]=max(e,out[-1][2]);out[-1][3]+=1
        else:out.append([n,s,e,1])
    print('card',r,' '.join('%s[%.2f-%.2f]%s'%(n,s,e,'x%d'%c if c>1 else '') for n,s,e,c in out))
