"""Reader of a tile timeline: load(FILE) -> layers{s:{'m':[(phase,us)],'p':[card]->[(name,items_x,items_y,start us,end us)]}}, zero = mark begin."""
import sys
from collections import defaultdict
def load(f):
    P=defaultdict(list);C={};M=defaultdict(list)
    for l in open(f):
        t,s,r,*a=l.split()
        if t=='P' and a[1]!='BARRIER':P[int(s),int(r)].append((a[1].replace('vj_ds41_tile_','').removesuffix('@vram'),int(a[2]),int(a[3]),int(a[7]),int(a[8]),a))
        elif t=='C':C[int(s),int(r)]=tuple(map(int,a))
        elif t=='M':M[int(s)].append((a[0],int(a[1])))
    L={}
    for s,m in sorted(M.items()):
        z=m[0][1];q=[]
        for r in range(3):
            g0,h0,g1,h1=C[s,r];k=(h1-h0)/(g1-g0)
            q.append([(n,x,y,(h0+(a-g0)*k-z)/1e3,(h0+(b-g0)*k-z)/1e3,raw) for n,x,y,a,b,raw in P[s,r]])
        L[s]={'m':[(n,(t-z)/1e3) for n,t in m],'p':q,'abs':z}
    return L
if __name__=='__main__':
    L=load(sys.argv[1]);q=L[int(sys.argv[2])];print(q['m'])
    for r in map(int,sys.argv[3] if len(sys.argv)>3 else '012'):
        print('card',r)
        for n,x,y,s,e,raw in q['p'][r]:print('%-13s %6d x%5d %8.0f %8.0f %6.0f %s'%(n,x,y,s,e,e-s,'%.2f MB %.1f GB/s'%(x*16/1e6,x*16/1e3/max(e-s,.1)) if n=='copy' else ''))
