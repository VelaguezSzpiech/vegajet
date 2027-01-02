"""placeb.py : RAM experts of p12k (one row, recorded routes): which, how often again, and what other resident sets would bring. SIMULATED, LRU 236 slots, same number of experts per layer."""
import sys,os,io,contextlib,collections,re
os.chdir('/srv/dev/projects/ds41-iq1m/clrace3/work'); s=open('place_p12k.py').read(); sys.argv=['x']; exec(s[:s.index("L_=[n for n")])
def trace(h,slots=236):
    c=collections.OrderedDict(); M=[]
    for i,v in enumerate((read,wr)):
        for p in range(len(v)):
            for L in range(40):
                for e in v[p,L]:
                    if h[L,e]: continue
                    k=(L,int(e))
                    if k in c: c.move_to_end(k); continue
                    if i: M.append(k)
                    c[k]=1
                    if len(c)>slots: c.popitem(False)
    return M
M=trace(H); C=collections.Counter(M); seen={(L,int(e)) for p in range(len(read)) for L in range(40) for e in read[p,L]}; n=len(wr)
print(f'misses {len(M)} in {n} words = {len(M)/n:.2f}; different experts {len(C)}; experts missed once {sum(v==1 for v in C.values())}, twice {sum(v==2 for v in C.values())}, more {sum(v>2 for v in C.values())}, most {max(C.values())}')
first=sum(1 for k in C if k not in seen); print(f'first use since word 12,288: {first} = {first/n:.2f} per word (no cache can save these); fetched again after being pushed out: {len(M)-first} = {(len(M)-first)/n:.2f} per word')
top=[v for _,v in C.most_common()]; print('share of the misses by the 50 / 100 / 200 most missed experts',[round(sum(top[:k])/len(M),2) for k in(50,100,200)]); lay=collections.Counter(L for L,_ in M); print('layers with most misses',lay.most_common(6),'fewest',lay.most_common()[-4:])
def best(v):
    c=np.zeros((40,384))
    for p in range(len(v)):
        for L in range(40): c[L,v[p,L]]+=1
    h=np.zeros_like(H)
    for L in range(40):
        o=np.lexsort((-H[L].astype(int),-c[L])); h[L,o[:int(H[L].sum())]]=True
    return h
a=len(trace(best(wr)))/n; b=len(trace(best(np.concatenate([read,wr]))))/n; print(f'resident set chosen with the answer itself (cannot be reached, bound): {a:.2f}; fitted on read and written words {b:.2f}; fitted on the 192 words read before only: {len(trace(best(read)))/n:.2f}')
