# lists_cmp.py SET...   every launch hash of before against after, in order, for the three cards; and the comparison must see one changed launch and two swapped ones
import sys,numpy as np
L='/srv/dev-bulk/builds/hy41/prefill/lists/'; bad=0
for s in sys.argv[1:]:
    for c in range(3):
        a,b=(np.fromfile(f'{L}{w}/{s}.{c}','<u8') for w in ('before','after')); same=len(a)>1000 and len(a)==len(b) and bool((a==b).all())
        x=b.copy(); x[len(x)//2]^=np.uint64(1); y=b.copy(); i=next(i for i in range(len(y)//3,len(y)) if y[i]!=y[i+1]); y[[i,i+1]]=y[[i+1,i]]; seen=not (a==x).all() and not (a==y).all() if same else True
        bad+=not(same and seen); print(s,'card',c,len(a),len(b),'launches',len(set(a.tolist())),'different kinds:','EQUAL' if same else 'DIFFER, first at %s'%(np.nonzero(a[:min(len(a),len(b))]!=b[:min(len(a),len(b))])[0][:3]),'| planted change and swap seen' if seen else '| PLANT NOT SEEN')
print('LISTS','DIFFER' if bad else 'EQUAL to 1e9e7784')
