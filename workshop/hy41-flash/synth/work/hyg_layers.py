"""hyg_layers.py: record names of a .hyg file, or per layer comparison.  hyg_layers.py names FILE | first POS BASE NUDGE NEW [REF] | flips BASE NUDGE NEW [REF]"""
import sys, os, struct, numpy as np
def recs(path, want=None, heads=False):
    with open(path,'rb') as f:
        assert f.read(4)==b'HYG1'
        while f.read(4)==b'REC1':
            n=f.read(struct.unpack('<I',f.read(4))[0]).decode(); l,p,k,nd=struct.unpack('<iiII',f.read(16)); s=struct.unpack(f'<{nd}Q',f.read(8*nd)); c=int(np.prod(s))
            if want and not want(n,l,p): 
                f.seek(4*c,1)
                if heads: yield n,l,p,k,s,None
            else: yield n,l,p,k,s,np.frombuffer(f.read(4*c),'<f4' if k==0 else '<i4')
if __name__=='__main__' and sys.argv[1]=='names':
    d={}
    for n,l,p,k,s,_ in recs(sys.argv[2],lambda *a:False,True): e=d.setdefault((n,k,s),[set(),set()]); e[0].add(l); e[1].add(p)
    for (n,k,s),(L,P) in d.items(): print(n,'int' if k else 'f32',s,'layers',len(L),min(L),max(L),'positions',len(P),min(P),max(P))
