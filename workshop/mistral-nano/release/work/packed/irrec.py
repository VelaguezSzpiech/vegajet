"""irrec.py BUILD: add this build's compiler reservations to the private copy (ir/), read from the files themselves.
It only records them; irwaves.py checks that no reservation lowers the number of groups per compute unit."""
import re,json,glob,sys,subprocess,hashlib,collections
sys.path.insert(0,'packed/ir/tools'); import gfx906 as g
P='packed/ir/tools/gfx906_reservations.json'; R=json.load(open(P)); c=collections.Counter()
for f in sorted(glob.glob(sys.argv[1]+'/*.co')):
    dg=hashlib.sha256(open(f,'rb').read()).hexdigest(); R.pop(dg,None)
    while 1:
        json.dump(R,open(P,'w'))
        try: g.snapshot(__import__('pathlib').Path(f)); break
        except Exception as e:
            m=re.match(r'(\w+): COMPUTE_PGM_RSRC1 allocation \[(\d+), (\d+)\] != \[(\d+), (\d+)\]',str(e))
            if not m: print(f,'other:',e); break
            k,av,as_,ev,es=m[1],*map(int,m.groups()[1:])
            wv=lambda v:min(10,256//v); 
            print(f'{k}: vector {av} (used {ev}), scalar {as_} (used {es}), waves {wv(av)}/{wv(ev)}',end='; '); c['costs waves' if wv(av)<wv(ev) or as_>800//min(wv(av),7) else 'free']+=1
            R.setdefault(dg,{})[k]=[av,as_]
print(); print(dict(c))
