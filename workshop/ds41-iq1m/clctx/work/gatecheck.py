# gatecheck.py SLUG: the gate's own checks on a proof, without queueing
import sys,json,hashlib
from pathlib import Path
G=Path('/srv/dev/projects/ds41-iq1m'); sys.path[:0]=[str(G),str(G/'gate'),str(G/'gate/math_engine')]
import os; os.chdir(G)
import merge_gate as g
from engine import lessons
d=G/'clctx/src/proofs'/sys.argv[1]; p=json.loads((d/'proof.json').read_text()); p['_dir']=str(d); p['_sha']=hashlib.sha256((d/'proof.json').read_bytes()).hexdigest()
print('errors:',g.check(p,True)+lessons.check(p,G)); us,why=lessons.credit(p,slug=sys.argv[1],root=G); print(round(us),*why,sep='\n  ')
