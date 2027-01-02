import sys,json,hashlib
from pathlib import Path
R='/srv/dev/projects/ds41-iq1m';sys.path[:0]=[R,R+'/gate',R+'/gate/math_engine']
import merge_gate as g
from engine import lessons
from sim_version import old_simulator
d=R+'/clprefill/work/stg/proofs/iq-tile-engram-own';p=json.load(open(d+'/proof.json'));p['_dir']=d;p['_sha']=hashlib.sha256(open(d+'/proof.json','rb').read()).hexdigest()
print(g.check(p,True));print(lessons.check(p,R));print(old_simulator(p,'iq-tile-engram-own',Path(R),'clprefill'));print(lessons.credit(p,slug='iq-tile-engram-own',root=R))
