import os,sys,pathlib
sys.path.insert(0,os.environ['P']+'/tools/m5n')
import numpy as np
from teacher_gate import trace,compare
b=pathlib.Path('bench')
ref=trace(b/'249984-diff-scalar-w1.f32',4)
truth=np.argmax(ref[0],axis=1)[ref[1]].astype('<i4')
for name in sys.argv[1:]:
 p=b/f'249984-jointPathC-{name}.f32'
 scores=trace(p,4)
 print(name,compare(ref,scores,truth),flush=True)
