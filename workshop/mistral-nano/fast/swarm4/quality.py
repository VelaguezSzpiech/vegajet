from pathlib import Path
import numpy as np,sys,json
from functools import lru_cache
sys.path.insert(0,'/srv/dev/projects/m5n-fast/tools/m5n')
from teacher_gate import trace,compare
w=Path(__file__).absolute().parent
r=w.parent.parent/'release/work'
out=Path('/srv/ai/work/nano-fast/swarm4/run1')
ref=trace(r/'ten100.xSt4H2/stock.f32')
truth=np.fromfile(w/'batch/truth.i32','<i4')
assert len(truth)==640
def equal(a,b):
 x,ix=trace(a)
 y,iy=trace(b)
 return all(np.array_equal(x[ix[i:i+8]].view('u4'),y[iy[i:i+8]].view('u4')) for i in range(0,len(ix),8))
def analyze(partial=False):
 q={}
 for a in ['base','turbo0','q8','turbo','max']:
  canonical=out/(a+'W1.f32')
  if partial and (not canonical.is_file() or canonical.stat().st_size!=671093760): continue
  current=trace(canonical)
  hits,kl,pk,err=compare(ref,current,truth)
  v=q[a]=dict(hits=hits,kl=kl,peak=pk,max_abs=err)
  if a in ('base','turbo0'):
   v['reproduces']=equal(canonical,r/('goal130/sparse7/teacher%d.f32'%(1 if a=='base' else 3)))
  else:
   v['widths']={}
   for m in (2,3):
    p=out/(a+'W%d.f32'%m)
    if partial and (not p.exists() or p.stat().st_size!=671093760):continue
    match=equal(canonical,p)
    v['widths'][m*10]=[match]+([hits,kl,pk,err]if match else list(compare(ref,trace(p),truth)))
  print(a,v,flush=True)
 if not partial:(w/'quality.json').write_text(json.dumps(q,indent=2,allow_nan=False))
 return q
if __name__=='__main__':analyze('--partial'in sys.argv)
