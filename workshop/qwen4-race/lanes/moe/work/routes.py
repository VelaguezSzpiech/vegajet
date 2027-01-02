import sys, json, mmap, pathlib, os
os.environ['OPENBLAS_NUM_THREADS']=os.environ['OMP_NUM_THREADS']='1'
base=pathlib.Path('/srv/dev/projects/qwen4-race')
sys.path.insert(0,str(base/'claude/src/tools/qwen4'))
import q4_source as S, q4_ref as R, numpy as np
m=pathlib.Path('/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL-ablit')
w=S.Gguf(next(m.glob('*.gguf')),next(m.glob('*.gguf_file')))
c=R.Cfg(json.load(open(base/'claude/work/meta/config.json')))
v={s:i for i,s in enumerate(w.f.kv['tokenizer.ggml.tokens'])}
s='The following code implements a simple example of a function that takes a list of numbers and returns the sum of all the even numbers in the list. First, we need to create a variable to store the result. Then we can loop through each number and check whether it is divisible by two. If so, we add it to the result.'
ids=[]
import re
for x in re.findall(r' ?[a-zA-Z]+|[.,]',s):
 x=x.replace(' ','Ġ')
 while x:
  n=max(j for j in range(1,len(x)+1) if x[:j] in v);ids.append(v[x[:n]]);x=x[n:]
assert len(ids)>=64
class Run(R.Model):
 def ffn(self,p,x,key):
  logits=x@w.get(p+'gate.weight').T
  picks=np.argsort(-logits,axis=1,kind='stable')[:,:8]
  prob=R.softmax(np.take_along_axis(logits,picks,1))
  assert np.isfinite(prob).all()
  print(key,len(np.unique(picks)),flush=True)
  picks.astype('uint8').tofile(idx); prob.astype('float32').tofile(weights)
  if key==39: raise SystemExit
  y=super().ffn(p,x,key)
  assert (self.unions[key]==picks).all()
  w.cache.clear();w.f.map._mmap.madvise(mmap.MADV_DONTNEED)
  return y
with open('idx','wb') as idx,open('weights','wb') as weights:
 Run(c,w).forward(ids[:64],R.State(c))
