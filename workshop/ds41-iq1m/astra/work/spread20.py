from pathlib import Path
import torch
p=Path('../../main/work/t1')
d=[Path('oracle')]+[p/'noise'/f's{i}' for i in [1,2,3]]
cv=torch.from_file(str(p/'real1/ffn.f32'),size=8*40*5120).view(8,40,5120)
for i in range(41):
 s=[torch.load(f/f'l{i:02}.pt',weights_only=True) for f in d]; k='x' if i<40 else 'logits'; h=torch.stack([x[k] for x in s]); v=cv[:,i] if i<40 else torch.from_file(str(p/'real1/logits.f32'),size=8*129280).view(8,-1)
 err=lambda a:(a-h[0]).norm(dim=-1)/h[0].norm(dim=-1)
 ne=err(h).amax(0); g=err(v)
 print(i,'noise %.6g actual %.6g outside %d'%(ne.max(),g.max(),(g>ne.clamp(min=.001)).sum()),'noise routes',max(int((x['ids'].sort().values!=s[0]['ids'].sort().values).any(1).sum()) for x in s) if i<40 else '-')
PY