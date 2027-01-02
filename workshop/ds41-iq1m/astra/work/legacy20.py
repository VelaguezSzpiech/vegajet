from pathlib import Path
import torch
from ram_t1_compare import compare,Weights
p=Path('../../main/work/t1')
controls=[]
for i in [1,2,3]:
 d=Path('legacy20')/str(i);d.mkdir(exist_ok=True,parents=True);controls.append(d)
 for l in range(41):
  f=f'l{l:02}.pt';s=torch.load(p/'noise'/f's{i}'/f,weights_only=True);s['identity']+=('relative-normal-1e-6',i);torch.save(s,d/f)
compare(Path('oracle'),p/'real1',.001,controls,Weights(next(Path('/srv/ai/work').glob('*iq1m')),Path('decode.so')))
