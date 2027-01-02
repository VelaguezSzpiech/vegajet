from pathlib import Path
import torch
from ram_t1_local import verify,Weights
p=Path('local20');p.mkdir(exist_ok=True)
s=[torch.load(f'real20/base/l{l:02}.pt',weights_only=True) for l in range(40)]
(p/'ids').write_text(' '.join(map(str,s[0]['identity'][0])))
(p/'trace').write_text(''.join(f'{t} {l} '+ ' '.join(map(str,v['ids'][t].tolist()))+'\n' for t in range(8) for l,v in enumerate(s)))
x=torch.stack([v['x'] for v in s],dim=1); y=torch.stack([v['y'] for v in s],dim=1)
x.numpy().tofile(p/'ffn.f32');y.numpy().tofile(p/'delta.f32')
w=Weights(next(Path('/srv/ai/work').glob('*iq1m')),Path('decode.so'))
verify(w,p,0,1)
y[4,0]*=1.1;y.numpy().tofile(p/'delta.f32')
try:
 verify(w,p,0,1)
 raise AssertionError('false pass')
except ValueError as e:
 assert 'tolerance' in str(e);print('PASS bad FFN rejected')
