import torch
from pathlib import Path
ref=Path('oracle'); card=Path('../../main/work/t1/real1')
ffn=torch.frombuffer(bytearray((card/'ffn.f32').read_bytes()),dtype=torch.float32).view(8,40,5120)
for l in list(range(0,16))+[20,30,39]:
    x=torch.load(ref/f'l{l:02}.pt',map_location='cpu',weights_only=True)['x'][:8]
    print(l,' '.join('%.1e'%v for v in ((ffn[:,l]-x).norm(dim=1)/x.norm(dim=1)).tolist()))
