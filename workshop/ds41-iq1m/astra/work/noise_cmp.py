import torch
from pathlib import Path
R=Path('oracle'); N=Path('../../main/work/t1/noise'); card=Path('../../main/work/t1/real1'); L=lambda d,l: torch.load(d/f'l{l:02}.pt',map_location='cpu',weights_only=True)
rel=lambda a,b:((a-b).norm(dim=1)/b.norm(dim=1))
f=torch.frombuffer(bytearray((card/'ffn.f32').read_bytes()),dtype=torch.float32).view(8,40,5120); g=torch.frombuffer(bytearray((card/'logits.f32').read_bytes()),dtype=torch.float32).view(8,-1)
runs=[N/f's{i}' for i in range(4) if (N/f's{i}'/'l40.pt').exists()]
print('layer card |',[r.name for r in runs])
for l in (0,4,7,8,10,14,19,20,25,30,35,39):
    x=L(R,l)['x']; print(l,'%.1e'%rel(f[:,l],x).max(),'|',' '.join('%.1e'%rel(L(r,l)['x'],x).max() for r in runs))
c=L(R,40)['logits'].double(); top=c.softmax(1).topk(2,1).values
print('reference top1 top2 prob',[(round(a,3),round(b,3)) for a,b in top.tolist()])
def show(n,v): v=v.double(); print(n,v.argmax(1).tolist(),'KLD',['%.4f'%k for k in (c.softmax(1)*(c.log_softmax(1)-v.log_softmax(1))).sum(1).tolist()])
show('ref ',c); show('card',g); [show(r.name,L(r,40)['logits']) for r in runs]
