# T3 vs T4 microprobe accounting. This is NOT a step trace.
import re
from pathlib import Path

def parse(path,old=False):
    arms={}
    r=64 if old else None
    times={}
    for line in Path(path).read_text().splitlines():
        if line.startswith('Product group:'):r=int(line.split()[2])
        x=re.search(r'^MEASURED (\w+) +groups +\d+ +[.\d]+ MiB +([.\d]+) us +([.\d]+) GB/s +relL2 (\S+)',line)
        if x:
            assert r and float(x[4])<=1.e-6
            arms.setdefault(r,{})[x[1]]=float(x[2])
        x=re.search(r'MEASURED attn M=7 positions=(\d+) heads=11: append ([.\d]+) us, attention ([.\d]+) us, relL2 (\S+)',line)
        if x:
            assert float(x[4])<=1.e-6
            times[int(x[1])]=(float(x[2]),float(x[3]))
    assert sorted(arms)==([64] if old else [8,16]) and sorted(times)==[263,2048]
    return arms,times

old,t0=parse('cards/mm3-attn1.log',True)
new,t1=parse('cards/mm4-attn2.log')
for width,arm in {**old,**new}.items():
    assert set(arm)==set('qakv qb kb vb gate o mlp_in mlp_down eh logits'.split())
    timed=t0 if width==64 else t1
    micro=5*sum(t for k,t in arm.items() if k not in ('eh','logits'))+arm['eh']+arm['logits']
    print('DERIVED R',width,'all products',round(micro,1),'us; T4 forecast',('refuted' if micro>2631 else 'met') if width!=64 else 'baseline')
    # q_b measured at 32 heads not 11, eh measured at M=7 not 1, logits tiled.
    # Drop standalone k_b and v_b because the attention path already includes both.
    body=5*sum(arm[k] for k in ('qakv','qb','gate','o','mlp_in','mlp_down'))
    for p,(append,attention) in timed.items():
        print('DERIVED positions',p,'5 layers products + attention',round(body+5*(append+attention),1),'us, excluding fusion, head, correction, norms, activations and exchange')
for name,base in old[64].items():
    width=min(new,key=lambda r:new[r][name]); t=new[width][name]
    print('DERIVED',name,'R',width,'delta us',round((base-t)*(1 if name in ('eh','logits') else 5),1))
