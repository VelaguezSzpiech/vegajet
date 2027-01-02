#!/usr/bin/env python3
"""One row at 1,200: weight bytes read per card and step from the file header and the real placement, at 842 GB/s.
'chain' = sum over blocks of the busiest card (blocks depend on each other, so they can not overlap). 'even' = every block over three cards."""
import sys,re,collections; sys.path.insert(0,'/srv/dev/projects/irongate'); import gguf
from pathlib import Path
T,_=gguf.read(Path('/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s'))
H=(3/8,2/8,3/8); E=(1/3,)*3; C0=(1,0,0); C1=(0,1,0)
RULE=[(r'attn_q_b\.weight',None),(r'_exps\.','experts'),(r'^blk.*indexer|compressor','index + compressor'),(r'attn_output_[ab]','o_a + o_b'),(r'shexp','shared expert'),(r'^output\.weight','output head'),
 (r'attn_q_a\.|attn_kv\.','q_a + KV'),(r'hc_','stream mix'),(r'gate_inp','router'),(r'engram','engram')]
SPLIT={'q_b':H,'o_a + o_b':H,'shared expert':E,'experts':E,'output head':E,'engram':E,'q_a + KV':C0,'stream mix':C0,'router':C1,'index + compressor':C0}
B=collections.defaultdict(float); W=collections.defaultdict(float)
for n,s,f,b in T:
    if 'token_embd' in n: continue
    k=next((k or 'q_b' for r,k in RULE if re.search(r,n) and not(k is None and 'indexer' in n)),None)
    if not k: continue
    part=6/384 if k=='experts' else 1; w=1
    for d in s: w*=d
    B[k]+=b*part; W[k]+=w*part
B['attention keys, streams']=3*8.6e6+13e6; SPLIT['attention keys, streams']=None
rate=842e3; tot=[0,0,0]; ch=ev=0
print(f'{"block":26s} {"card 0":>8s} {"card 1":>8s} {"card 2":>8s} MB | busiest card us | even us | M weights')
for k,b in sorted(B.items(),key=lambda x:-x[1]):
    c=[b*x for x in SPLIT[k]] if SPLIT[k] else [21.6e6,8.6e6,8.6e6]
    for i in range(3): tot[i]+=c[i]
    m=max(c)/1e6/rate*1e6; e=b/3e6/rate*1e6; ch+=m; ev+=e
    print(f'{k:26s} {c[0]/1e6:8.1f} {c[1]/1e6:8.1f} {c[2]/1e6:8.1f}    | {m:8.0f} | {e:8.0f} | {W[k]/1e6:8.0f}')
print('sum MB',[round(x/1e6) for x in tot],'each card alone us',[round(x/rate) for x in tot],f'| chain {ch:.0f} us | even {ev:.0f} us | weights {sum(W.values())/1e6:.0f} M')
