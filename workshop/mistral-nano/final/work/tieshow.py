# exact logits of the last position from the dumped final hidden states, for the two tokens the builds chose
import sys,json,glob,os,numpy as np
sys.path.insert(0,'/srv/dev-bulk/builds/m5n/final/src/tools/m5n')
from m5n_gguf import GGUF
g=GGUF(glob.glob('/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf')[0]); W={}
def row(t):
    if t not in W: W[t]=np.asarray(g.read('output.weight',t,1),np.float32).reshape(-1)
    return W[t]
sys.path.insert(0,'/srv/dev-bulk/builds/m5n/final/src/tools/m5n'); import m5n_tok
T=m5n_tok.Tekken('/srv/dev-bulk/builds/m5n/engine/work/tekken.json'); H={}
for i,a,b in json.load(open('tie.meta')):
    f=f'tie/{i}/final.npy'
    if not os.path.exists(f): print(i,'no dump'); continue
    h=np.load(f)[-1]; H[i]=h; la,lb=float(row(a)@h),float(row(b)@h); n,c=i.rsplit('_c',1); r=H.get(n+'_c1')
    print(f"{n:16s} chunk {c:2s} {T.decode([a])!r:>14} {la:8.3f}  {T.decode([b])!r:>14} {lb:8.3f}  gap {la-lb:+.3f}  cosine to chunk 1 {float(h@r/np.linalg.norm(h)/np.linalg.norm(r)):.5f}")
