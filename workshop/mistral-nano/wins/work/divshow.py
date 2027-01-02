# true logit gap (fp32 head) between the tokens two builds chose, from their final hidden states
import sys,os,json,glob,numpy as np
sys.path.insert(0,'../src/tools/m5n')
from m5n_gguf import GGUF
g=GGUF(glob.glob('/srv/ai/models/mistral/nemochonk-nano-95b-q8-mxfp4/*.gguf')[0])
for k,pair in (('prose',(49338,1044)),('code',(8318,24603))):
    W=np.stack([np.asarray(g.read('output.weight',t,1),np.float32).reshape(-1) for t in pair])
    for v in sys.argv[1:]:
        f=f'div_{k}_{v}/final.npy'
        if os.path.exists(f):
            h=np.load(f)[-1]; l=W@h; print(k,v,'logits',l.round(3),'gap %.3f'%(l[0]-l[1]))
