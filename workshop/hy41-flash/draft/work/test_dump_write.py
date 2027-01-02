import sys, os, struct, numpy as np
sys.path.insert(0, '/srv/dev/projects/hy41-flash/draft/src/tools')
import hy41_draft_diag as DG, hy41_dfly_ref as R
case='/srv/dev-bulk/builds/hy41/draft/cases/short.dfin'
pos,bonus,head,rope,pools,cache=DG.load_dfin(case); hist=DG.hist_halves(cache,pos)
t32,h32=DG.run(np.float32, DG.W32(), DG.T32(), pos, bonus, head, hist)
R.F=np.float32
W=DG.W32(); T=DG.T32()
toks,conf,lows,logits=R.correct(W,T,h32,bonus)
M=7; D=3072; KV=576; POOL=4; first=pos//POOL; last=(pos+M-1)//POOL; npools=last-first+1
hd=h32.astype(np.float32)
picked=np.asarray(toks,np.uint32); conf=np.asarray(conf,np.float32)
os.makedirs('/srv/dev-bulk/builds/hy41/draft/fakedump', exist_ok=True)
with open('/srv/dev-bulk/builds/hy41/draft/fakedump/c0_a0.bin','wb') as f:
    f.write(b'DFDMP1\0\0'); f.write(struct.pack('<7I',0,0,pos,M,5,first,npools))
    f.write(picked.tobytes()); f.write(conf.tobytes()); f.write(hd.tobytes())
    for il in range(5):
        tiles=np.zeros((npools,KV,POOL),np.uint16)
        for s in range(M):
            p=pos+s; row=t32[il]['own_h'][s].astype(np.float16)
            u=row.view(np.uint16)
            inter=np.empty(KV,np.uint16); inter[:512]=u[:512]; inter[512::2]=u[512:544]; inter[513::2]=u[544:576]
            tiles[p//POOL-first,:,p%POOL]=inter
        f.write(tiles.tobytes())
print('wrote fake dump tokens', toks, 'conf', conf)
