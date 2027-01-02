"""tiles.py LAYER...   does a token's expert result depend on the size of its tile, its slot or the tokens beside it? Machine code of the release modules (engine_v20), real weights of 3 experts, up (gate and up) and down.
The same 8 tokens as one tile of 8, as 8 in reverse order, as 2 x 4, 4 x 2, 8 x 1, and token 0..4 in a tile of 8 with 3 empty slots. Control: a tile of 4 with one bit of one x changed must differ in that token only."""
import sys,struct,json,os; LS=[int(a) for a in sys.argv[1:]]; os.environ['N']='64'; sys.argv=['g.py']; sys.path[:0]=['/srv/dev/projects/hy41-flash/split/work/prefill128','/srv/dev/projects/hy41-flash/decode3/work/experts64']; from g import *
from data import gf,uf,df,BY
M='/srv/dev-bulk/builds/hy41/prefill/engine_v20/mod/'; EX=isa.Code(M+'vj_hy41_prefill_expert.hsaco'); WI=isa.Code(M+'vj_hy41_prefill_wide.hsaco'); g=open(G,'rb'); bad=cases=0; E=[7,200,481]
X=np.array([0,-0.,1e-45,-1e-42,1e-7,-1e-7,3,-4],'f4')   # no huge values: they swamp the sums and hide a different order (first form of this test)
def weights(l,n,F,down):
    _,sh,t,off=T[f'blk.{l}.{n}.weight']; rb=6*BY[F]; out=[]
    for e in E: g.seek(base+off+e*1536*rb); b=np.frombuffer(g.read(1536*rb if down else 512*rb),'u1'); out.append(b.reshape(1536,rb)[:,:rb//3] if down else b.reshape(512,rb))
    return np.ascontiguousarray(np.stack(out)).ravel(),out[0].size
def run(l,down,same,F,wg,wu,st,x,Tn,order):      # x [expert][token][cols]; order: lists of tokens (None = empty) of a tile
    ti=[(e,o) for e in range(3) for o in order]; cols=x.shape[2]; rows=1536 if down else 512; n=len(ti); xx=np.zeros((n,cols,Tn),'f4')
    for i,(e,o) in enumerate(ti):
        for s,t in enumerate(o):
            if t is not None: xx[i,:,s]=x[e,t]
    y=np.full((n*rows*Tn),np.nan,'f4'); y2=y.copy(); tab=np.fromfile(F+'.tab','u1'); task=np.array([e for e,_ in ti],'<u4'); per=6 if down else 4 if same else 2
    ka=struct.pack('<8Q4I',0x100000000,0x140000000 if same and not down else 0,0x180000000,0x190000000,0x1c0000000,0x1f0000000,0x1d0000000,0,st,st,n,min(360 if down else 240,n*per)); wide=F!='iq4xs'
    card.launch(WI if wide else EX,f'vj_hy41_pre_{"down" if down else "up"}_{F}_{"v9" if wide else "v7"}_t{Tn}',ka,(n*per*256,1,1),(256,1,1),[(0x100000000,wg)]+([(0x140000000,wu)] if same and not down else [])+[(0x180000000,task.view('u1').copy()),(0x190000000,xx.view('u1').ravel()),(0x1f0000000,tab.copy()),(0x1c0000000,y.view('u1')),(0x1d0000000,y2.view('u1'))],dry=False,threads=2,par=PAR)
    r={}
    for q,yy in enumerate((y,y2)[:2 if same and not down else 1]):
        a=yy.reshape((n,Tn,rows) if down else (n,rows,Tn)); a=a if down else a.transpose(0,2,1)
        for i,(e,o) in enumerate(ti):
            for s,t in enumerate(o):
                if t is not None: r[q,e,t]=a[i,s].view('u4').copy()
    return r
for l in LS:
    J=[('up',gf(l),'ffn_gate_exps',gf(l)==uf(l))]+([] if gf(l)==uf(l) else [('up',uf(l),'ffn_up_exps',False)])+[('down',df(l),'ffn_down_exps',False)]
    for d,F,n,same in J:
        down=d=='down'; w,st=weights(l,n,F,down); w2=weights(l,'ffn_up_exps',F,False)[0] if same else None; r=np.random.default_rng(l); C=512 if down else 1536; x=r.normal(0,.5,(3,8,C)).astype('f4'); x=np.where(r.random(x.shape)<.003,X[r.integers(0,8,x.shape)],x).astype('f4')
        a=run(l,down,same,F,w,w2,st,x,2,[[0,1],[2,3],[4,5],[6,7]]); fin=np.mean([np.isfinite(v.view('f4')).mean() for v in a.values()])
        for nm,Tn,o in (('8 reversed',8,[list(range(7,-1,-1))]),('5 of 8',8,[[0,1,2,3,4,None,None,None]]),('2 x 4',4,[[0,1,2,3],[4,5,6,7]]),('4 x 2',2,[[0,1],[2,3],[4,5],[6,7]]),('8 x 1',1,[[t] for t in range(8)])):
            b=run(l,down,same,F,w,w2,st,x,Tn,o); df_=sum(int((a[k]!=b[k]).sum()) for k in b); tot=sum(v.size for v in b.values()); bad+=df_>0 or not b; cases+=1; print(f'layer {l} {d} {F:7} tiles of 2 against {nm:10}: {df_} of {tot} values differ, finite {fin:.3f}',flush=True)
        z=x.copy(); z[1,2,5]+=1; b=run(l,down,same,F,w,w2,st,z,4,[[0,1,2,3],[4,5,6,7]]); D={k[1:] for k in b if (a[k]!=b[k]).any()}; print('   control, one x changed from',x[1,2,5],'differs only in',D,'in',sum(int((a[k]!=b[k]).sum()) for k in b),'values'); bad+=D!={(1,2)}
print('CASES',cases,'PASS tiles' if not bad else f'FAIL tiles {bad}')
