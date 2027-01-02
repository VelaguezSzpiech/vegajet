# one.py FMT...  one-row tile kernel (downsl) on the first recorded row: counters
import sys; from fix import *
_t=open(B+'split9/wk/tools/hy41_down_sl_sim.py').read(); _g=dict(np=np,BB={23:136,21:110,18:98,22:82,16:66}); exec(_t[_t.index('def perm_sg32'):_t.index('    return d\n')+13],_g); PACK=_g['pack_gu_row64_tile']
def tiles(raw,n,fmt):                       # numpy form of pack_down_sl_expert
    pack_gu_row64_tile=PACK
    bb=BB[fmt]; r=raw.reshape(n,1536,2,bb); o=np.zeros((n,2,24,64*bb),'u1')
    for e in range(n):
        for b in range(2):
            for t in range(24):
                p=r[e,t*64:t*64+64,b]; d=pack_gu_row64_tile(p,fmt)
                if fmt==23:
                    q=p[:,8:136].reshape(64,8,16); s=np.zeros((64,8,16),'u1')
                    for j in range(16):
                        a,c=q[:,:,2*(j&7)],q[:,:,2*(j&7)+1]; h=4 if j&8 else 0; s[:,:,j]=(a>>h&15)|(c>>h&15)<<4
                    d[512:]=s.reshape(64,8,4,4).transpose(1,2,0,3).ravel()
                o[e,b,t]=d
    return o.reshape(n,-1)
def qa(x,up):                               # x u32[P][32][16] -> P x 4 x 576 bytes
    n=x.shape[0]; q=np.zeros((n,4,144),'u4'); z=np.ascontiguousarray(x).view('u4').reshape(n,4,8,16)
    q[:,:,:64]=z[:,:,:,:8].reshape(n,4,64); q[:,:,64:128]=z[:,:,:,8:].reshape(n,4,64)
    q[:,:,128:136]=np.where(up,np.float32(2.**-16),np.float32(1)).astype('f4').view('u4').reshape(n,4,8); return q
if __name__=='__main__':
    for f in map(int,sys.argv[1:]):
        d=load(f); n=len(d['ex']); t=tiles(d['raw'],n,f); A=[(1<<40)+i*(1<<30) for i in range(8)]
        idx=np.searchsorted(d['ex'],d['ids'][0]).astype('u4'); q=qa(d['x'][:16],d['up'][:16]); y=np.zeros(1536,'f4')
        c=isa.Code(B+f'draft2/eng28/mod/vj_hy41_down_sl_{f}.hsaco')
        r=v2.launch(c,f'vj_hy41_down_sl_{f}',struct.pack('<7Q2I',*A[:7],t.shape[1],0x534c3634),(768*128,1,1),(128,1,1),
          [(A[0],t.ravel()),(A[1],idx.view('u1')),(A[3],q.view('u1').ravel()),(A[4],np.zeros(196608,'u1')),(A[5],np.zeros(1536,'u1')),(A[6],y.view('u1'))],dry=False,threads=1)
        ref=old(f,2,d)[1][0]; print('bits equal to row 0 of the k-row kernel',(ref==y.view('u4')).all()); show(f'{f} one row',r)
