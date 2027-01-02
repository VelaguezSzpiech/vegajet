# (a) scale codes with row + column-group base; (b) entropy of the expert fields; (c) experts: duplicate / zero blocks
import gg,numpy as np
def H(x,n): c=np.bincount(x.ravel().astype(np.int64),minlength=n);p=c[c>0]/c.sum();return -(p*np.log2(p)).sum()
def code(s): # rank of the bf16 maximum behind an fp16 scale: monotone, so nearest rank of s*127 in bf16
    v=(s.view(np.float16).astype(np.float32)*np.float32(127));b=v.view(np.uint32)
    return ((b+0x8000)>>16).astype(np.int32)
def back(c): return ((c.astype(np.uint32)<<16).view(np.float32)/np.float32(127)).astype(np.float16).view(np.uint16)
print('tensor | codec exact | 8-bit code ok per record: base per record | base row + base record | 2-level: exceptions per scale at base row')
for c in ('attn_gate','attn_output','attn_q_b','ffn_routed_down','ffn_down_shexp','ffn_up_shexp'):
  for l in (2,18,41):
    n='blk.%d.%s.weight'%(l,c);R=int(np.prod(gg.T[n][0][1:]));nr=min(R//64*64,1024);s,_=gg.q8(n,(R-nr)//2//64*64,nr)
    b=code(s);ex=(back(b)==s).mean()
    t=b[:, :b.shape[1]//2*2].reshape(nr//64,64,-1,2)
    r0=(np.ptp(t,axis=(1,3))<256).mean()
    rm=np.median(t,axis=(2,3),keepdims=True).astype(int);r1=(np.ptp(t-rm,axis=(1,3))<256).mean()
    e=((b-np.median(b,1,keepdims=True)+128)//256!=0).mean()
    print('%-28s %.6f | %.3f | %.3f | %.4f'%(n,ex,r0,r1,e),flush=True)
for n in ('blk.3.ffn_gate_exps.weight','blk.10.ffn_up_exps.weight','blk.17.ffn_gate_exps.weight','blk.24.ffn_up_exps.weight','blk.35.ffn_gate_exps.weight','blk.35.ffn_down_exps.weight'):
    ty=gg.T[n][1];bs={'IQ2_XXS':66,'IQ2_S':82,'IQ3_XXS':98,'IQ3_S':110,'IQ4_XS':136}[ty]
    b=np.concatenate([gg.rows(n,r,512).reshape(-1,bs) for r in range(1000,700000,70000)]);N=len(b);o=[]
    if ty=='IQ2_XXS':
        q=b[:,2:].reshape(N,8,8);w=q.copy().view(np.uint32)
        o+=['grid idx H %.2f/8'%H(q[:,:,:4],256),'scale H %.2f/4'%H(w[:,:,1]>>28,16),'signs H %.2f/7'%H(w[:,:,1]&127,128)];d=b[:,:2]
    elif ty=='IQ2_S': o+=['qs H %.2f/8'%H(b[:,2:34],256),'qh H %.2f/2'%np.mean([H((b[:,66:74]>>(2*i))&3,4) for i in range(4)]),'signs %.2f/8'%H(b[:,34:66],256),'scales %.2f/4'%H(b[:,74:82]&15,16)];d=b[:,:2]
    elif ty=='IQ3_XXS': w=b[:,66:].copy().view(np.uint32);o+=['grid %.2f/8'%H(b[:,2:66],256),'scale %.2f/4'%H(w>>28,16)];d=b[:,:2]
    elif ty=='IQ3_S': o+=['qs %.2f/8'%H(b[:,2:66],256),'signs %.2f/8'%H(b[:,74:106],256),'scales %.2f/4'%H(b[:,106:110]&15,16)];d=b[:,:2]
    else: o+=['nibble H %.3f/4'%H(b[:,8:]&15,16),'scale lo %.2f/4'%H(b[:,4:8]&15,16)];d=b[:,:2]
    u=len(np.unique(b[:200000,8:40],axis=0));dd=d.copy().view(np.uint16)
    print(n,ty,'blocks',N,'d distinct',len(np.unique(dd)),*o,'| repeated 32-byte pieces',min(N,200000)-u,flush=True)
