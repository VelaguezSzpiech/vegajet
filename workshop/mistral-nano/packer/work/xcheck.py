import sys,subprocess,numpy as np
sys.path.insert(0,'/srv/dev-bulk/builds/m5n/engine/src/tools/m5n'); import m5n_gguf as G
path=sys.argv[1]; g=G.GGUF(path); B='/srv/dev-bulk/builds/m5n/packer/work/build/vj_m5n_gguf'
KV=np.array([0,1,2,3,4,6,8,12,-0.,-1,-2,-3,-4,-6,-8,-12],np.float32)
def dec(codec,a,R,C):
    n=R*C
    if codec=='F32': return a.view(np.float32).reshape(R,C)
    if codec=='VJ_Q8_DP4A':
        d=a[(n+3)//4*4:][:n//16].view(np.float16).astype(np.float32)
        return (a[:n].view(np.int8).astype(np.float32).reshape(-1,32)*d[:,None]).reshape(R,C)
    c=a[:n//2]; e=a[n//2:n//2+n//32].astype(np.int32)
    v=KV[np.stack((c&15,c>>4),1).reshape(-1,32)]
    return (v*np.where(e==0,0,np.ldexp(np.float32(1),e-128))[:,None]).astype(np.float32).reshape(R,C)
def rows_split(name,H,seg):
    return [(s,seg) for s in range(seg)]
H={0:None}
for name,e in [('blk.0.attn_k.weight',0),('blk.0.ssm_conv1d.weight',0),('blk.1.attn_q.weight',0),('blk.1.attn_output.weight',0),
               ('blk.1.ffn_up_exps.weight',5),('blk.2.ffn_down_exps.weight',63),('blk.0.attn_output.weight',0),('output.weight',0)]:
    shape,t,_=g.tensors[name]
    full = g.read(name,first=e,count=1)[0] if len(shape)==3 else g.read(name)
    parts=[]
    for r in range(3):
        o=subprocess.run([B,path,'dump',name,str(r),str(e),'/tmp/claude-1000/m5n_x.bin'],capture_output=True,text=True,check=True).stdout.split()
        parts.append(dec(o[0],np.fromfile('/tmp/claude-1000/m5n_x.bin',np.uint8),int(o[1]),int(o[2])))
    R,C=full.shape
    axis = 0 if parts[0].shape[0]!=R else 1
    # local->global index along the split axis, restated here independently of the C++ plan
    def segs():
        if name.endswith('ssm_conv1d.weight'): return [(24,128)]+[(24,128)]*3+[(24,64)]*3
        if name=='blk.0.attn_k.weight': return [(24,128)]*3
        if name=='blk.0.attn_output.weight': return [(24,64)]
        if name=='blk.1.attn_q.weight': return [(16,256)]
        if name=='blk.1.attn_output.weight': return [(16,256)]
        L = R if axis==0 else C
        return [(L//32,32)]
    idx=[[],[],[]]; base=0
    for units,ul in segs():
        q,m=divmod(units,3); cnt=[q+(1 if r<m else 0) for r in range(3)]; s=0
        for r in range(3):
            idx[r]+=range(base+s*ul,base+(s+cnt[r])*ul); s+=cnt[r]
        base+=units*ul
    ok=all(np.array_equal(parts[r], full[idx[r],:] if axis==0 else full[:,idx[r]]) for r in range(3))
    print(name,e,'axis',axis,[p.shape for p in parts],'OK' if ok else 'MISMATCH')
