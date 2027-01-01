# prep.py OUT   weights of layer 30 in the engine's layout, x (normal, 128 rows) and the products in double, for hy41_prefill_diag_probe. Format: name[16] | u64 bytes | data, repeated.
import sys,struct; out=sys.argv[1]; sys.argv=['g.py']; from g import *
f=open(out,'wb'); X={}
def put(n,a): a=np.ascontiguousarray(a); f.write(struct.pack('<16sQ',n.encode(),a.nbytes)); f.write(a.tobytes())
for n,c in (('x3072',3072),('x5632',5632),('x512',512)): X[c]=np.random.default_rng(c).normal(0,.5,(4,c,32)).astype('f4'); put(n,X[c])
for n,rows,cols in (('attn_q_a',1024,3072),('attn_gate',5632,3072),('attn_kv_a_mqa',576,3072),('attn_output',3072,5632),('ffn_routed_down',1536,3072),('ffn_gate_shexp',512,3072),('ffn_up_shexp',512,3072),('ffn_down_shexp',3072,512),('ffn_gate_inp',512,3072)):
    F=n=='ffn_gate_inp'; ref=np.empty((128,rows)); st=cols*4 if F else (cols+cols//16+63)//64*64; w=f32(n,rows,cols) if F else q8(n,rows,cols)
    for r in range(0,rows,256):
        s=w[r:r+256]; D=s.astype('f8') if F else (s[:,:cols].view('i1').astype('f8').reshape(-1,cols//32,32)*np.ascontiguousarray(s[:,cols:]).view('f2').astype('f8')[:,:,None]).reshape(-1,cols)
        for g in range(4): ref[g*32:g*32+32,r:r+256]=(D@X[cols][g].astype('f8')).T
    b=w.view('u1').reshape(rows,-1); put('w'+n[-14:],np.pad(b,((0,0),(0,st-b.shape[1])))); put('r'+n[-14:],ref)
    assert np.isfinite(ref).all(); print(n,rows,cols,st,float(np.abs(ref).mean()))
f.close()
