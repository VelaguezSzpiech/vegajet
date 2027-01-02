# prep_heads.py OUT   real weights of layer 30 (window, 22 heads) and 29 (sparse, 11 heads) in the engine's layout (rows without padding), x normal, products in double [group][row][token], 64 rows. Unused columns of x are NaN.
import sys,struct; out=sys.argv[1]; sys.argv=['g.py']; import g as T; from g import np
f=open(out,'wb')
def put(n,a): a=np.ascontiguousarray(a); f.write(struct.pack('<16sQ',n.encode(),a.nbytes)); f.write(a.tobytes())
for i,(n,lay,t,rows,cols,mats,xc) in enumerate((('q_b window',30,'attn_q_b',5632,1024,1,1024),('q_b sparse',29,'attn_q_b',2816,1024,1,1024),('k_b window',30,'attn_k_b',512,192,22,256),('k_b sparse',29,'attn_k_b',512,192,11,256),
                                  ('v_b window',30,'attn_v_b',256,512,22,512),('v_b sparse',29,'attn_v_b',256,512,11,512),('routed_up',30,'ffn_routed_up',3072,1536,1,1536))):
    T.LAY=lay; w=T.q8(t,rows,cols,0,mats).reshape(mats,rows,-1); assert w.shape[2]==cols+cols//16; x=np.full((2*mats,xc,32),np.nan,'f4'); x[:,:cols]=np.random.default_rng(i).normal(0,.5,(2*mats,cols,32)); ref=np.empty((2*mats,rows,32))
    for m in range(mats):
        for r in range(0,rows,256):
            s=np.ascontiguousarray(w[m,r:r+256]); D=(s[:,:cols].copy().view('i1').astype('f8').reshape(-1,cols//32,32)*s[:,cols:].copy().view('f2').astype('f8')[:,:,None]).reshape(-1,cols)
            for G in range(2): ref[G*mats+m,r:r+256]=D@x[G*mats+m,:cols].astype('f8')
    put('w'+n,w); put('x'+n,x); put('r'+n,ref); assert np.isfinite(ref).all(); print(n,'layer',lay,w.shape,float(np.abs(ref).mean()))
f.close()
