# prep_sums.py OUT   data of hy41_prefill_sums_probe: real weights in the engine's layout (int8 rows, then the factors, no padding), x normal. Order: x, then the weights, of every product.
import sys,struct,os; out=sys.argv[1]; os.environ['L']='30'; os.environ['N']='64'; sys.argv=['g.py']; sys.path.insert(0,'/srv/dev/projects/hy41-flash/split/work/prefill128'); import g as T; from g import np
f=open(out,'wb')
def put(n,a): a=np.ascontiguousarray(a); f.write(struct.pack('<16sQ',n.encode(),a.nbytes)); f.write(a.tobytes())
qa=lambda nv:[('q_a','attn_q_a',1024),('gate','attn_gate',nv),('kv_a','attn_kv_a_mqa',576)]; ff=[('rd','ffn_routed_down',1536),('sg','ffn_gate_shexp',512),('su','ffn_up_shexp',512),('router','ffn_gate_inp',512)]
I=[(30,3072,1,qa(5632)),(29,3072,1,qa(2816)),(30,1024,1,[('q_b','attn_q_b',5632)]),(29,1024,1,[('q_b','attn_q_b',2816)]),(30,512,22,[('v_b','attn_v_b',256)]),(29,512,11,[('v_b','attn_v_b',256)]),(30,5632,1,[('out','attn_output',3072)]),(29,2816,1,[('out','attn_output',3072)]),
   (30,3072,1,ff),(30,512,1,[('sd','ffn_down_shexp',3072)]),(30,1536,1,[('ru','ffn_routed_up',3072)]),(31,1536,1,[('kv','engram_kv',15360)]),(29,3072,1,[('ik','indexer.attn_k',128)]),(0,3072,1,[('dg','ffn_gate',4608),('du','ffn_up',4608)]),(0,4608,1,[('dd','ffn_down',3072)])]
for i,(lay,cols,mats,parts) in enumerate(I):
    T.LAY=lay; put(f'x{i}',np.random.default_rng(i).normal(0,.5,(2*mats,cols,32)).astype('f4'))
    for s,t,rows in parts:
        w=T.f32(t,rows,cols) if s=='router' else T.q8(t,rows,cols,0,mats); assert w.nbytes==rows*mats*(cols*4 if s=='router' else cols+cols//16),(t,w.shape); put(f'w{i}{s}',w)
    print(i,lay,cols,mats,[p[1] for p in parts])
f.close()
