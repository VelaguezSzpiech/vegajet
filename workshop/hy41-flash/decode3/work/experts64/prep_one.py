# prep_one.py OUT   data of hy41_prefill_one_probe: layers 3,10,17,20,30, the REAL choices recorded in trace64a: positions 0,128,256,320 and 1536,1664,1792,1856, card 0's share of the experts used
import sys,json,struct,numpy as np; from data import gf,uf,df,BY
base,T=json.load(open('/srv/dev/projects/hy41-flash/split/work/prefill128/tensors.json')); T={t[0]:t for t in T}; G='/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf'
CODE=dict(iq2xxs=16,iq3xxs=18,iq3s=21,iq2s=22,iq4xs=23); P=[0,128,256,320,1536,1664,1792,1856]; g=open(G,'rb'); o=open(sys.argv[1],'wb'); L=[3,10,17,20,30]; E={}
for l in open('/srv/dev-bulk/builds/hy41/decode3/engine_trace1/dump-trace64a/trace.txt'):
    if l[0]=='E': q=l.split(); E[int(q[1]),int(q[2])]=np.array(q[3:],'<u4').reshape(64,16)
o.write(struct.pack('<8sII',b'WIDE0001',len(L),len(P)))
for l in L:
    c=np.stack([E[p,l] for p in P]); used=np.unique(c); F=[gf(l),uf(l),df(l)]; o.write(struct.pack('<5I',l,len(used),*[CODE[f] for f in F])); o.write(np.array(P,'<u4').tobytes()+c.astype('<u4').tobytes()+used.astype('<u4').tobytes())
    for k,n in enumerate(('ffn_gate_exps','ffn_up_exps','ffn_down_exps')):
        _,sh,t,off=T[f'blk.{l}.{n}.weight']; assert t==CODE[F[k]] and sh[:3]==[1536,1536,512]; rb=6*BY[F[k]]; whole=1536*rb
        for e in used:
            g.seek(base+off+int(e)*whole); b=np.frombuffer(g.read(512*rb if k<2 else whole),'u1'); o.write(b.tobytes() if k<2 else b.reshape(1536,rb)[:,:rb//3].tobytes())
    print('layer',l,F,'experts used',len(used))
o.close()
