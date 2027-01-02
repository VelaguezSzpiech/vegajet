# prep_wide.py OUT LAYERS   data of hy41_prefill_wide_probe: for each layer the real expert choices of 8 batches of 64 rows (positions 0..383 and 1152..1279 of the long text)
# and card 0's share of the experts these batches use, bytes of the GGUF: gate, up (rows 0..511), down (columns 0..511 of every row).
import sys,json,struct,numpy as np; from data import ids,gf,uf,df,BY
base,T=json.load(open('/srv/dev/projects/hy41-flash/split/work/prefill128/tensors.json')); T={t[0]:t for t in T}; G='/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf'
CODE=dict(iq2xxs=16,iq3xxs=18,iq3s=21,iq2s=22,iq4xs=23); P=[0,64,128,192,256,320,1152,1216]; r=ids(); g=open(G,'rb'); o=open(sys.argv[1],'wb'); L=[int(x) for x in sys.argv[2].split(',')]
o.write(struct.pack('<8sII',b'WIDE0001',len(L),len(P)))
for l in L:
    c=np.stack([r[p:p+64,l-1] for p in P]).astype('<u4'); used=np.unique(c); F=[gf(l),uf(l),df(l)]; o.write(struct.pack('<5I',l,len(used),*[CODE[f] for f in F])); o.write(np.array(P,'<u4').tobytes()+c.tobytes()+used.astype('<u4').tobytes())
    for k,n in enumerate(('ffn_gate_exps','ffn_up_exps','ffn_down_exps')):
        _,sh,t,off=T[f'blk.{l}.{n}.weight']; assert t==CODE[F[k]] and sh[:3]==[1536,1536,512]; rb=6*BY[F[k]]; whole=1536*rb
        for e in used:
            g.seek(base+off+int(e)*whole); b=np.frombuffer(g.read(512*rb if k<2 else whole),'u1'); o.write(b.tobytes() if k<2 else b.reshape(1536,rb)[:,:rb//3].tobytes())
    print('layer',l,F,'experts used',len(used))
o.close()
