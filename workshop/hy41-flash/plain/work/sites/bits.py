"""bits.py [SITE ...]   machine code of the four site launches, today's (43c7bce1) against v2, whole chain, 64 rows, real weights, real rows, addresses of the real launch list of card 0.
Compared bit by bit: streams, post, cur, the factors and all partial sums in scratch, counters back to 0. Kinds: real rows | a fifth of the rows filled up | extreme numbers (inf, nan, denormal). BACK=1: the sums in the other direction, must differ."""
import sys,struct,re,zlib; S=sys.argv[1:]; sys.path[:0]=['/srv/dev/projects/irongate/sim','/srv/dev/projects/irongate']
import numpy as np,card,isa,json
H='/srv/dev/projects/hy41-flash/split/work/prefill128/'; B='/srv/dev-bulk/builds/hy41/'; G='/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf'
OLD,NEW=B+'plain/sites-out/mod/vj_hy41_prefill_attn.hsaco',B+'plain/sites-out/mod/vj_hy41_prefill_sites_v2.hsaco'; D,C,N,Gn=3072,48,64,2
base,T=json.load(open(H+'tensors.json')); T={t[0]:t for t in T}
def w(name,n):
    _,sh,t,o=T[name]; assert t in (0,'F32'),(name,t); f=open(G,'rb'); f.seek(base+o); return np.frombuffer(f.read(n*4),'f4').copy()
rows=np.memmap(B+'prefill/sites/rows.f32','f4','r',shape=(84,15,4*D))
KA={}
for l in open('/srv/dev/projects/hy41-flash/decode3/work/trace/dry/trace.txt'):
    if l[0]!='D' or 'pre_site_mix' not in l: continue
    q=l.split(' ',9)
    if q[2]!='0': continue
    q[9]=q[9]; r=q[9].rstrip('\n').rsplit(' ',1)
    if 'pre_site_mix' in r[0] and ('site attn' in r[0] or 'site ffn' in r[0]): KA.setdefault(2*int(q[4])+('ffn' in r[0]),struct.unpack('<16Q2I',bytes.fromhex(r[1])))
import os; BACK=os.environ.get('BACK'); NEW=B+'plain/sites-out/back/tmp_back.hsaco' if BACK else NEW; co,cn=isa.Code(OLD),isa.Code(NEW); PAR=dict(dram=520.); X=np.array([0,-0.,1e-45,-1e-42,1e-38,1e18,-3e19,3e38,np.inf,-np.inf,np.nan,1,-1,16777216,1e-7,65504],'f4')
tot=0; bad=0; US={}
for s in map(int,S or range(1,84)):
    ka=KA[s]; L=s//2; attn=s%2==0; k='hc_attn_' if attn else 'hc_ffn_'; b=f'blk.{L}.'; pb=f'blk.{L-1}.' if attn else b
    W={'fn':w(b+k+'fn.weight',4*D*8),'scale':w(b+k+'scale.weight',2),'base':w(b+k+'base.weight',8),'nn':w(b+('attn_norm' if attn else 'ffn_norm')+'.weight',D),'pn':w(pb+('post_ffw_norm' if attn else 'post_attention_norm')+'.weight',D)}
    for kind in range(3):
        rng=np.random.default_rng(s*3+kind); a=np.stack([rows[(s-1+r//15*14)%84,r%15] for r in range(N)]); z=np.stack([rows[(s+r//15*14)%84,r%15] for r in range(N)])
        st=a.reshape(Gn,32,4,D).transpose(0,2,3,1).copy(); y=((z[:,:D]-a[:,:D])/W['pn']).reshape(Gn,32,D).transpose(0,2,1).copy(); post=rng.uniform(0,2,(Gn,4,32)).astype('f4')
        if kind==1: st[1,:,:,20:]=0; y[1,:,20:]*=1e3; y[1,:,21::2]=0
        if kind==2:
            for r in range(1,N,3): i=np.arange(r%7,D,1+(r*37)%911); y[r//32,i,r%32]=X[(i+r)%16]; st[r//32,r%4,i,r%32]=X[(i//3+r)%(7 if r%2 else 16)]
        def chain(new,only=None):
            m=dict(st=st.copy(),y=y.copy(),post=post.copy(),out=np.full((Gn,D,32),7,'f4'),sc=np.full(Gn*(11*C+6)*32,7,'f4'),cnt=np.zeros(6,'u4'),**W); a=list(ka); at=dict(y=a[0] or 0x7ff000000000,st=a[6],pn=a[7],post=a[8],fn=a[9],scale=a[10],base=a[11],nn=a[12],out=a[13],sc=a[14],cnt=a[15]); a[0]=at['y']; a[7]=at['pn']=a[7] or 0x7ff010000000
            m={n:np.ascontiguousarray(v).view('u1').reshape(-1) for n,v in m.items()}; segs=[(at[n],m[n]) for n in at]
            for p in ('part','mix','out','norm'):
                if only: a[0]=0
                if only and p=='part': continue
                r=card.launch(cn if new else co,'vj_hy41_pre_site_'+p+('_v2' if new else ''),struct.pack('<16Q2I',*a),(C*256,Gn,1),(256,1,1),segs,dry=False,threads=2,par=PAR,timed=kind==0)
                if kind==0: US.setdefault((p,new),[]).append(r['us'])
            return m
        for only in ((None,1) if kind==0 and s%8==1 else (None,)):
            o,n=chain(0,only),chain(1,only); d={x:int((o[x].view('u4')!=n[x].view('u4')).sum()) for x in ('st','post','out','sc','cnt')}; f=sum(d.values())+int(n['cnt'].any()); bad+=f; tot+=1
            fi=np.isfinite(o['out'].view('f4')); print(f'site {s} layer {L} {"attn" if attn else "ffn"} kind {kind}{" no output added" if only else ""}: differ {d} counters {n["cnt"].view("u4").tolist()} finite {fi.mean():.3f} hash {zlib.crc32(n["out"]):08x}',flush=True)
for (p,new),v in sorted(US.items()): print(f'forecast {p} {"v2" if new else "today"}: {np.mean(v):.1f} us ({len(v)})')
print('CASES',tot,'PASS bits' if not bad else 'FAIL bits')
