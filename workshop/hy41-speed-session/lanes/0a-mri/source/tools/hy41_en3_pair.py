"""hy41_en3_pair.py DUMP BASEMODS NEWMOD[,..] REAL.hyg REALDIR LAYERS POSITIONS CARDS [kv] [lost]
Bits of engram3 against today's kernels on REAL contents, in the simulator: close, rows, product, mixing and site of the base arm, then vj_hy41_site_engram_x on the same memory.
Streams in front of the close and what the close adds come from a card run (HYG dump); weights and table rows from the model files (tools/hy41_en3_real.cpp). The engine's own
engram_out and attn_norm of that run are the check that the contents are the real ones: the base arm has to come out near them.
kv: the product cells are made by vj_hy41_site_en_kv on three cards; otherwise from the base arm's product. lost: missing cells and lines have to set the status word. NORMAL=1: normal numbers instead of streams, partials, post and rows."""
import os, struct, sys
sys.path.insert(0,'/srv/dev/projects/hy41-flash/decode3/work/en2new')
from real import *
import hy41_golden
from hy41_site_sim import lines
dump,basem,newm,hyg,real,layers,poss,cards=sys.argv[1:9]; kv='kv' in sys.argv[9:]; rnd=bool(os.environ.get('NORMAL')); par=json.loads(os.environ['PAR']) if 'PAR' in os.environ else None
fn=load(basem.split(',')); fn.update(load(newm.split(','))); G=hy41_golden.read(hyg); print('simulator',card.version(),flush=True)
f=lambda n:np.fromfile(real+'/'+n,np.uint8); rel=lambda a,b:float(np.linalg.norm(a.astype('f8')-b)/np.linalg.norm(b)); bad=n=0; us=[]
for l in map(int,layers.split(',')):
    for p in map(int,poss.split(',')):
        r=np.random.default_rng(7*l+p)
        S=G['hc_attn_out',l-1,p].reshape(4,3072); D=(G['l_out',l-1,p].reshape(4,3072)-S).astype('f8'); g=f(f'{l}.post_norm').view('<f4').astype('f8'); rows=f(f'{l}.rows.{p}').view('<f4')
        k=int(np.argmax((D*D).sum(1))); rat=D@D[k]/(D[k]@D[k]); pk=np.sqrt(((D[k]/g)**2).sum()/3072); post=(rat*pk).astype('<f4'); Y=(D[k]/pk/g*.7)
        if rnd: S=r.standard_normal((4,3072)).astype('<f4'); post=(r.random(4)*1.5+.2).astype('<f4'); Y=r.standard_normal(3072); rows=(r.standard_normal(1536)*.1).astype('<f4')
        w=r.dirichlet((2,2,2),3072).T; q=r.standard_normal(3072)*.05*np.abs(Y).mean(); part=[(Y*w[i]+(i-1)*q).astype('<f4') for i in range(3)]      # the split over the cards is not in the dump: made up, its sum is the real one
        cells=None
        for c in map(int,cards.split(',')):
            m=Mem(dump); R=[x for x in m.runs if x[0]==c]; i=next(i for i,x in enumerate(R) if x[1]==l and 'engram_rows' in x[2]); cl,ro,q8,mx,si=R[i-1:i+4]
            assert 'close' in cl[2] and 'q8s_one' in q8[2] and 'engram_parallel' in mx[2] and si[2]=='vj_hy41_site',[x[2] for x in R[i-1:i+4]]
            top=max(a+s for a,s in m.all); extra=[]
            for s in(393216,5120*16,2560): top=(top+0xffff)&~0xffff; m.all.append((top,s)); extra.append(top); top+=s
            m.st=np.array([a for a,_ in m.all],np.uint64)
            tx=struct.unpack_from('<6QQ2I',cl[7]); me,tag=tx[7],tx[8]; assert me==c
            E=struct.unpack_from('<9Q',mx[7]); P=struct.unpack_from('<9Q',cl[7],64); T=struct.unpack_from('<9Q',si[7],64); sync,stag=struct.unpack_from('<QI',si[7],152); W=struct.unpack_from('<Q',q8[7])[0]
            for va,name in((W,'kv'),(E[1],'norm'),(E[4],'kv_b'),(E[5],'gate'),(E[6],'escale'),(E[7],'gamma'),(P[2],'post_norm'),(T[4],'fn'),(T[5],'scale'),(T[6],'base'),(T[7],'next_norm'),(extra[0],'fn4')): b=f(f'{l}.{name}'); m.view(va,b.nbytes,np.uint8)[:]=b
            ra=struct.unpack_from('<Q',ro[7])[0]; m.view(ra,6144,np.float32)[:]=rows; m.view(P[0],12288,np.float32)[:]=part[c]; m.view(P[1],49152,np.float32)[:]=S.reshape(-1); m.view(P[3],16,np.float32)[:]=post; m.view(tx[6],4)[:]=0
            for o in range(3):
                if o!=c: peer_cells(m,tx[3+o],part[o].view(np.uint32),tag)
            for x in(cl,ro,q8,mx,si): [m.get(v) for v in struct.unpack(f'<{len(x[7])//8}Q',x[7][:len(x[7])//8*8]) if v>=1<<40]
            keep={a:m.view(a,z).copy() for a,z in((P[1],49152),(P[3],16))}; t0=[m.launch(fn,x,par)['us'] for x in(cl,ro,q8,mx,si)]
            assert not m.view(tx[6],4)[0]; want=[m.view(a,z).copy() for a,z in((P[1],49152),(P[3],16),(T[8],12288))]
            ek=m.view(E[3],61440).copy().reshape(5,3,1024)
            if not rnd: near=(rel(want[0].view('<f4'),G['engram_out',l,p]),rel(want[2].view('<f4'),G['attn_norm',l,p]))
            # the new form on the same memory
            for a,b in keep.items(): m.view(a,b.nbytes)[:]=b
            m.view(T[8],12288)[:]=0
            box=[extra[1] if o==c else tx[6]-(0) for o in range(3)]; top0=tx[6]; inbox=m.owner(tx[3+(1 if c==0 else 0)])[0]
            ka=bytearray(cl[7][:152]); struct.pack_into('<4Q',ka,96,extra[0],T[5],T[6],T[7])
            for o in range(3):
                if o!=c: b=lines(part[o],tag); m.view(tx[3+o]+16384,b.nbytes)[:]=b.reshape(-1); box[o]=None
            for o in range(3):
                if box[o] is None: top=(top+0xffff)&~0xffff; m.all.append((top,81920)); box[o]=top; top+=81920
            m.st=np.array([a for a,_ in m.all],np.uint64)
            word=lambda j:np.stack([ek[j,0],ek[j,1],ek[j,2],chk(ek[j,0],ek[j,1],ek[j,2],tag)],1)
            made=np.concatenate([word(j) for j in range(5)])
            if kv and cells is None:
                cells=np.zeros((5120,4),np.uint32)
                for o,(u0,u1) in enumerate(((0,6),(6,10),(10,16))):
                    dst=[box[o] if q==o else box[(o+1)%3] if q==(o+1)%3 else box[(o+2)%3] for q in range(3)]; k2=struct.pack('<6Q4I',W,struct.unpack_from('<Q',q8[7],8)[0],dst[o],*(0 if q==o else dst[q] for q in range(3)),o,tag,0,0)
                    u=m.launch(fn,(c,l,'vj_hy41_site_en_kv','engram kv',5*(u1-u0),1,512,k2),par)['us']; us.append(('kv%d'%o,u))
                    for q in range(3):
                        b=m.view(dst[q],81920).reshape(5,1024,4)[:,u0*64:u1*64]; ok=np.array_equal(b,made.reshape(5,1024,4)[:,u0*64:u1*64]); n+=1; bad+=not ok
                        if not ok: print('PRODUCT differs',l,p,o,q)
            for o in range(3): m.view(box[o],81920)[:]=made.reshape(-1)
            ka+=struct.pack('<QII',extra[2],stag,0)+struct.pack('<7Q',*box,*E[4:8]); assert len(ka)==224
            ready={a:b.copy() for a,b in m.seg.items()}
            z=m.launch(fn,(c,l,'vj_hy41_site_engram_x','site attn',16,1,128,bytes(ka)),par)['us']; st=int(m.view(tx[6],4)[0])
            got=[m.view(a,s) for a,s in((P[1],49152),(P[3],16),(T[8],12288))]; d=[int((x!=y).sum()) for x,y in zip(want,got)]
            sent=all(np.array_equal(m.view(tx[o]+16384,lines(part[c],tag).nbytes) if m.owner(tx[o]) else lines(part[c],tag).reshape(-1),lines(part[c],tag).reshape(-1)) for o in range(3) if o!=c)
            ok=not any(d) and not st and sent; n+=1; bad+=not ok; us+=[(x[2][8:],u) for x,u in zip((cl,ro,q8,mx,si),t0)]+[('site_engram_x',z)]
            print(f'layer {l} pos {p} card {c}: base {" ".join(f"{u:.2f}" for u in t0)} new {z:.2f} us, status {st}, words that differ: streams {d[0]} post {d[1]} out {d[2]}, lines sent {"right" if sent else "WRONG"}'+('' if rnd else f'; base against the engine\'s dump: streams {near[0]:.1e} out {near[1]:.1e}'),'ok' if ok else 'FAIL',flush=True)
            if 'lost' not in sys.argv[9:]: continue
            # Something is missing: the status word has to be set, and no launch may run on. The simulator's clock stands still in an idle loop: it reports a deadlock there, the word counts as it stands then.
            t=next(q for q in newm.split(',') if 'engram3' in q); b=open(t,'rb').read(); lim=[struct.pack('<I',v) for v in(5000000,5000001)]; assert sum(b.count(v) for v in lim)>0; now=b
            for v in lim: now=now.replace(v,struct.pack('<I',1))
            cut=os.path.join(os.environ['TMPDIR'],'lost_engram3.hsaco'); open(cut,'wb').write(now); fl=dict(fn); fl.update(load([cut])); own=lambda u:0 if u<6 else 1 if u<10 else 2
            def case(what,change,quiet=False):
                global n,bad
                for a,b in ready.items(): m.seg[a][:]=b
                m.view(extra[2],2560)[:]=0; change(); before=m.view(P[1],49152).copy(),m.view(T[8],12288).copy()
                try: m.launch(fl,(c,l,'vj_hy41_site_engram_x','site attn',16,1,128,bytes(ka)),par); how='ends'
                except NotImplementedError as e:
                    if 'deadlock' not in str(e): raise
                    how='stops in a wait'
                st=int(m.view(tx[6],4)[0]); same=np.array_equal(before[0],m.view(P[1],49152)) and np.array_equal(before[1],m.view(T[8],12288)); ok=st==1 and (how=='ends' or not quiet) and (same or not quiet); n+=1; bad+=not ok
                print(f'  lost: {what}: status {st}, {how}, streams and out {"untouched" if same else "written"} {"ok" if ok else "FAIL"}',flush=True)
            def flip(a): m.view(a,4,np.uint32)[0]^=1<<16
            def none(): pass
            for u in(0,7,15): case(f'one product cell of unit {u}, card {own(u)}',lambda:flip(box[own(u)]+(3*1024+u*64+5)*16+12))
            for o in range(3):
                if o!=c: case(f'a line of card {o}',lambda:flip(tx[3+o]+16384+3*832+7*16+12)); case(f'all lines of card {o}',lambda:m.view(tx[3+o]+16384,13312)[:].fill(0))
            case('an exchange before failed',lambda:m.view(tx[6],4)[:].__setitem__(0,1),True)
for k in dict.fromkeys(x for x,_ in us): print(k,round(float(np.mean([u for x,u in us if x==k])),2),'us')
print(f'{n-bad} of {n} PASS'); sys.exit(bad!=0)
