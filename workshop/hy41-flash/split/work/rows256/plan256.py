"""plan256.py   machine code of vj_hy41_pre_plan_mix256 / _keep256 against the approved plans: keep: every token and choice in the tile group (8/4 or 2/1) that plan_s gives it in its own batch of 64, mix: lists and map
byte for byte those of plan_v2 with 256 rows. Every tile holds its token where the map says, its expert is right, no slot is used twice, empty slots are marked, the bitmap is zero again, nothing is written behind the lists.
PLANT=1 runs mix instead of keep, PLANT=2 swaps two quarters of the ids for the reference: both must differ."""
import sys,os,struct; sys.path[:0]=['/srv/dev/projects/irongate/sim']
import numpy as np,card,isa,collections
M=os.environ.get('MOD','/srv/dev-bulk/builds/hy41/split10/r256/mod/'); PL=int(os.environ.get('PLANT','0')); codes={k:isa.Code(M+f) for k,f in dict(new='vj_hy41_prefill_rows256.hsaco',old='vj_hy41_prefill_moe.hsaco',small='vj_hy41_prefill_small.hsaco').items()}
CAP=lambda N,keep:[N*16//5,min(512,N*16//3),N*8 if keep else min(512,N*8),512,0]
def plan(which,kn,ids,keep=False):
    N=len(ids); cap=CAP(N,keep); bm=np.zeros((512,N//32),'u4'); 
    for t in range(N): np.bitwise_or.at(bm,(ids[t],t//32),np.uint32(1<<(t%32)))
    b={'ids':ids.astype('u4').ravel().copy(),'bitmap':bm.ravel(),'count':np.full(16,7,'u4'),'map':np.full(N*16+64,0xAAAAAAAA,'u4')}
    for c in range(4): b[f'e{c}']=np.full(cap[c]+64,0xBBBBBBBB,'u4'); b[f't{c}']=np.full(cap[c]*(8>>c)+64,0xCCCCCCCC,'u4')
    at={}; pos=1<<40; mem=[]
    for k,v in b.items(): at[k]=pos; v=v.copy(); b[k]=v; mem.append((pos,v.view('u1'))); pos+=(v.nbytes+0x3fffff)&~0x1fffff
    e=[at[f'e{c}'] for c in range(4)]+[0]; t=[at[f't{c}'] for c in range(4)]+[0]
    ka=struct.pack('<7Q',0,0,at['ids'],0,at['bitmap'],at['count'],at['map'])+struct.pack('<20Q',*e,*t,*[0]*10)+struct.pack('<2Q',0,0)+struct.pack('<5IIfI',*cap,N,1.,0)
    bl=512 if 'v2' in kn else 1024; r=card.launch(codes[which],kn,ka,(bl,1,1),(bl,1,1),mem,dry=False,threads=1); b['us']=r['us'] if r else 0
    return b,cap
def check(b,cap,ids):
    N=len(ids); mp=b['map'][:N*16]; c=mp>>28; task=(mp>>4)&0xffffff; slot=mp&15; cnt=b['count'][:4]; ok=c.max()<4 and len(set(zip(c.tolist(),task.tolist(),slot.tolist())))==N*16 and not b['bitmap'].any() and (b['map'][N*16:]==0xAAAAAAAA).all() and b['count'][4]==0 and (b['count'][5:]==7).all()
    if not ok: return False,None
    for i in range(4):
        T=8>>i; j=c==i; t=b[f't{i}']; n=int(cnt[i]); u=t[:n*T]
        ok&=n<=cap[i] and bool((task[j]<n).all() and (slot[j]<T).all() and (u[task[j]*T+slot[j]]==np.nonzero(j)[0]//16).all() and (b[f'e{i}'][:n][task[j]]==ids.ravel()[j]).all() and int((u!=0xffffffff).sum())==int(j.sum()) and (t[n*T:]==0xCCCCCCCC).all() and (b[f'e{i}'][n:]==0xBBBBBBBB).all())
    return bool(ok),(c>>1)
def fill(must,rng,p=None):      # must[t]: experts token t has to have; the rest at random, none of `out`
    out=must.get('out',set()); ids=np.zeros((256,16),int); pool=np.array([e for e in range(512) if e not in out]); w=None if p is None else p[pool]/p[pool].sum()
    for t in range(256):
        have=list(must.get(t,[])); rest=[e for e in rng.choice(pool,48 if w is None else 40,replace=False,p=w) if e not in have][:16-len(have)]; x=np.array(have+rest); rng.shuffle(x); ids[t]=x
    return ids
rng=np.random.default_rng(1); cases=[]
for s in range(3): cases.append((f'popular experts {s}',fill({},rng,1/np.arange(1,513)**(.6+.4*s))))
E=40      # experts with a wanted number of tokens
def exact(n,how):
    m={'out':set(range(E))}
    for e in range(E):
        q=e%4 if how=='one quarter' else None; T=rng.choice(np.arange(64)+64*q if q is not None else 256,n,replace=False) if n<=64 or q is None else rng.permutation(256)[:n]
        for t in T: m.setdefault(int(t),[]).append(e)
    return m
for n in (1,2,3,4,5,8,9,10,11): 
    for how in ('one quarter','spread'):
        for tr in range(200):
            m=exact(n,how)
            if all(len(v)<=16 for k,v in m.items() if k!='out'): break
        else: raise SystemExit(f'no case {n} {how}')
        cases.append((f'{n} tokens, {how}',fill(m,rng)))
same=np.array([rng.permutation(16)*32 for _ in range(256)]); cases.append(('256 tokens on the same 16 experts, 0 on all others',same))
m={'out':{511,0}}; [m.setdefault(t,[]).append(511) for t in range(256)]; cases.append(('256 tokens on the last expert, 0 on the first',fill(m,rng)))
two=np.zeros((256,16),int)      # every expert exactly 2 tokens in every quarter: the most tiles of 2
for q in range(4): x=np.arange(1024).reshape(64,16)%512; two[64*q:64*q+64]=(x+q*37)%512
cases.append(('2 tokens of every expert in every quarter: the most tiles of 2',two))
if 'TRACE' in os.environ:      # the experts real text asked for: 'E pos layer ids' of four neighbouring batches of 64 in a trace of the cards (first pass; layer 41 has no FFN there, its ids are old)
    rec={}; [rec.setdefault((int(x[1]),int(x[2])),np.array(x[3:],int).reshape(64,16)) for x in (l.split() for l in open(os.environ['TRACE']) if l.startswith('E '))]
    cases=[(f'real text, layer {l}, positions {p} to {p+255}',np.concatenate([rec[p+64*q,l] for q in range(4)])) for p in (0,128,1536,1664) for l in map(int,os.environ.get('LAYERS','1 7 13 17 19 22 25 30 36 40').split())]
for i,(n,ids) in enumerate(cases): assert all(len(set(r))==16 for r in ids),n
bad=0; kinds=collections.Counter(); most=[0]*4
for name,ids in cases:
    k,cap=plan('new','vj_hy41_pre_plan_mix256' if PL==1 else 'vj_hy41_pre_plan_keep256',ids,True); ok,g=check(k,cap,ids); ref=[]
    ref_ids=np.concatenate([ids[64:128],ids[:64],ids[128:]]) if PL==2 else ids
    for q in range(4): b,c=plan('small','vj_hy41_pre_plan_s',ref_ids[64*q:64*q+64]); o,h=check(b,c,ref_ids[64*q:64*q+64]); ok&=o; ref.append(h)
    d=int((g!=np.concatenate(ref)).sum()) if g is not None else -1
    x,cx=plan('new','vj_hy41_pre_plan_mix256',ids); y,cy=plan('old','vj_hy41_pre_plan_v2',ids); ox,_=check(x,cx,ids); oy,_=check(y,cy,ids); dm=sum(int((x[f]!=y[f]).sum()) for f in x if f!='us')
    cnt=np.stack([np.bincount(ids[64*q:64*q+64].ravel(),minlength=512) for q in range(4)]); [kinds.update([tuple(sorted(v%8))]) for v in cnt.T]; most=[max(a,int(b)) for a,b in zip(most,k['count'][:4])]
    bad+=(d!=0)+(dm!=0)+(not ok)+(not ox)+(not oy); print(f'{name:66} keep: tiles 8 4 2 1 {k["count"][:4].tolist()} lists {"right" if ok else "WRONG"}, {d} of 4096 choices in another group than at 64 rows; mix {x["count"][:4].tolist()} lists {"right" if ox and oy else "WRONG"}, {dm} words unlike plan_v2; {k["us"]:.1f} {x["us"]:.1f} us',flush=True)
print(f'{len(cases)} cases, {len(kinds)} of 330 sets of four quarter counts mod 8 seen; most tiles {most} of {CAP(256,True)[:4]}'); print('RESULT plan256',f'plant{PL}','PASS' if not bad else f'DIFFERS in {bad}')
