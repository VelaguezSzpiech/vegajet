"""layer.py LAYER POS [part ...]   from plain/work/rows31: the engine's own launches of one layer (cap.cpp), machine code of split10/r256/mod, real weights of card 0: one batch of 256 rows from POS against four batches of 64.
Compared bit by bit after every launch: its outputs, 64 rows with each batch of 64; at the end the whole cache, raw index rows and keys. Same inputs for both: streams with a common part (so that experts repeat), sums of the
exchange = part + a fixed number per row, cache filled before with what 64 rows would have left there in size. PLANT=1 cuts q_b, 2 the plan (all 256 mixed), 4 the latents (pieces twice as long), 5 one piece length for all
latents of the batch (the form without latent_cuts): must differ. parts: attn, ffn (default both), layer 42 = head."""
import sys,json,os,time,re; sys.path[:0]=['/srv/dev/projects/irongate/sim']
import numpy as np,card,isa,struct
D='/srv/dev-bulk/builds/hy41/split10/r256/cap/'; M='/srv/dev-bulk/builds/hy41/split10/r256/mod/'; LAY,POS=int(sys.argv[1]),int(sys.argv[2]); PARTS=sys.argv[3:] or ['attn','ffn']; PL=int(os.environ.get('PLANT','0')); MORE=int(os.environ.get('MORE',LAY==41)); TH=int(os.environ.get('TH','3')); C=int(os.environ.get('CARD','0'))
buf=[];key={};wt=[];lau=[]
for s in open(D+'lists.jsonl'):
    if '"c":' in s[:6]:
        if f'"p":{POS},' in s and f'"l":{LAY},' in s and s.startswith('{"c":%d,'%C): x=json.loads(s); lau+= [x] if x['more']==MORE else []
        continue
    x=json.loads(s)
    if 'buf' in x: buf.append((x['at'],x['n'],x['buf']))
    elif 'key' in x: key[x['key']]=x['at']
    else: wt.append((x['weight'],x['n'],x['off']))
W=np.memmap('/srv/dev-bulk/builds/hy41/plain/rows128cap/weights.bin','u1','r'); K={}
for f in ('attn','expert','gemm','moe','step','dense','wide','sites_v2','rows128','rows256','vals','score','vals_same','small'):
    c=isa.Code(M+f'vj_hy41_prefill_{f}.hsaco')
    for n in c.kd: K.setdefault(n,(f,c))
nh={0:11,1:22}[int(not(LAY==0 or LAY%4==1))]; nv=nh*256; sp=nh==11
R=lambda k:key[k]
def rnd(seed,shape,s=1.): return (np.random.default_rng(seed).normal(0,s,shape)).astype('f4')
class Mem:      # fresh memory of the card, touched pages only
    def __init__(self):
        self.a={a:np.zeros((n+63)//64*64,'u1') for a,n,b in buf if not b.startswith(('box1','box2','status1','status2','xpart'))}; self.s=sorted([(a,len(v)) for a,v in self.a.items()]+[(a,n) for a,n,_ in wt]); self.off={a:o for a,_,o in wt}; self.at=[x[0] for x in self.s]
        for i in range(5): self.put(f'table{i}',np.fromfile(D+f'table{i}','u1'))
    def f(self,k,t='f4',n=None,at=0): a=self.a[key[k]].view(t); return a[at:at+n] if n else a
    def put(self,k,v): v=v.view('u1').ravel(); self.a[key[k]][:len(v)]=v
    def seg(self,ka):
        out={}; ex=[]
        for v in struct.unpack(f'<{len(ka)//8}Q',ka[:len(ka)//8*8]):
            i=int(np.searchsorted(np.array(self.at,'u8'),np.uint64(v),'right'))-1
            if i>=0 and v<self.s[i][0]+self.s[i][1]: out[self.s[i][0]]=self.s[i][1]
            elif 1<<40<=v<2<<40: ex.append((v,NORM))      # the norm of the layer before, not in weights.bin: any fixed vector
        return ex+[(a,self.a[a]) if a in self.a else (a,W[self.off[a]:self.off[a]+n]) for a,n in out.items()]
NORM=(1+rnd(5,3072,.1)).view('u1').copy()
gm=lambda k,w:(k,w)      # words a row
OUT={'begin':[('streams',12288)],'engram rows':[('en_rn',1536)],'engram kv':[('en_kv',15360)],'engram':[('streams',12288)],'close':[('streams',12288)],'site attn':[('cur',3072),('streams',12288),('post',4)],'site ffn':[('cur',3072),('streams',12288),('post',4)],'site head':[('cur',3072)],'head':[],'argmax':[],
 'qa+gate+kv_a':[('qa',1024),('gate',nv),('kv',576)],'kv_a':[('kv',576)],'index k':[('ik',128)],'query norm':[('qr',1024)],'index store':[],'q_b':[('q',nv)],'k_b':[],'turn':[('qh',nh*576)],'attend':['e','f'],'latents':[('lat',nh*512)],'values':[('v',nv)],'attn gate':[('o',nv)],'out':[('part',3072)],
 'dense gate+up':[('dg',None),('dv',None)],'dense gate':[('dg',None)],'dense up':[('dv',None)],'act':[('dz',None)],'dense down':[('part',3072)],'router+rd+sh_gu':[('u',1536),('sg',512),('sv',512),('logits',512)],'top 16':[('ids',16),('w',16)],'shared act':[('sz',512)],'plan':['plan'],'gather':[],'expert up':[],'expert act':[],'expert down':[],
 'shared down':[('part2',3072)],'combine':[('lp',1536)],'routed up':[('part',3072)]}
size={a:n for a,n,_ in buf}
def plan(m,N,at):      # per token and rank: group (tiles of 8 and 4, or 2 and 1); every tile must hold its token where the map says
    mp=m.f('map','u4',N*16).copy(); ids=m.f('ids','u4',N*16); c=mp>>28; task=(mp>>4)&0xffffff; slot=mp&15; seen=set(zip(c.tolist(),task.tolist(),slot.tolist())); cnt=m.f('count','u4',5); ok=len(seen)==N*16 and c.max()<4 and not m.f('bitmap','u4',512*N//32).any()
    for i in range(4):
        T=8>>i; j=c==i; t=m.f(f'tok{i}','u4',int(cnt[i])*T); ok&=bool((task[j]<cnt[i]).all() and (slot[j]<T).all() and (t[task[j]*T+slot[j]]==np.nonzero(j)[0]//16).all() and (m.f(f'exp{i}','u4',int(cnt[i]))[task[j]]==ids[j]).all() and int((t!=0xffffffff).sum())==int(j.sum()))
    return ok,(c>>1).astype('u4'),cnt[:4].tolist()
def grab(m,x,N,pos):
    r={}
    if '_site_' in x['kernel'] and '_norm' not in x['kernel'] and not (x['what']=='close' and '_out' in x['kernel']): return r      # a site has four launches; cur is written by the last one, before it an old batch stands there
    for o in OUT[x['what']]:
        if o=='plan': ok,g,n=plan(m,N,0); r['groups']=g; r['_ok']=ok; r['_n']=n
        elif isinstance(o,str):      # attend: only the waves both have; the others must count nothing
            G=N//32; WV=struct.unpack_from('<I',bytes.fromhex(x['ka']),64)[0]; a=m.f(o,'u4',G*nh*WV*32*(64 if o=='e' else 1)).reshape(G,nh,WV,-1); r[o]=[a[g].copy() for g in range(G)]
        else: k,w=o; w=w or size[key[k]]//512; r[k]=m.f(k,'u4',N*w).copy()
    return r
nohist=lambda x:any(s in x['kernel'] for s in ('relay','pre_ex_'))
def inputs(m,N,pos):      # everything that comes from the host or the layer before
    r=np.arange(pos,pos+N); rows=np.array([p for p in r]); com=rnd(7,(1,12288),.8)
    g=lambda k,w,seed,s=1.,c=None: m.put(k,np.stack([rnd(seed*100003+int(p),w,s)+(0 if c is None else c[0]) for p in rows]).reshape(N//32,32,w).transpose(0,2,1).astype('f4').copy() if k not in('emb',) and not k.startswith(('er','rope')) else np.stack([rnd(seed*100003+int(p),w,s) for p in rows]))
    if LAY==0: g('emb',3072,1,.05)
    g('streams',12288,2,.6,com); g('reduced',3072,3,.7)
    m.put('post',np.ones((N//32,4,32),'f4'))
    for e in range(4): g(f'er{e}',1536,4+e,.1)
    for k,th in (('rope_s',1e7),('rope_w',1e4)): inv=(1/np.power(th,np.arange(32)/32.)).astype('f4'); a=rows[:,None].astype('f4')*inv; m.put(k,np.stack([np.cos(a),np.sin(a)],2).astype('f4').copy())
    inv=(1/np.power(1e7,np.arange(32)/32.)).astype('f4'); a=rows[::4,None].astype('f4')*inv; m.put('pool_rope',np.stack([np.cos(a),np.sin(a)],2).astype('f4').copy())
def start(m):
    k=f'cache{LAY}'
    if k in key: a=m.a[key[k]].view('f2'); a[:]=np.random.default_rng(11).normal(0,1,len(a)).astype('f2')
    if sp and f'raw{LAY}' in key: a=m.a[key[f'raw{LAY}']].view('f2'); a[:]=np.random.default_rng(12).normal(0,1,len(a)).astype('f2')
def go(m,k,N,pos,store):
    inputs(m,N,pos); xs=[x for x in lau if x['k']==k]; lat=[x for x in xs if x['what']=='latents']; skip=False; half='attn'
    for x in xs:
        what=x['what']
        if nohist(x):
            if x['kernel'].endswith('_rx') and what=='exchange attn': m.put('reduced',(m.f('part','f4',N*3072).reshape(N//32,3072,32)*2.7+.1*np.stack([rnd(9000001+int(p),3072) for p in range(pos,pos+N)]).reshape(N//32,32,3072).transpose(0,2,1)).astype('f4').copy())
            continue
        if what=='site ffn': half='ffn'
        if half not in PARTS and LAY<42: continue
        ka=bytearray.fromhex(x['ka']); kn=x['kernel']
        if PL==1 and k==0 and what=='q_b': struct.pack_into('<I',ka,24+64+48,512 if not sp else 256)
        if PL==2 and k==0 and what=='plan': kn='vj_hy41_pre_plan_mix256'
        if PL==3 and k==0 and what=='latents': WV,_,_,CK=struct.unpack_from('<4I',ka,56); cw=(WV+2)//3 if sp else 5; struct.pack_into('<II',ka,64,cw,-(-WV//cw)); x=dict(x,g=[x['g'][0],x['g'][1]//CK*-(-WV//cw),x['g'][2]])     # fewer pieces, fewer groups
        if PL==5 and k==0 and what=='latents' and x is not lat[-1]:      # the first launch gets the pieces of the last one
            y=bytes.fromhex(lat[-1]['ka']); WV,_,cw,CK=struct.unpack_from('<4I',y,56); old=struct.unpack_from('<4I',ka,56)[3]; struct.pack_into('<II',ka,64,cw,CK); x=dict(x,g=[x['g'][0],x['g'][1]//old*CK,x['g'][2]])
        if PL==4 and k==0 and what=='latents': assert 'same_vals' in kn; WV,_,cw,CK=struct.unpack_from('<4I',ka,56); cw*=2; n=-(-WV*64//cw); struct.pack_into('<II',ka,64,cw,n); x=dict(x,g=[x['g'][0],x['g'][1]//CK*n,x['g'][2]])
        gx,gy,bl=x['g']; f,code=K[kn]; t=time.time(); card.launch(code,kn,bytes(ka),(gx*bl,gy,1),(bl,1,1),m.seg(ka),dry=False,timed=False,threads=TH); T[kn]=T.get(kn,0)+time.time()-t
        store.append((x,grab(m,x,N,pos)))
        if os.environ.get('V'): print(f'{k} {what:18} {kn:34} {time.time()-t:.1f} s',flush=True)
def last(m): return {k:m.a[key[k]].copy() for k in (f'cache{LAY}',f'raw{LAY}',f'keys{LAY}') if k in key and (LAY<42)}
T={}; t0=time.time(); m=Mem(); start(m); A=[]; go(m,0,256,POS,A); EA=last(m)
if LAY==42: EA['head']=m.a[key['logits_v']].copy(); EA['best']=m.a[key['best']].copy()
del m; m=Mem(); start(m); B=[[],[],[],[]]
for h in range(4): go(m,h+1,64,POS+64*h,B[h])
EB=last(m)
if LAY==42: EB['head']=m.a[key['logits_v']].copy(); EB['best']=m.a[key['best']].copy()
for L in B:      # today layer 0 has two launches where the new form has one
    i=[j for j,(x,_) in enumerate(L) if x['what']=='dense gate']
    if i: L[i[0]:i[0]+2]=[(dict(L[i[0]][0],what='dense gate+up'),{**L[i[0]][1],**L[i[0]+1][1]})]
cuts=[i for i,(x,_) in enumerate(A) if x['what']=='latents']
if len(cuts)>1: assert len(cuts)==2 and cuts[1]==cuts[0]+1; print('latents in two launches, rows a launch:',[A[i][0]['g'][1]//struct.unpack_from('<I',bytes.fromhex(A[i][0]['ka']),68)[0]*32 for i in cuts]); del A[cuts[0]]
assert all(len(b)==len(A) for b in B) and A; bad=0; seen={}; live={}; info=''
for (x,a),*rest in zip(A,*B):
    assert all(y['what']==x['what'] for y,_ in rest); q4=[c for _,c in rest]; w=x['what']
    if '_n' in a: info=f"tiles 8 4 2 1: 256 rows {a['_n']}, 4 x 64 rows {[sum(t) for t in zip(*[c['_n'] for c in q4])]}"; o=a['_ok'] and all(c['_ok'] for c in q4); bad+=not o; seen['plan lists']=(0 if o else 1,5)
    for k in a:
        if k[0]=='_': continue
        if k in('e','f'):
            d=n=0
            for g in range(8):
                p=a[k][g]; q=q4[g>>1][k][g&1]; v=q.shape[1]; d+=int((p[:,:v]!=q).sum()); n+=q.size
                if k=='f' and p.shape[1]>v: d+=int((p[:,v:].view('f4')!=0).sum()+(~np.isfinite(p[:,v:].view('f4'))).sum())
        elif k=='groups' and LAY<19: continue      # mixed on purpose, same bits in all sizes
        else: q=np.concatenate([c[k] for c in q4]); d=int((a[k]!=q).sum()); n=q.size; assert q.size==a[k].size,(w,k); live[w,k]=max(live.get((w,k),0),np.unique(q[::max(1,q.size//8192)]).size)
        s=seen.get((w,k),(0,0)); seen[w,k]=(s[0]+d,s[1]+n); bad+=d>0
dead=[k for k,v in live.items() if v<9 and k[1] not in('groups','post') and not (MORE and k[1]=='qr')]; bad+=len(dead)>0; print('NOT ALIVE',dead) if dead else None
for k in EA: d=int((EA[k]!=EB[k]).sum()); seen['end',k]=(d,EA[k].size); bad+=d>0
print('kernels:',' '.join(sorted({x['kernel'][12:] for x,_ in A if any(t in x['kernel'] for t in ('attend_','same_vals','_s ','plan_','score_v2','values_v2','gemm_q8'))})))
print(f'LAYER {LAY} from {POS} {"window" if not sp else "sparse"} {"+".join(PARTS) if LAY<42 else "head"}{" PLANT "+str(PL) if PL else ""}: {len(A)} launches of 256 rows; {info}')
print('  '+', '.join(f"{'/'.join(k) if isinstance(k,tuple) else k} {'=' if not v[0] else str(v[0])+' of '+str(v[1])+' DIFFER'}" for k,v in seen.items()))
print(f'  {time.time()-t0:.0f} s; slowest: '+', '.join(f'{k[12:]} {v:.0f}' for k,v in sorted(T.items(),key=lambda x:-x[1])[:5])); print('RESULT',LAY,POS,'+'.join(PARTS),f'plant{PL}','PASS' if not bad else f'DIFFERS in {bad}')
