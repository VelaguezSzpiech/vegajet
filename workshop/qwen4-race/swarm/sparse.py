#!/usr/bin/env python3
"""Owner's formula (block search + summaries of the rest) against the model's own attention, on real data from vj_q4_dump.
sparse.py LAYER(0..9) [DIR]. Reference: the model's own selection (512 trained blocks of 4) with the same cache. Errors are relative L2 of the attention output."""
import sys, json, numpy as np
L=int(sys.argv[1]); D=sys.argv[2] if len(sys.argv)>2 else '/srv/dev-bulk/builds/qwen4-swarm/kvdump'
f=lambda n: f'{D}/{n}_{L:02d}.bin'
m=open(D+'/meta.txt').read().split('\n'); same,N,STEPS,H=map(int,m[0].split()); P=np.array(m[1].split(),int); TAIL=256; d=256; half=32
def i8(a,dim,stride): a=a.reshape(-1,stride); return a[:,:dim].view(np.int8).astype(np.float32)*a[:,dim:dim+2].copy().view(np.float16).astype(np.float32)
def val(a):
    a=a.reshape(-1,144); c=a[:,:128]; lo=(c&15).astype(np.int8); hi=(c>>4).astype(np.int8); x=np.empty((len(a),256),np.float32); x[:,0::2]=np.where(lo>7,lo-16,lo); x[:,1::2]=np.where(hi>7,hi-16,hi)
    return x*np.repeat(a[:,128:144].copy().view(np.float16).astype(np.float32),32,1)
theta=(1e7**(-(2*np.arange(half))/64.)).astype(np.float64)
def rot(x,pos,dim):  # pairs (i, i+32), positions broadcast over rows
    a=np.multiply.outer(np.asarray(pos,np.float64),theta); c,s=np.cos(a).astype(np.float32),np.sin(a).astype(np.float32); y=x.copy(); u,v=x[...,:half],x[...,half:2*half]
    y[...,:half]=u*c-v*s; y[...,half:2*half]=u*s+v*c; return y
q=np.fromfile(f('q'),np.float32).reshape(STEPS,2,N,8,512)[...,:256]; iq=np.fromfile(f('iq'),np.float32).reshape(STEPS,N,640)[...,:512].reshape(STEPS,N,4,128)
top=np.fromfile(f('top'),np.uint32).reshape(STEPS,N,512).astype(np.int64)
K=[];V=[];TK=[];TV=[]
kk=np.fromfile(f('k'),np.uint8).reshape(2,same,260); vv=np.fromfile(f('v'),np.uint8).reshape(2,same,144); tk=np.fromfile(f('tk'),np.uint8).reshape(2,N,TAIL,260); tv=np.fromfile(f('tv'),np.uint8).reshape(2,N,TAIL,144)
ix=i8(np.fromfile(f('i'),np.uint8),128,132); tix=i8(np.fromfile(f('ti'),np.uint8),128,132).reshape(N,TAIL//4,128)
rng=range(0,N,3)  # ten chats, all steps
def soft(l): l=l-l.max(-1,keepdims=True); e=np.exp(l); return e/e.sum(-1,keepdims=True)
R={}
def add(n,e): R.setdefault(n,[]).append(e)
rel=lambda a,b: (np.linalg.norm(a-b,axis=-1)/np.linalg.norm(b,axis=-1))
# --- the trained index: own check, then a coarse first look at 8 blocks together
B8=8; nb8=len(ix)//B8
slow=np.concatenate([np.tile(theta*31<np.pi/2,2),np.ones(128-64,bool)])
un=rot(ix,-4*np.arange(len(ix)),128); c8=un[:nb8*B8].reshape(nb8,B8,128).mean(1)*slow
check=0; tot=0; best={}
for k in range(STEPS):
    for s in rng:
        n=P[s]+k; nb=n//4; full=np.concatenate([ix,tix[s]])[:nb]; sc=np.maximum(full@iq[k,s].T,0).sum(1); mine=np.argpartition(-sc,512)[:512]; a=set(top[k,s]); check+=len(a&set(mine)); tot+=512
        q0=rot(iq[k,s],np.full(4,-(n-1)),128)  # pre-rotation query
        ctr=np.arange(nb8)*32+14.
        est=np.zeros(nb8,np.float32)
        for h in range(4): est+=np.maximum((rot(np.broadcast_to(q0[h],(nb8,128)),(n-1)-ctr,128)*c8).sum(1),0)
        order=np.argsort(-est); blk=np.array(sorted(a)); grp=blk//8; mass=sc[blk]
        for keep in (.125,.25,.5):
            ok=np.isin(grp,order[:int(nb8*keep)])|(grp>=nb8-8); add(f'coarse {keep:g}: chosen blocks found',ok.mean())
            best.setdefault(keep,{})[(k,s)]=blk[ok]
print(f'layer {L} own selection rebuilt {100*check/tot:.2f} %'); 
if check/tot<.97: sys.exit('the data are read wrongly, no result')
S,B=16,32
for h in range(2):
    Kp=i8(kk[h],256,260); Vp=val(vv[h])
    nc=(same-S)//B; pos=np.arange(same); K0=rot(Kp,-pos,256)
    blk=K0[S:S+nc*B].reshape(nc,B,256); ln=np.linalg.norm(blk,axis=2); u=(blk/np.maximum(ln[...,None],1e-9)).mean(1); msk=np.concatenate([np.tile(theta*(B-1)<np.pi/2,2),np.ones(192,bool)])
    c=u*ln.mean(1)[:,None]*msk; g=np.abs(c).reshape(nc,8,32).max(2)/7; c4=(np.rint(c.reshape(nc,8,32)/np.maximum(g,1e-12)[...,None])*g[...,None]).reshape(nc,256)
    vb=Vp[S:S+nc*B].reshape(nc,B,256); mu=[np.full(nc,float(B)),blk.sum(1,dtype=np.float64),vb.sum(1,dtype=np.float64),np.arange(nc)*float(B*B)+B*S+B*(B-1)/2,(blk.astype(np.float64)**2).sum(1)]
    for s in rng:
        Ks=np.concatenate([Kp,i8(tk[h,s],256,260)]); Vs=np.concatenate([Vp,val(tv[h,s])])
        for k in range(STEPS):
            n=P[s]+k; Q=q[k,h,s]; l=Q@Ks[:n].T/16
            def out(t): return soft(l[:,t])@Vs[t]
            a=top[k,s]; sel=np.concatenate([(np.sort(a)[:,None]*4+np.arange(4)).ravel(),np.arange(n//4*4,n)]); ref=out(sel); dense=out(np.arange(n)); add('all tokens read (dense)',rel(dense,ref))
            pd=soft(l); add('share of dense attention on: own selection',pd[:,sel].sum(1))
            for keep in best:
                b=best[keep][(k,s)]; add(f'coarse {keep:g} then own index: error',rel(out(np.concatenate([(b[:,None]*4+np.arange(4)).ravel(),np.arange(n//4*4,n)])),ref))
            Q0=rot(Q,np.full(8,-(n-1)),256); score=(Q0*msk@c4.T).max(0)
            for WB,kc in ((16,48),(32,64)):
                bt=min((n-S-WB*B)//B,nc); sb=np.sort(np.argpartition(-score[:bt],kc)[:kc]); st=S+bt*B
                cold=(S+sb[:,None]*B+np.arange(B)).ravel(); t=np.concatenate([np.arange(S),cold,np.arange(st,n)]); name=f'formula W={WB*B} k={kc}'
                add(name+': share of own attention it keeps',(soft(l[:,sel])*np.isin(sel,t)).sum(1)); o=out(t); add(name+', blocks only: error',rel(o,ref)); add(name+', blocks only: error to dense',rel(o,dense))
                # compacted positions: the cold part moves next to the window
                shift=np.concatenate([np.full(S,0),np.arange(kc).repeat(B)*B+S-cold,np.full(n-st,kc*B+S-st)]) ; cur=n-1+kc*B+S-st
                lc=np.einsum('hd,td->ht',Q,Ks[t]) if False else None
                Kc=np.concatenate([K0[t[t<same]],rot(Ks[t[t>=same]],-t[t>=same],256)]); newp=t+shift; lc=rot(Q0,np.full(8,cur),256)@rot(Kc,newp,256).T/16; add(name+', compacted positions: error',rel(soft(lc)@Vs[t],ref))
                # summaries of everything else
                spans=[]; at=0; r=bt
                for e in reversed(range(20)):
                    if r>>e&1: spans.append((at,at+(1<<e))); at+=1<<e
                lo=[];vo=[]
                for x,y in spans:
                    w=np.setdiff1d(np.arange(x,y),sb); 
                    if not len(w): continue
                    M=mu[0][w].sum(); kb=mu[1][w].sum(0)/M; v_=mu[2][w].sum(0)/M; pb=mu[3][w].sum()/M; var=np.maximum(mu[4][w].sum(0)/M-kb*kb,0); qh=rot(Q0,np.full(8,(n-1)-pb),256)/16
                    lo.append((np.log(M)+qh@kb,.5*(qh*qh)@var)); vo.append(v_)
                for gate,cl,txt in ((0,0,'with summaries'),(1,6,'with summaries and variance')):
                    lr=np.stack([a_+gate*np.minimum(b_,cl) for a_,b_ in lo],1); p=soft(np.concatenate([l[:,t],lr],1)); o=p[:,:len(t)]@Vs[t]+p[:,len(t):]@np.stack(vo); add(f'{name}, {txt}: error',rel(o,ref)); add(f'{name}, {txt}: error to dense',rel(o,dense)); add(f'{name}, {txt}: share that goes to summaries',p[:,len(t):].sum(1))
out={k:[float(np.mean([np.mean(x) for x in v])),float(np.median(np.concatenate([np.ravel(x) for x in v]))),float(np.percentile(np.concatenate([np.ravel(x) for x in v]),95))] for k,v in R.items()}
json.dump(out,open(f'{D}/res_{L:02d}.json','w'),indent=1)
for k,v in out.items(): print(f'{k:62s} mean {v[0]:.3f} median {v[1]:.3f} p95 {v[2]:.3f}')
