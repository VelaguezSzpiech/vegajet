#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hy41_en3_rows_pair.py LISTS BASEMODS NEWMODS HYG[,HYG] REALDIR LAYERS ROWS CARDS [lost]
engram3 for k rows against today's kernels on REAL contents, in the simulator: close, rows, product, mixing and site of the merged pass (LISTS: rowdump lists, %d = rows), then
vj_hy41_rows_q8s8s_kK and vj_hy41_site_engram_rows_x on the same memory. Compared bit by bit: product, streams, post, out of every row, and the lines that go to both peers.
Row m gets streams and closing of position 0, 1, 16 of the first HYG and position 0 of the second one, and the table rows of positions 0, 1, 16, 0. The lists are those of card 0;
CARDS gives its launches the part of another card. lost: a line that is missing in any row has to set the status word. NORMAL=1: normal numbers instead."""
import os, struct, sys
sys.path.insert(0,'/srv/dev/projects/hy41-flash/decode3/work/en2new')
from real import *
import hy41_golden
from hy41_site_sim import lines
lst,basem,newm,hyg,real,layers,ks,cards=sys.argv[1:9]; lost='lost' in sys.argv[9:]; rnd=bool(os.environ.get('NORMAL')); par=json.loads(os.environ.get('PAR','{"dram":520.0}'))
fn=load(basem.split(',')); fn.update(load(newm.split(','))); G=[hy41_golden.read(h) for h in hyg.split(',')]; print('simulator',card.version(),flush=True)
f=lambda n:np.fromfile(real+'/'+n,np.uint8); bad=n=0; us=[]; CELLS=16384; LINES=4*CELLS; SYNC=2560; FROM=[(0,0),(0,1),(0,16),(len(G)-1,0)]
def words(ka,o,c): return struct.unpack_from(f'<{c}Q',ka,o)
for k in map(int,ks.split(',')):
  for l in map(int,layers.split(',')):
    r=np.random.default_rng(100*k+l); src=[]
    for m0 in range(k):
        g0,p=FROM[m0]; H=G[g0]; S=H['hc_attn_out',l-1,p].reshape(4,3072); D=(H['l_out',l-1,p].reshape(4,3072)-S).astype('f8'); g=f(f'{l}.post_norm').view('<f4').astype('f8'); rows=f(f'{l}.rows.{p}').view('<f4')
        j=int(np.argmax((D*D).sum(1))); rat=D@D[j]/(D[j]@D[j]); pk=np.sqrt(((D[j]/g)**2).sum()/3072); post=(rat*pk).astype('<f4'); Y=D[j]/pk/g*.7
        if rnd: S=r.standard_normal((4,3072)).astype('<f4'); post=(r.random(4)*1.5+.2).astype('<f4'); Y=r.standard_normal(3072); rows=(r.standard_normal(1536)*.1).astype('<f4')
        w=r.dirichlet((2,2,2),3072).T; q=r.standard_normal(3072)*.05*np.abs(Y).mean(); src.append((S,post,rows,[(Y*w[i]+(i-1)*q).astype('<f4') for i in range(3)]))
    for c in map(int,cards.split(',')):
        m=Mem(lst%k); R=m.runs; i=next(i for i,x in enumerate(R) if x[1]==l and 'engram_rows' in x[2]); L=list(R[i-1:i+4])
        assert [x[2] for x in L]==['vj_hy41_rk_hc_site','vj_hy41_rkt_engram_rows',f'vj_hy41_rows_q8s8_k{k}','vj_hy41_rkt_engram','vj_hy41_rk_site'],[x[2] for x in L]
        ka=bytearray(L[0][7]); T=list(words(ka,0,6)); step=struct.unpack_from('<10I',ka,len(ka)-48); assert struct.unpack_from('<I',ka,len(ka)-8)[0]==k and not T[0]; peers=[p for p in range(3) if p!=c]
        tx=[0,0,0]; rx=[0,0,0]; st=[0]*6
        for n0,p in enumerate(peers): tx[p],rx[p],st[p],st[3+p]=T[1+n0],T[4+n0],step[1+n0],step[4+n0]
        struct.pack_into('<6Q',ka,0,*tx,*rx); struct.pack_into('<I',ka,56,c); struct.pack_into('<6I',ka,len(ka)-48,*st); L[0]=(*L[0][:2],'vj_hy41_rkt_close',*L[0][3:7],bytes(ka))
        assert all(s==CELLS for s in st if s); status,tag=words(ka,48,1)[0],struct.unpack_from('<I',ka,60)[0]
        for p in peers: m.all.append((tx[p],LINES*2))
        top=max(a+s for a,s in m.all); extra=[]
        for s in(393216,4*SYNC): top=(top+0xffff)&~0xffff; m.all.append((top,s)); extra.append(top); top+=s
        m.all.sort(); m.st=np.array([a for a,_ in m.all],np.uint64)
        P=words(ka,64,9); E=words(L[3][7],0,9); Q=L[2][7]; Tq=words(L[4][7],64,9); stag=struct.unpack_from('<I',L[4][7],160-8)[0]; sync0,stag=struct.unpack_from('<QI',L[4][7],152); er=L[1][7]; es=struct.unpack_from('<4I',er,len(er)-24)
        W=words(Q,0,1)[0]; Yq=words(Q,32,1)[0]; ys=struct.unpack_from('<I',Q,88)[0]*4; assert E[3]==Yq
        for va,name in((W,'kv'),(E[1],'norm'),(E[4],'kv_b'),(E[5],'gate'),(E[6],'escale'),(E[7],'gamma'),(P[2],'post_norm'),(Tq[4],'fn'),(Tq[5],'scale'),(Tq[6],'base'),(Tq[7],'next_norm'),(extra[0],'fn4')): b=f(f'{l}.{name}'); m.view(va,b.nbytes,np.uint8)[:]=b
        def fill():
            m.view(status,4)[:]=0
            for q in range(k):
                S,post,rows,part=src[q]; m.view(words(er,0,1)[0]+q*es[0],6144,np.float32)[:]=rows; m.view(P[0]+q*12288,12288,np.float32)[:]=part[c]; m.view(P[1]+q*49152,49152,np.float32)[:]=S.reshape(-1); m.view(P[3]+q*16,16,np.float32)[:]=post
                for o in peers: peer_cells(m,rx[o]+q*CELLS,part[o].view(np.uint32),tag); b=lines(part[o],tag); m.view(rx[o]+LINES+q*CELLS,b.nbytes)[:]=b.reshape(-1)
        def result(): return [m.view(a+q*z,z).copy() for a,z in((P[1],49152),(P[3],16),(Tq[8],12288)) for q in range(k)]+[m.view(Yq+q*ys,61440).copy() for q in range(k)]
        fill(); t0=[m.launch(fn,x,par)['us'] for x in L]; assert not m.view(status,4)[0]; want=result()
        for q in range(k): m.view(Tq[8]+q*12288,12288)[:]=0; m.view(Yq+q*ys,61440)[:]=0
        fill()
        ks_=bytes(Q[:128])+struct.pack('<3Q2I',P[0],*[tx[p] for p in peers],tag,k)
        a=m.launch(fn,L[1],par)['us']; b=m.launch(fn,(c,l,f'vj_hy41_rows_q8s8s_k{k}','engram kv',248,1,512,ks_),par)['us']
        sent=all(np.array_equal(m.view(tx[o]+LINES+q*CELLS,13312),lines(src[q][3][c],tag).reshape(-1)) for o in peers for q in range(k))
        kb=bytearray(ka[:152]); struct.pack_into('<4Q',kb,96,extra[0],Tq[5],Tq[6],Tq[7]); kb+=struct.pack('<QII',extra[1],stag,0)+struct.pack('<3Q',Yq,ys,k)+struct.pack('<4Q',*E[4:8]); assert len(kb)==224,len(kb)
        run=lambda F:m.launch(F,(c,l,'vj_hy41_site_engram_rows_x','site attn',8,k,128,bytes(kb)),par); keep={v:x.copy() for v,x in m.seg.items() if x.nbytes<2_000_000}
        z=run(fn)['us']; s=int(m.view(status,4)[0]); got=result(); d=[int((x!=y).sum()) for x,y in zip(want,got)]; ok=not any(d) and not s and sent; n+=1; bad+=not ok
        us+=[((k,x[2][8:]),u) for x,u in zip(L,t0)]+[((k,'NEW rows'),a),((k,'NEW product + send'),b),((k,'NEW site_engram_rows_x'),z)]
        print(f'rows {k} layer {l} card {c}: base {" ".join(f"{u:.2f}" for u in t0)} = {sum(t0):.1f}, new {a:.2f} {b:.2f} {z:.2f} = {a+b+z:.1f} us, status {s}, words that differ (streams, post, out, product, by row) {d}, lines {"right" if sent else "WRONG"} {"ok" if ok else "FAIL"}',flush=True)
        if os.environ.get('HOST'):                                       # the launches that core/hy41_engram3_rows_step.hpp made (test_hy41_engram3_rows, %d %d = card, rows), every address from their own arguments
            H=Mem(os.environ['HOST']%(c,k)); R=H.runs; i=next(i for i,x in enumerate(R) if x[1]==l and 'engram_rows' in x[2]); N=R[i:i+3]; assert [x[2] for x in N[1:]]==[f'vj_hy41_rows_q8s8s_k{k}','vj_hy41_site_engram_rows_x']
            e=N[0][7]; q=N[1][7]; z=N[2][7]; htx=words(q,136,2); ht=struct.unpack_from('<I',q,152)[0]; hh=words(z,0,7); hp=words(z,64,9); hs=words(z,152,1)[0]; hk=words(z,168,7); he=struct.unpack_from('<4I',e,len(e)-24); assert struct.unpack_from('<I',z,60)[0]==ht and struct.unpack_from('<I',z,56)[0]==c
            for v in htx: H.all.append((v,LINES*2))
            H.all.sort(); H.st=np.array([v for v,_ in H.all],np.uint64)
            for va,name in((words(q,0,1)[0],'kv'),(words(e,8,1)[0],'norm'),(hk[3],'kv_b'),(hk[4],'gate'),(hk[5],'escale'),(hk[6],'gamma'),(hp[2],'post_norm'),(hp[4],'fn4'),(hp[5],'scale'),(hp[6],'base'),(hp[7],'next_norm')): b=f(f'{l}.{name}'); H.view(va,b.nbytes,np.uint8)[:]=b
            H.view(hh[6],4)[:]=0
            for r0 in range(k):
                S,post,rows,part=src[r0]; H.view(words(e,0,1)[0]+r0*he[0],6144,np.float32)[:]=rows; H.view(hp[0]+r0*12288,12288,np.float32)[:]=part[c]; H.view(hp[1]+r0*49152,49152,np.float32)[:]=S.reshape(-1); H.view(hp[3]+r0*16,16,np.float32)[:]=post
                for o in peers: b=lines(part[o],ht); H.view(hh[3+o]+LINES+r0*CELLS,b.nbytes)[:]=b.reshape(-1)
            for x in N: H.launch(fn,x,par)
            gh=[H.view(v+r0*n0,n0) for v,n0 in((hp[1],49152),(hp[3],16),(hp[8],12288)) for r0 in range(k)]; d=[int((x!=y).sum()) for x,y in zip(want,gh)]; ok=not any(d) and not H.view(hh[6],4)[0] and all(np.array_equal(H.view(htx[n0]+LINES+r0*CELLS,13312),lines(src[r0][3][c],ht).reshape(-1)) for n0 in range(2) for r0 in range(k)); n+=1; bad+=not ok
            print(f'  host-made launches: words that differ {d} {"ok" if ok else "FAIL"}',flush=True)
        if not lost: continue
        path=next(x for q in newm.split(',') for x in ([q] if q.endswith('.hsaco') else glob.glob(q+'/*.hsaco')) if 'engram3_rows' in x); t=open(path,'rb').read(); lim=[struct.pack('<I',v) for v in(5000000,5000001)]; assert sum(t.count(v) for v in lim)>0
        for v in lim: t=t.replace(v,struct.pack('<I',1))
        cut=os.path.join(os.environ['TMPDIR'],'lost_engram3_rows.hsaco'); open(cut,'wb').write(t); fl=dict(fn); fl.update(load([cut]))
        def case(what,change,quiet=False,row=None):
            global n,bad
            for v,x in keep.items(): m.seg[v][:]=x
            m.view(extra[1],4*SYNC)[:]=0; change(); old=result()
            try: run(fl); how='ends'
            except NotImplementedError as e:
                if 'deadlock' not in str(e): raise
                how='stops in a wait'
            s=int(m.view(status,4)[0]); now=result(); same=[np.array_equal(x,y) for x,y in zip(old,now)]; clean=all(same) if quiet else same[row] and same[2*k+row]; ok=s==1 and clean and (how=='ends' or not quiet); n+=1; bad+=not ok
            print(f'  lost: {what}: status {s}, {how}, {"nothing written" if all(same) else "row not written" if clean else "row WRITTEN"} {"ok" if ok else "FAIL"}',flush=True)
        def flip(v): m.view(v,4,np.uint32)[0]^=1<<16
        for q in range(k):
            for o in peers: at=rx[o]+LINES+q*CELLS; case(f'a line of card {o} in row {q}',lambda:flip(at+(3+4*q)*832+7*16+12),False,q); case(f'all lines of card {o} in row {q}',lambda:m.view(at,13312)[:].fill(0),False,q)
        case('an exchange before failed',lambda:m.view(status,4)[:].__setitem__(0,1),True)
for x in dict.fromkeys(x for x,_ in us): print('rows',x[0],x[1],round(float(np.mean([u for y,u in us if x==y])),2),'us')
print(f'{n-bad} of {n} PASS'); sys.exit(bad!=0)
