#!/usr/bin/env python3
"""Score gate shifts in the window layers only. Include time of the extra work in lin_in16.
Compare the full five-launch chain with zero shift, including query scratch and cache."""
import sys,struct,json,glob,os
from pathlib import Path
sys.path[:0]=['../src/tools','/srv/dev/projects/irongate/sim']
import hy41_chain_score as chain,card,isa,numpy as np
B=Path('/srv/dev-bulk/builds/hy41/astra2'); D=B.parent/'draft2'; E=D/'eng19/mod';dump=D/'trips/dump.txt'
model=Path(glob.glob('/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/*00001*.gguf')[0]); h=chain.gguf_slice.parse_gguf_header(model)
T={x.name:x for x in h.tensors}; ref=json.loads((B/'qkfirstseq-rev/results.json').read_text()); assert ref['version']==card.version();print(card.version(),flush=True)
mods=[E/'vj_hy41_rmi.hsaco',B/'rev/mod/vj_hy41_trips2.hsaco',E/'vj_hy41_lin_query.hsaco',E/'vj_hy41_trips.hsaco',E/'vj_hy41_q8s_attn.hsaco']
codes=[isa.Code(str(f)) for f in mods];names=['vj_hy41_'+s for s in ('lin_in16','lin_qk_t','lin_query','q8s_val_t','q8s_one_l16')]
pos=int(os.getenv('POS','100')); assert 0<=pos<2048
ns=[0]+[int(x) for x in sys.argv[1:]];scores={n:[] for n in ns}; allrows=[s.split() for s in dump.read_text().splitlines()]
for rank,l,rows,args,spans in chain.lists(dump):
 if l!=2 or (os.getenv('FIRST') and rank):continue
 p=next(p for p in allrows if p[0]=='LAUNCH' and int(p[1])==rank and int(p[2])==l and p[3]=='vj_hy41_lin_in4')
 m=chain.inputs(model,h,rank,l,args,spans)
 a=bytes.fromhex(p[8]);assert len(a)==112 and int(p[5])==25
 mem=[(int(p[2]),int(p[3])) for p in allrows if p[0]=='MEM' and int(p[1])==rank]
 for addr in struct.unpack('<14Q',a):
  for start,size in mem:
   if start<=addr<start+size and start not in m:m[start]=np.zeros((size+4095)&~4095,'u1')
 for off,n,r in [(32,'q_a',1024),(40,'kv_a_mqa',576)]:
  w=chain.matrix(model,h,T[f'blk.2.attn_{n}.weight'],r,3072,0);chain.view(m,a,off)[:len(w)]=w
 d=chain.view(m,a,96)[:4096].view('f4');d[:]=1
 x,g=struct.unpack_from('<Q',a)[0],args[1]; gw,gx,gy,tiles=struct.unpack_from('<3QI',g,96); assert gx==x
 if pos!=100:
  # Window-only launch movement, preserving the host plan's sub heuristic.
  count=min(pos+1,512);first=pos+1-count;blocks=(count+15)//16;nh,=struct.unpack_from('<I',g,56);chunks=(nh+3)//4;sub=1
  while sub<4 and ((blocks+sub-1)//sub)*chunks>100:sub*=2
  nr=(blocks+sub-1)//sub;gg=bytearray(g);struct.pack_into('<7I',gg,64,first,count,blocks,sub,nr,chunks,nr*chunks);struct.pack_into('<I',gg,200,pos);args[1]=g=bytes(gg);rows[1][5]=str(nr*chunks+tiles)
  kk=bytearray(args[0]);struct.pack_into('<I',kk,92,pos);args[0]=bytes(kk)
  hist=chain.view(m,g,8)[:1024*576*2].view('f2');hist[:]=np.random.default_rng(pos).normal(0,.1,len(hist))
 orig=chain.view(m,g,112)[:tiles*256].copy()
 for n in ns:
  assert 0<=n<tiles
  m2={k:y.copy() for k,y in m.items()};aa=bytearray(a);gg=bytearray(g)
  if n:
   for off,fmt,val in [(8,'I',3),(24,'I',25+n),(48,'Q',gw),(80,'Q',gy)]:struct.pack_into('<'+fmt,aa,off,val)
   struct.pack_into('<Q',gg,96,gw+n*48*4352);struct.pack_into('<QI',gg,112,gy+n*256,tiles-n)
  grid=[25+n]+[int(r[5]) for r in rows];grid[2]-=n;times=[]
  for i,ka in enumerate([bytes(aa),args[0],bytes(gg),*args[2:]]):
   b=1024 if i==0 else int(rows[i-1][7]);f=card.launch(codes[i],names[i],ka,(grid[i]*b,1,1),(b,1,1),list(m2.items()),threads=1,dry=False,par={'dram':520.});times.append(f['us'])
   if i==0:
    gate=chain.view(m2,g,112)[:tiles*256]; assert np.array_equal(gate[n*256:],orig[n*256:]);early=gate[:n*256].copy()
  final=chain.view(m2,args[3],16)[:12288].view('f4');assert np.isfinite(final).all() and np.any(final)
  gate=chain.view(m2,g,112)[:tiles*256]; assert np.array_equal(gate[:n*256],early)
  digest=chain.digest(m2)
  if n==0:baseline=digest;cost=sum(times)
  eq=baseline==digest;score=ref['scores'][rank]+30*(sum(times)-cost);scores[n].append(score)
  print('rank',rank,'early',n,'us',*[round(x,3) for x in times],'chain',round(score,3),'bits',eq,flush=True);assert eq
for n in ns:
 print('SCORE' if not os.getenv('FIRST') and pos==100 else 'SENSITIVITY',n,round(max(scores[n]),3),flush=True)
