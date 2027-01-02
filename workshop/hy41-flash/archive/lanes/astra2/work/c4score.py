#!/usr/bin/env python3
import sys,os,struct,json
from pathlib import Path
sys.path[:0]=['../src/tools','/srv/dev/projects/irongate/sim']
import hy41_chain_score as chain,hy41_gate_score as gate,card,isa,numpy as np
B=Path('/srv/dev-bulk/builds/hy41/astra2'); D=B.parent/'draft2'; E=D/'eng19/mod';dump=D/'trips/dump.txt';root=B/card.version();base=root/'base'
live_arm=os.getenv('LIVE','1')=='1'
ref=json.loads((root/('base' if live_arm else 'qkfirstseq-rev')/'results.json').read_text()); assert ref['version']==card.version();print(card.version(),file=sys.stderr,flush=True)
v=sys.argv[1];dest=B/v;name='vj_hy41_lin_query';var=isa.Code(str(dest/(name+'.hsaco')));live=isa.Code(str(E/(name+'.hsaco'))); assert set(var.kd)=={name}
anchors={};shift=int(os.getenv('SHIFT','32'));pos=int(os.getenv('POS','100'))
sweep=json.loads((root/('live.json' if live_arm else 'early.json')).read_text());assert sweep['pos']==100 and sweep['version']==ref['version'] and sweep['dump']==ref['dump'] and sweep['reference_us']==ref['scores']
for r,delta in enumerate(sweep['early_delta_us'][str(shift)]):anchors[r]=(None,sweep['reference_us'][r]+delta)
assert len(anchors)==3
control=root/('core'+str(shift)+'.json');ct={} if v=='c4-base' else json.loads(control.read_text())
allrows=[s.split() for s in dump.read_text().splitlines()];scores=[anchors[i][1] for i in range(3)];ok=True
for r,l,rows,args,spans in chain.lists(dump):
 if os.getenv('FIRST') and r:continue
 if pos!=100 and l==0:continue
 key=f'{r}-{l}-1';ka=args[1];groups=int(rows[1][5]);t=ref[key][0];d=ref[key][1]
 with np.load(base/(key+'.npz')) as z:m={int(a):z[a] for a in z.files}
 if l==2:
  a=next(bytes.fromhex(p[8]) for p in allrows if p[0]=='LAUNCH' and int(p[1])==r and p[2]=='2' and p[3]=='vj_hy41_lin_in4')
  if pos!=100:
   _,ka=gate.position(args[0],ka,pos);hist=chain.view(m,ka,8)[:1024*576*2].view('f2');hist[:]=np.random.default_rng(pos).normal(0,.1,len(hist))
  # Populate the prefix with the verified reference gate values as lin_in16 does.
  if shift:
   with np.load(base/f'{r}-2-2.npz') as z:
    x={int(a):z[a] for a in z.files}; chain.view(m,ka,112)[:shift*256]=chain.view(x,args[2],16)[:shift*256]
  _,ka=gate.shift(a,ka,shift);groups=struct.unpack_from('<I',ka,88)[0]+struct.unpack_from('<I',ka,120)[0]
  if pos==100 and v!='c4-base':t=ct[key]
 def run(code,m):
  f=card.launch(code,name,ka,(groups*256,1,1),(256,1,1),list(m.items()),threads=1,dry=False,par={'dram':520.});return f['us'],chain.digest(m)
 if pos!=100 or v=='c4-base':
  tt,dd=run(live,{k:y.copy() for k,y in m.items()})
  if pos==100:
   assert dd==d,(tt,t,dd,d)
   if l==2 and 'core_us' in sweep:assert abs(tt-sweep['core_us'][str(shift)][r])<.001,(tt,sweep['core_us'][str(shift)][r])
  ct[key]=tt
  t,d=tt,dd
 new,digest=run(var,m);eq=digest==d;ok &=eq;scores[r]+=chain.LAYERS[l]*(new-t);ref[key]=[new,digest,eq]
 print(key,'groups',groups,'baseline',round(t,4),'new',round(new,4),'equal',eq,file=sys.stderr,flush=True)
if not os.getenv('FIRST') and pos==100:
 if v=='c4-base' and ok:control.write_text(json.dumps(ct))
 result=root/(('live-' if live_arm else '')+v);result.mkdir(exist_ok=True);ref['scores']=scores;ref['gate_shift']=shift;(result/'results.json').write_text(json.dumps(ref))
print(scores,file=sys.stderr);assert ok;print('%.3f'%max(scores))
