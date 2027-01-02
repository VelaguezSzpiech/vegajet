#!/usr/bin/env python3
"""Move independent gate tiles from core to QK. Full-output SHA checks at both boundaries."""
import sys,struct,json,hashlib,time
from pathlib import Path
sys.path[:0]=['../src/tools','/srv/dev/projects/irongate/sim']
import hy41_chain_score as ch,hy41_gate_score as gate,card,isa,numpy as np
B=Path('/srv/dev-bulk/builds/hy41/astra2'); D=B.parent/'draft2'; E=D/'eng24/mod'; dump=D/'trips/dump.txt'; root=B/card.version(); base=root/'base'
ref=json.loads((base/'results.json').read_text());live=json.loads((root/'live.json').read_text());assert ref['version']==live['version']==card.version() and ref['dump']==live['dump']==hashlib.sha256(dump.read_bytes()).hexdigest()
print(card.version(),file=sys.stderr,flush=True)
core=isa.Code(str(E/'vj_hy41_lin_query.hsaco'));qk=isa.Code(str(E/'vj_hy41_trips2.hsaco'));kind=sys.argv[1];one=kind.startswith('one');code=isa.Code(str(B/'qkg5'/kind/'qkg.hsaco'))
anchor=[x+d for x,d in zip(live['reference_us'],live['early_delta_us']['32'])]
def read(key):
 with np.load(base/(key+'.npz')) as z:return {int(a):z[a] for a in z.files}
def run(c,name,a,g,b,m):
 return card.launch(c,'vj_hy41_'+name,a,(g*b,1,1),(b,1,1),list(m.items()),threads=1,dry=False,par={'dram':520.})['us']
def sample(r,l,rows,args,spans,n):
 pre=32 if l==2 else 0; qa,ca=args[:2]; gw,x,gy,tiles=struct.unpack_from('<3QI',ca,96)
 assert 0<=n<tiles-pre and (one or not n%2)
 qkey=f'{r}-{l}-0';ckey=f'{r}-{l}-1';m=read(qkey);cm=read(ckey);vm=read(f'{r}-{l}-2')
 actual=ch.view(cm,ca,112)[:tiles*256];expected=ch.view(vm,args[2],16)[:tiles*256];actual[:pre*256]=expected[:pre*256]
 old=actual.copy();qkeys=set(m)
 for off in (96,104,112):
  addr,=struct.unpack_from('<Q',ca,off);baseaddr=next(a for a in cm if a<=addr<a+len(cm[a]));assert baseaddr not in qkeys;m[baseaddr]=cm[baseaddr]
 qg=int(rows[0][5]);cg=int(rows[1][5])-pre-n; extra=n if one else n//2
 initial=bytearray(ca);struct.pack_into('<Q',initial,96,gw+pre*48*4352);struct.pack_into('<QI',initial,112,gy+pre*256,tiles-pre)
 qargs,new,expected_qg,expected_cg=gate.shift_to_qk(qa,bytes(initial),n,1 if one else 2)
 assert len(qargs)==136 and qg+extra==expected_qg and cg==expected_cg
 tq=run(code,'lin_qk_t',qargs,qg+extra,512,m)
 assert ch.digest({a:m[a] for a in qkeys})==ref[qkey][1],(r,l,'QK output')
 split=(pre+n)*256
 assert np.array_equal(actual[:split],expected[:split]) and np.array_equal(actual[split:],old[split:]),(r,l,'gate prefix')
 tc=run(core,'lin_query',bytes(new),cg,256,cm)
 assert ch.digest(cm)==ref[ckey][1],(r,l,'core output')
 oq=ref[qkey][0];oc=live['core_us']['32'][r] if pre else ref[ckey][0]
 print(r,l,n,'qk',round(oq,3),round(tq,3),'core',round(oc,3),round(tc,3),'delta',round(tq+tc-oq-oc,3),'equal',file=sys.stderr,flush=True)
 return (tq+tc-oq-oc)*ch.LAYERS[l]
for p in sys.argv[2:]:
 w,s=map(int,p.split('_'));scores=anchor.copy()
 for case in ch.lists(dump):
  r,l=case[:2];n=w if l==2 else s
  if n or w==s==0:scores[r]+=sample(*case,n)
 result={'version':card.version(),'dump':ref['dump'],'scores':scores,'equal':True,'label':f'{kind} gate shift {w}W {s}S'}
 dest=root/'qkg5';dest.mkdir(exist_ok=True);(dest/f'g5-{kind}-{p}.json').write_text(json.dumps(result));print('%.3f'%max(scores),flush=True)
