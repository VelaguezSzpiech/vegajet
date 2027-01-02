from pathlib import Path
from collections import Counter
import sys, subprocess
sys.path.insert(0,'snap/tools')
import vj_strict_gate as gate
hist=[];groups=[]
for base,target in [('before',(12800,592)),('after',(1070,80))]:
 packets=Path(base+'.tsv').read_text();assert packets==Path('tagged_'+base+'.tsv').read_text()
 if base=='after':assert packets==Path('final.tsv').read_text()
 owners=[l.split() for l in open('tagged_'+base+'.log') if l.startswith('owner ')]
 h=Counter();g=Counter();collectives=0
 with open(base+'.packets.tsv','w') as f:
  print('packet symbol bar0 gx gy gz epoch launch layer owner_tag first_role kernarg_bytes'.replace(' ','\t'),file=f)
  for i,(p,o) in enumerate(zip(packets.splitlines(),owners,strict=True),1):
   seq,sym,ar,gx,gy,gz,ep=p.split();_,num,launch,layer,tag,role,n=o
   assert seq==num==str(i);h[sym]+=1;g[tag,role,sym]+=1;collectives+=int(ar)
   assert int(ar)==int(sym in ('vj_ds41_engram_gather','vj_vm_batch_ar_kernel'))
   print(*p.split(),*o[2:],sep='\t',file=f)
 assert (sum(h.values()),collectives)==target
 hist.append(h);groups.append(g)
 print(base,sum(h.values()),collectives)
abi=gate.load_kernarg_map('host.map');assert set(abi)==set(hist[1]);meta={}
for p in Path('gate.list').read_text().splitlines():
 dis=subprocess.check_output([gate.LLVM_OBJDUMP,'-d','--mcpu=gfx906',p],text=True)
 assert 's_bfe_i64' not in dis
 for k in gate.parse_amdhsa_notes(p):
  s=k['name']
  if s not in abi: continue
  assert not gate.check_kernarg_abi(k,abi[s]);assert k['wavefront']==64 and k['vgpr']<=64 and k['text']<24576 and k['lds']<=65536
  assert not any(k[x] for x in ('sgpr_spill','vgpr_spill','scratch'));meta[s]=k
assert set(meta)==set(abi)
with open('tables.md','w') as f:
 print('| Rank 0 symbol | Before | After | VGPR after |\n|---|---:|---:|---:|',file=f)
 for s in sorted(set.union(*map(set,hist))):print(f"| `{s}` | {hist[0][s]} | {hist[1][s]} | {meta.get(s,{}).get('vgpr','—')} |",file=f)
 print('| **Total** | **12,800** | **1,070** | |\n\n### Outer dispatch groups\n\nOwner is the plan launch entering emission. Ring groups include index and CSA packets; K7 groups include the down epilogue and AR. Role is the first role of that group, not necessarily every subpacket’s weight.\n\n| Owner tag | First role | Symbol | Before | After |\n|---|---|---|---:|---:|',file=f)
 for key in sorted(set.union(*map(set,groups))):print('| '+' | '.join('`'+k+'`' for k in key)+f' | {groups[0][key]} | {groups[1][key]} |',file=f)
print('checked',len(meta),'symbols; max VGPR, LDS, per-entry text:',*(max(k[x] for k in meta.values()) for x in ('vgpr','lds','text')))
