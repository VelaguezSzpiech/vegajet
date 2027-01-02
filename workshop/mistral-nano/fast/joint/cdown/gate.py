#!/usr/bin/env python3
import pathlib, re, sys, subprocess
p = sys.argv[1]
meta = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','-n',p+'.co'],text=True)
for key, limit in [('vgpr_count',40),('private_segment_fixed_size',0),('vgpr_spill_count',0),('sgpr_spill_count',0)]:
    vals = re.findall(r'\.'+key+r':\s+(\d+)',meta)
    if len(vals)!=1 or int(vals[0])>limit: sys.exit(f'FAIL {key}: {vals}')
isa={}
for line in pathlib.Path(p+'.isa').read_text().splitlines():
    m=re.match(r'\s*(\w+.*?)\s*// ([0-9A-Fa-f]+):',line)
    if m: isa[int(m[2],16)]=m[1]
# A backward jump to a shared return is not a loop. Retain only PCs on
# paths from the branch target back to the branch, within its extent.
loops=[]
covered=set()
pcs=list(isa)
edges={a:[] for a in pcs}
for a,nxt in zip(pcs,pcs[1:]):
    if not isa[a].startswith(('s_branch ', 's_endpgm')): edges[a].append(nxt)
backs=[]
for addr,inst in isa.items():
    b=re.match(r's_(?:cbranch_\w+|branch)\s+(-?\d+)',inst)
    if not b: continue
    offset=(int(b[1])+32768)%65536-32768
    start=addr+4+4*offset
    if start not in isa: sys.exit('bad loop target')
    edges[addr].append(start)
    if offset<0: backs.append((start,addr))
for start,addr in backs:
    seen=set(); todo=[start]
    while todo:
        k=todo.pop()
        if k not in seen and start<=k<=addr:
            seen.add(k); todo.extend(edges[k])
    if addr not in seen: continue
    covered.update(seen)
    body='\n'.join(isa[k] for k in sorted(seen))
    if 'v_dot4_' not in body: continue
    if re.search(r'\b[vs]_mul(?:_lo|_hi)?_[iu]32(?!_[iu]24)',body): sys.exit('mul32 in dot loop')
    loops.append(body.count('v_dot4_'))
if any('v_dot4_' in isa[k] for k in set(pcs)-covered): sys.exit('unchecked dot')
if sorted(loops)!=[8,16,24,32]: sys.exit(f'unexpected dot loops: {loops}')
print('PASS: no mul32 in dot loops; dot4 per trip',sorted(loops))
